"""PRISM 7-modality definitions, physical encodings/decodings, buckets, and task/mask sampling.
Modalities (M = 7):
    0: rgb        - sRGB [0, 1] -> [-1, 1]
    1: albedo     - sRGB diffuse albedo (linear^(1/2.2)) [0, 1] -> [-1, 1]
    2: normal     - OpenCV camera-space unit normals [-1, 1]
    3: depth      - Affine-invariant percentile disparity (1/z, [P2, P98] -> [0, 1]) -> [-1, 1] (3-ch)
    4: irradiance - Bijective Reinhard-sRGB HDR diffuse irradiance ((e/(1+e))^(1/2.2)) -> [-1, 1]
    5: roughness  - Linear PBR roughness [0, 1] -> [-1, 1] (3-ch)
    6: metallic   - Linear PBR metallic [0, 1] -> [-1, 1] (3-ch)
All target resolutions keep shortest side >= 512 and are multiples of 16 (Flux2VAE 8x8 + 2x2 patchify).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODALITIES: Tuple[str, ...] = (
    "rgb",
    "albedo",
    "normal",
    "depth",
    "irradiance",
    "roughness",
    "metallic",
)
NUM_MODALITIES: int = len(MODALITIES)
MODALITY_TO_IDX: Dict[str, int] = {m: i for i, m in enumerate(MODALITIES)}

# RoPE axis-0 coordinates matching FLUX.2-klein's pre-trained multi-reference stride (scale=10, RGB=0)
MODALITY_T_COORDS: Dict[str, int] = {m: 10 * i for i, m in enumerate(MODALITIES)}

# Default fixed 2-bucket resolutions (shortest side = 512, divisible by 16):
#   (688, 512): 4:3 horizontal (43 x 32 = 1,376 tokens/modality)
#   (512, 512): 1:1 square     (32 x 32 = 1,024 tokens/modality)
DEFAULT_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (688, 512),
    (512, 512),
)

PATCH_STRIDE: int = 16
GAMMA: float = 2.2
INV_GAMMA: float = 1.0 / GAMMA


def parse_buckets(spec: str) -> Tuple[Tuple[int, int], ...]:
    """Parse '688x512,512x512' into ((688, 512), (512, 512)) and validate divisibility by 16."""
    buckets: List[Tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        w_str, h_str = item.split("x")
        w, h = int(w_str), int(h_str)
        if w % PATCH_STRIDE != 0 or h % PATCH_STRIDE != 0:
            raise ValueError(f"Bucket {w}x{h} must be divisible by {PATCH_STRIDE}")
        if min(w, h) < 512:
            raise ValueError(f"Bucket {w}x{h} has shortest side < 512")
        buckets.append((w, h))
    if not buckets:
        raise ValueError("At least one resolution bucket is required")
    return tuple(buckets)


def select_bucket(width: int, height: int, buckets: Sequence[Tuple[int, int]] = DEFAULT_BUCKETS) -> Tuple[int, int]:
    """Select the fixed bucket whose aspect ratio is closest to width / height."""
    ar = float(width) / max(float(height), 1.0)
    return min(buckets, key=lambda wh: abs(math.log((wh[0] / wh[1]) / ar)))


# ---------------------------------------------------------------------------
# Aspect-preserving center-crop + resize (geometry-safe for depth/normal/mask)
# ---------------------------------------------------------------------------

def _crop_box(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    crop_offset: float = 0.5,
) -> Tuple[int, int, int, int]:
    """Return (x0, y0, crop_w, crop_h) matching dst aspect ratio inside src.
    `crop_offset` in [0, 1] slides the crop window along the excess axis (0.5 = center crop).
    """
    crop_offset = float(np.clip(crop_offset, 0.0, 1.0))
    src_ar = src_w / max(src_h, 1)
    dst_ar = dst_w / max(dst_h, 1)
    if src_ar > dst_ar:
        crop_h = src_h
        crop_w = max(1, int(round(src_h * dst_ar)))
        x0 = int(round((src_w - crop_w) * crop_offset))
        y0 = 0
    else:
        crop_w = src_w
        crop_h = max(1, int(round(src_w / dst_ar)))
        x0 = 0
        y0 = int(round((src_h - crop_h) * crop_offset))
    return x0, y0, crop_w, crop_h


def resize_crop_image(
    arr: np.ndarray,
    dst_w: int,
    dst_h: int,
    mode: str = "rgb",
    crop_offset: float = 0.5,
) -> np.ndarray:
    """Aspect-preserving crop (centered by default, or shifted by `crop_offset`) then resize.
    Modes:
      - 'rgb'    : INTER_AREA when downscaling, INTER_LANCZOS4 when upscaling
      - 'normal' : bilinear resize + L2 re-normalization onto unit sphere (expects float [-1, 1] or uint8)
      - 'depth'  : INTER_NEAREST to prevent flying-pixel edge smearing across depth discontinuities
      - 'mask'   : INTER_NEAREST boolean/uint8 mask
    """
    src_h, src_w = arr.shape[:2]
    x0, y0, cw, ch = _crop_box(src_w, src_h, dst_w, dst_h, crop_offset=crop_offset)
    cropped = arr[y0 : y0 + ch, x0 : x0 + cw]
    if cropped.shape[0] == dst_h and cropped.shape[1] == dst_w:
        return cropped

    if mode in ("depth", "mask"):
        interp = cv2.INTER_NEAREST
    elif mode == "normal":
        interp = cv2.INTER_AREA if (dst_w < cw or dst_h < ch) else cv2.INTER_LINEAR
    else:
        interp = cv2.INTER_AREA if (dst_w < cw or dst_h < ch) else cv2.INTER_LANCZOS4

    resized = cv2.resize(cropped, (dst_w, dst_h), interpolation=interp)
    return resized


# ---------------------------------------------------------------------------
# Modality Encoders -> float32 (3, H, W) in [-1, 1] for Flux2VAE
# ---------------------------------------------------------------------------

def _hwc01_to_chw_m11(arr_01: np.ndarray) -> torch.Tensor:
    if arr_01.ndim == 2:
        arr_01 = np.repeat(arr_01[..., None], 3, axis=-1)
    elif arr_01.shape[-1] == 1:
        arr_01 = np.repeat(arr_01, 3, axis=-1)
    arr_01 = np.clip(arr_01.astype(np.float32), 0.0, 1.0)
    t = torch.from_numpy(arr_01).permute(2, 0, 1).contiguous()
    return t * 2.0 - 1.0


def encode_rgb_u8(rgb_u8: np.ndarray) -> torch.Tensor:
    return _hwc01_to_chw_m11(rgb_u8.astype(np.float32) / 255.0)


def encode_albedo_linear_u8(albedo_lin_u8: np.ndarray) -> torch.Tensor:
    """Convert quiver/data linear uint8 albedo -> sRGB albedo in [-1, 1]."""
    lin = np.clip(albedo_lin_u8.astype(np.float32) / 255.0, 0.0, 1.0)
    srgb = np.power(lin, INV_GAMMA)
    return _hwc01_to_chw_m11(srgb)


def encode_albedo_linear_float(albedo_lin: np.ndarray) -> torch.Tensor:
    lin = np.clip(albedo_lin.astype(np.float32), 0.0, 1.0)
    srgb = np.power(lin, INV_GAMMA)
    return _hwc01_to_chw_m11(srgb)


def encode_albedo_srgb_float(albedo_srgb: np.ndarray) -> torch.Tensor:
    return _hwc01_to_chw_m11(albedo_srgb)


def encode_normal_u8(normal_u8: np.ndarray) -> torch.Tensor:
    """Encode OpenCV camera-space normal PNG ((n*0.5+0.5)*255) -> unit [-1, 1] (3, H, W)."""
    n = normal_u8.astype(np.float32) / 127.5 - 1.0
    return encode_normal_vec(n)


def encode_normal_vec(normal_hw3: np.ndarray) -> torch.Tensor:
    """Encode OpenCV camera-space normal vectors [-1, 1] -> unit-normalized [-1, 1] (3, H, W)."""
    n = np.nan_to_num(normal_hw3.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    # Fallback invalid zero vectors to camera-facing (0, 0, -1) in OpenCV convention
    invalid = norm[..., 0] < 1e-4
    n = np.where(norm > 1e-4, n / np.maximum(norm, 1e-6), np.array([0.0, 0.0, -1.0], dtype=np.float32))
    if np.any(invalid):
        n[invalid] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    n = np.clip(n, -1.0, 1.0)
    return torch.from_numpy(n).permute(2, 0, 1).contiguous()


def encode_depth_to_disparity(
    depth_m: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
    min_depth: float = 0.05,
    max_depth: float = 200.0,
) -> torch.Tensor:
    """Encode planar metric depth (meters) -> affine-invariant percentile disparity in [-1, 1] (3, H, W).
    Near objects -> +1 (white); far background / sky -> -1 (black).
    Robust [P2, P98] stretch preserves foreground face/object precision across indoor & outdoor scales.
    """
    z = depth_m.astype(np.float32)
    valid = np.isfinite(z) & (z > min_depth) & (z < max_depth)
    if valid_mask is not None:
        valid = valid & (valid_mask > 0)

    disp = np.zeros_like(z, dtype=np.float32)
    if np.any(valid):
        d_valid = 1.0 / np.maximum(z[valid], min_depth)
        q_lo = float(np.percentile(d_valid, p_low))
        q_hi = float(np.percentile(d_valid, p_high))
        denom = max(q_hi - q_lo, 1e-6)
        disp_norm = np.clip((1.0 / np.maximum(z, min_depth) - q_lo) / denom, 0.0, 1.0)
        disp = np.where(valid, disp_norm, 0.0)
    return _hwc01_to_chw_m11(disp)


def encode_irradiance_hdr(irr_lin_hw3: np.ndarray) -> torch.Tensor:
    """Bijective Reinhard-sRGB HDR irradiance -> [-1, 1] (3, H, W).
    Maps e in [0, inf) -> y = (e / (1 + e))^(1/2.2) in [0, 1), preserving bright lamps/windows
    without clipping while staying exactly invertible back to linear HDR irradiance.
    """
    e = np.nan_to_num(irr_lin_hw3.astype(np.float32), nan=0.0, posinf=1e4, neginf=0.0)
    e = np.maximum(e, 0.0)
    rh = e / (1.0 + e)
    y = np.power(np.clip(rh, 0.0, 1.0), INV_GAMMA)
    return _hwc01_to_chw_m11(y)


def encode_scalar_u8(arr_u8: np.ndarray) -> torch.Tensor:
    """Encode 1-ch (or 3-ch grayscale) linear PBR roughness/metallic uint8 -> [-1, 1] (3, H, W)."""
    arr = arr_u8.astype(np.float32) / 255.0
    if arr.ndim == 3:
        arr = arr[..., 0]
    return _hwc01_to_chw_m11(arr)


def encode_scalar_01(arr_01: np.ndarray) -> torch.Tensor:
    arr = np.nan_to_num(arr_01.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return _hwc01_to_chw_m11(arr)


# ---------------------------------------------------------------------------
# Modality Decoders: float Tensor (..., 3, H, W) in [-1, 1] -> physical space
# ---------------------------------------------------------------------------

def _m11_to_01(t: torch.Tensor) -> torch.Tensor:
    return ((t.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def decode_rgb_srgb(t_m11: torch.Tensor) -> torch.Tensor:
    """Return [0, 1] sRGB Tensor (..., 3, H, W)."""
    return _m11_to_01(t_m11)


def decode_albedo_srgb(t_m11: torch.Tensor) -> torch.Tensor:
    """Return [0, 1] sRGB albedo Tensor (..., 3, H, W)."""
    return _m11_to_01(t_m11)


def decode_albedo_linear(t_m11: torch.Tensor) -> torch.Tensor:
    """Return [0, 1] linear albedo Tensor (..., 3, H, W)."""
    return _m11_to_01(t_m11).pow(GAMMA)


def decode_normal_vec(t_m11: torch.Tensor) -> torch.Tensor:
    """Return unit-normalized OpenCV camera-space normal Tensor (..., 3, H, W) in [-1, 1]."""
    return F.normalize(t_m11.float(), dim=-3, eps=1e-6)


def decode_disparity(t_m11: torch.Tensor) -> torch.Tensor:
    """Return [0, 1] affine-invariant relative disparity Tensor (..., H, W)."""
    return _m11_to_01(t_m11).mean(dim=-3)


def decode_irradiance_hdr(t_m11: torch.Tensor, max_rh: float = 0.995) -> torch.Tensor:
    """Exact inverse of Reinhard-sRGB -> linear HDR irradiance Tensor (..., 3, H, W) in [0, inf)."""
    y = _m11_to_01(t_m11)
    rh = y.pow(GAMMA).clamp(0.0, max_rh)
    return rh / (1.0 - rh)


def decode_irradiance_srgb(t_m11: torch.Tensor) -> torch.Tensor:
    """Return clamped sRGB irradiance clip(e, 0, 1)^(1/2.2) matching PRISM Table 1 evaluation."""
    e = decode_irradiance_hdr(t_m11)
    return e.clamp(0.0, 1.0).pow(INV_GAMMA)


def decode_scalar(t_m11: torch.Tensor) -> torch.Tensor:
    """Return [0, 1] scalar map (roughness or metallic) Tensor (..., H, W)."""
    return _m11_to_01(t_m11).mean(dim=-3)


def modality_tensor_to_pil(modality: str, t_m11: torch.Tensor) -> Image.Image:
    """Convert a single (3, H, W) [-1, 1] modality tensor to a clean RGB PIL image for visualization."""
    if t_m11.ndim == 4:
        t_m11 = t_m11[0]
    if modality == "normal":
        n = decode_normal_vec(t_m11)
        vis = ((n * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(vis)
    if modality in ("depth", "roughness", "metallic"):
        s = decode_scalar(t_m11)
        u8 = (s.clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
        if modality == "depth":
            bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)
        return Image.fromarray(np.repeat(u8[..., None], 3, axis=-1))
    vis = (_m11_to_01(t_m11) * 255.0).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(vis)


def pil_to_modality_tensor(img: Image.Image, width: int, height: int, modality: str = "rgb") -> torch.Tensor:
    """Convert a user-supplied PIL image into a (3, H, W) [-1, 1] tensor at target (width, height)."""
    arr = np.array(img.convert("RGB"))
    if modality == "depth" and int((arr.max(axis=-1) - arr.min(axis=-1)).max()) > 10:
        # Invert Inferno colormap (saved by modality_tensor_to_pil) back to grayscale disparity
        lut = cv2.cvtColor(
            cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_INFERNO),
            cv2.COLOR_BGR2RGB,
        )[:, 0, :].astype(np.float32)  # (256, 3)
        flat = arr.reshape(-1, 3).astype(np.float32)
        d2 = (flat ** 2).sum(1, keepdims=True) + (lut ** 2).sum(1)[None, :] - 2.0 * (flat @ lut.T)
        gray = np.argmin(d2, axis=1).reshape(arr.shape[:2]).astype(np.uint8)
        arr = np.repeat(gray[..., None], 3, axis=-1)
    arr = resize_crop_image(arr, width, height, mode="normal" if modality == "normal" else ("depth" if modality == "depth" else "rgb"))
    if modality == "normal":
        return encode_normal_u8(arr)
    return _hwc01_to_chw_m11(arr.astype(np.float32) / 255.0)
