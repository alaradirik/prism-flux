#!/usr/bin/env python3
"""Unified PRISM-Flux inference CLI.
Supports all 5 PRISM modes from a single model loaded directly from Hugging Face:
  - t2rgbx  : Text prompt -> RGB + 6 aligned intrinsic maps
  - rgb2x   : RGB photo -> Albedo, Normal, Depth, Irradiance, Roughness, Metallic
  - x2rgb   : Any subset of intrinsic maps (+ optional prompt) -> photorealistic RGB
  - relight : RGB photo + target lighting prompt (or target irradiance) -> relit RGBX
  - inpaint : RGB photo + edit/keep mask (+ optional intrinsics) -> consistent RGBX edit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffsynth.pipelines.flux2_prism import DEFAULT_HF_REPO, Flux2PRISMPipeline
from prism.modalities import (
    MODALITIES,
    decode_albedo_srgb,
    decode_disparity,
    decode_irradiance_hdr,
    decode_normal_vec,
    decode_scalar,
)

RELIGHT_LOCKED_MODALITIES = ("albedo", "depth", "metallic", "normal", "roughness")


def make_strip(images: Dict[str, Image.Image], order: List[str]) -> Image.Image:
    tiles = [images[m] for m in order if m in images]
    w, h = tiles[0].size
    strip = Image.new("RGB", (w * len(tiles), h))
    for i, im in enumerate(tiles):
        strip.paste(im, (i * w, 0))
    return strip


def save_outputs(
    out: Dict[str, Dict],
    out_dir: Path,
    save_raw_npy: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for m, im in out["images"].items():
        im.save(out_dir / f"{m}.png")
    make_strip(out["images"], [m for m in MODALITIES if m in out["images"]]).save(out_dir / "grid.png")

    if save_raw_npy:
        for m, t in out["tensors"].items():
            if m == "normal":
                arr = decode_normal_vec(t).permute(1, 2, 0).numpy()
            elif m == "depth":
                arr = decode_disparity(t).numpy()
            elif m == "irradiance":
                arr = decode_irradiance_hdr(t).permute(1, 2, 0).numpy()
            elif m == "albedo":
                arr = decode_albedo_srgb(t).permute(1, 2, 0).numpy()
            elif m in ("roughness", "metallic"):
                arr = decode_scalar(t).numpy()
            else:
                arr = ((t + 1.0) * 0.5).clamp(0, 1).permute(1, 2, 0).numpy()
            np.save(out_dir / f"{m}.npy", arr.astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description="PRISM-Flux unified multi-modal inference CLI.")
    parser.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_HF_REPO,
        help=f"Hugging Face repo ID or local bundled directory (default: {DEFAULT_HF_REPO})",
    )
    parser.add_argument(
        "--prism_checkpoint",
        type=str,
        default=None,
        help="Optional override path to a custom prism_dit_ema.safetensors",
    )
    parser.add_argument("--mode", choices=["t2rgbx", "rgb2x", "x2rgb", "relight", "inpaint"], required=True)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument("--width", type=int, default=688)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--steps_inv", type=int, default=25, help="Stage-1 RGB->X steps for relight/inpaint")
    parser.add_argument("--cfg_scale", type=float, default=None, help="Text CFG scale (default: 1.0 for rgb2x, 4.0 otherwise)")
    parser.add_argument(
        "--cond_cfg_scale",
        type=float,
        default=None,
        help="Intrinsic conditioning CFG scale dropping cond_images in v_uncond (default: 1.6 for x2rgb/relight, 1.0 otherwise)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modalities", type=str, default=",".join(MODALITIES))
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--save_raw_npy", action="store_true", help="Also save decoded float32 physical .npy maps")
    parser.add_argument("--cpu_offload", action="store_true", help="Offload Qwen3-4B text encoder to CPU between calls")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Optional per-modality conditioning images & spatial keep-masks (255=keep clean, 0=inpaint)
    for m in MODALITIES:
        parser.add_argument(f"--{m}", type=str, default="", help=f"Conditioning image for modality '{m}'")
        parser.add_argument(f"--mask_{m}", type=str, default="", help=f"Keep-mask PNG for '{m}' (255=keep, 0=inpaint)")
    parser.add_argument(
        "--mask",
        type=str,
        default="",
        help="Shared keep-mask PNG for inpainting (255=keep clean, 0=edit/inpaint; pass --invert_mask if white=edit)",
    )
    parser.add_argument(
        "--invert_mask",
        action="store_true",
        help="Treat white (255) in --mask as the edit region (hole) rather than the keep region",
    )
    args = parser.parse_args()

    cfg_scale = args.cfg_scale
    if cfg_scale is None:
        if args.mode == "rgb2x":
            cfg_scale = 1.0
        elif args.mode == "relight":
            cfg_scale = 4.5
        elif args.mode == "inpaint":
            cfg_scale = 5.0
        else:
            cfg_scale = 4.0
    cond_cfg_scale = args.cond_cfg_scale
    if cond_cfg_scale is None:
        cond_cfg_scale = 1.6 if args.mode in ("x2rgb", "relight") else 1.0
    prompt = "" if (args.mode == "rgb2x" and not args.prompt) else args.prompt

    target_modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
    cond_images: Dict[str, Image.Image] = {}
    cond_masks: Dict[str, Image.Image] = {}

    shared_mask = Image.open(args.mask).convert("L") if args.mask else None
    if shared_mask is not None and args.invert_mask:
        shared_mask = Image.fromarray(255 - np.array(shared_mask), mode="L")

    for m in MODALITIES:
        img_path = getattr(args, m)
        if img_path:
            cond_images[m] = Image.open(img_path).convert("RGB")
            m_mask_path = getattr(args, f"mask_{m}")
            if m_mask_path:
                mk = Image.open(m_mask_path).convert("L")
                if args.invert_mask:
                    mk = Image.fromarray(255 - np.array(mk), mode="L")
                cond_masks[m] = mk
            elif shared_mask is not None:
                cond_masks[m] = shared_mask

    if args.mode in ("rgb2x", "relight") and "rgb" not in cond_images:
        raise ValueError(f"--mode {args.mode} requires --rgb <image_path>")
    if args.mode == "x2rgb" and not any(m in cond_images for m in MODALITIES if m != "rgb"):
        raise ValueError("--mode x2rgb requires at least one intrinsic conditioning map (e.g. --albedo, --normal)")
    if args.mode == "inpaint" and "rgb" not in cond_images and not cond_images:
        raise ValueError("--mode inpaint requires --rgb <image_path> (and --mask <mask_path>)")

    dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
    pipe = Flux2PRISMPipeline.from_pretrained(
        pretrained_model_name_or_path=args.model_id,
        prism_checkpoint=args.prism_checkpoint,
        device=args.device,
        torch_dtype=dtype,
        cpu_offload=args.cpu_offload,
    )

    if args.mode == "relight":
        inv = pipe(
            prompt="",
            height=args.height,
            width=args.width,
            target_modalities=MODALITIES,
            cond_images={"rgb": cond_images["rgb"]},
            num_inference_steps=args.steps_inv,
            cfg_scale=1.0,
            seed=args.seed,
        )
        rel_cond: Dict[str, object] = {
            m: inv["tensors"][m] for m in RELIGHT_LOCKED_MODALITIES if m in inv["tensors"]
        }
        if "irradiance" in cond_images:
            rel_cond["irradiance"] = cond_images["irradiance"]
        out = pipe(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            target_modalities=target_modalities,
            cond_images=rel_cond,
            num_inference_steps=args.steps,
            cfg_scale=cfg_scale,
            cond_cfg_scale=cond_cfg_scale,
            seed=args.seed + 1,
        )
    elif args.mode == "inpaint" and "rgb" in cond_images and len(cond_images) == 1 and "rgb" in cond_masks:
        # Automatic two-stage coupled RGBX inpainting when only --rgb + --mask are supplied
        rgb_in = cond_images["rgb"]
        keep_np = (np.array(cond_masks["rgb"].resize((args.width, args.height), Image.Resampling.NEAREST)) > 127).astype(np.float32)
        hole_np = keep_np < 0.5
        inv = pipe(
            prompt="",
            height=args.height,
            width=args.width,
            target_modalities=MODALITIES,
            cond_images={"rgb": rgb_in},
            num_inference_steps=max(16, args.steps // 2),
            cfg_scale=1.0,
            seed=args.seed,
        )
        coupled_imgs: Dict[str, object] = {"rgb": rgb_in}
        for m in MODALITIES:
            if m != "rgb":
                coupled_imgs[m] = inv["tensors"][m]
        coupled_masks = {m: keep_np for m in MODALITIES}
        out = pipe(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            target_modalities=target_modalities,
            cond_images=coupled_imgs,
            cond_masks=coupled_masks,
            num_inference_steps=args.steps,
            cfg_scale=cfg_scale,
            seed=args.seed + 1,
        )
        # Soft-feather original crisp RGB outside the edited region
        rgb_r = np.array(rgb_in.resize((args.width, args.height), Image.Resampling.LANCZOS), dtype=np.float32)
        ed_np = np.array(out["images"]["rgb"].resize((args.width, args.height), Image.Resampling.LANCZOS), dtype=np.float32)
        alpha = cv2.GaussianBlur(hole_np.astype(np.float32), (15, 15), 3.5)[..., None]
        out["images"]["rgb"] = Image.fromarray(
            np.clip(alpha * ed_np + (1.0 - alpha) * rgb_r, 0, 255).round().astype(np.uint8)
        )
    else:
        out = pipe(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            target_modalities=target_modalities,
            cond_images=cond_images,
            cond_masks=cond_masks,
            num_inference_steps=args.steps,
            cfg_scale=cfg_scale,
            cond_cfg_scale=cond_cfg_scale,
            seed=args.seed,
        )

    out_dir = Path(args.output_dir)
    save_outputs(out, out_dir, save_raw_npy=args.save_raw_npy)
    print(f"[PRISM-Flux] Saved {len(out['images'])} modalities + grid.png -> {out_dir}")


if __name__ == "__main__":
    main()