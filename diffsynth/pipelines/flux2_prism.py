"""Unified PRISM multi-modal inference pipeline built on FLUX.2-klein-base-4B."""

from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from einops import rearrange
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from tqdm import tqdm

from ..core import ModelConfig
from ..diffusion import FlowMatchScheduler
from ..models.flux2_dit import Flux2DiT
from ..models.flux2_prism_dit import Flux2PRISMDiT
from .flux2_image import Flux2ImagePipeline, Flux2Unit_Qwen3PromptEmbedder
from prism.modalities import (
    MODALITIES,
    MODALITY_T_COORDS,
    MODALITY_TO_IDX,
    NUM_MODALITIES,
    PATCH_STRIDE,
    modality_tensor_to_pil,
    pil_to_modality_tensor,
)

DEFAULT_HF_REPO = "adirik/prism-flux2-klein-4B"

# Architecture kwargs matching black-forest-labs/FLUX.2-klein-base-4B
KLEIN_4B_DIT_KWARGS: Dict[str, object] = {
    "guidance_embeds": False,
    "joint_attention_dim": 7680,
    "num_attention_heads": 24,
    "num_layers": 5,
    "num_single_layers": 20,
}


def build_multimodal_ids(
    active_modalities: Sequence[str],
    lh: int,
    lw: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 4D RoPE `img_ids` (N_vis, 4) and `modality_ids` (N_vis,) for active modalities.
    Every modality shares identical spatial (h, w) coordinates so cross-modal attention is
    pixel-aligned, with modality index placed on RoPE axis-0 (`t = 10 * idx`, RGB at `t = 0`).
    """
    h_coords = torch.arange(lh, device=device, dtype=torch.long)
    w_coords = torch.arange(lw, device=device, dtype=torch.long)
    l_coord = torch.zeros(1, device=device, dtype=torch.long)

    ids_list: List[torch.Tensor] = []
    mod_list: List[torch.Tensor] = []
    n_tok = lh * lw
    for m in active_modalities:
        idx = MODALITY_TO_IDX[m]
        t_coord = torch.tensor([MODALITY_T_COORDS[m]], device=device, dtype=torch.long)
        grid = torch.cartesian_prod(t_coord, h_coords, w_coords, l_coord)  # (lh*lw, 4)
        ids_list.append(grid)
        mod_list.append(torch.full((n_tok,), idx, device=device, dtype=torch.long))
    return torch.cat(ids_list, dim=0), torch.cat(mod_list, dim=0)


def pack_latent_grid(latents_bchw: torch.Tensor) -> torch.Tensor:
    """(B, C=128, lh, lw) -> (B, lh*lw, 128)."""
    return rearrange(latents_bchw, "b c h w -> b (h w) c")


def unpack_latent_grid(tokens_bnc: torch.Tensor, lh: int, lw: int) -> torch.Tensor:
    """(B, lh*lw, 128) -> (B, 128, lh, lw)."""
    return rearrange(tokens_bnc, "b (h w) c -> b c h w", h=lh, w=lw)


def _resolve_safetensors(model_dir: str, subdir: str) -> Union[str, List[str]]:
    files = sorted(glob.glob(os.path.join(model_dir, subdir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found under {os.path.join(model_dir, subdir)}")
    return files[0] if len(files) == 1 else files


def _resolve_prism_checkpoint(model_dir: str, prism_checkpoint: Optional[str]) -> str:
    if prism_checkpoint:
        if not os.path.isfile(prism_checkpoint):
            raise FileNotFoundError(f"PRISM checkpoint not found: {prism_checkpoint}")
        return prism_checkpoint
    for rel in (
        os.path.join("transformer", "prism_dit_ema.safetensors"),
        "prism_dit_ema.safetensors",
    ):
        cand = os.path.join(model_dir, rel)
        if os.path.isfile(cand):
            return cand
    cands = sorted(glob.glob(os.path.join(model_dir, "transformer", "*.safetensors")))
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(
        f"Could not locate PRISM DiT checkpoint under {model_dir}. "
        "Expected transformer/prism_dit_ema.safetensors or pass `prism_checkpoint=...`."
    )


class Flux2PRISMPipeline:
    """Self-contained PRISM inference pipeline wrapping FLUX.2-klein-base-4B VAE, Qwen3-4B, and Flux2PRISMDiT."""

    def __init__(
        self,
        base_pipe: Flux2ImagePipeline,
        prism_dit: Flux2PRISMDiT,
        device: Union[str, torch.device] = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = False,
    ):
        self.base_pipe = base_pipe
        self.dit = prism_dit
        self.vae = base_pipe.vae
        self.qwen3 = base_pipe.text_encoder_qwen3
        self.tokenizer = base_pipe.tokenizer
        self.scheduler = FlowMatchScheduler("FLUX.2")
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.cpu_offload = cpu_offload and self.device.type == "cuda"
        self._prompt_embedder = Flux2Unit_Qwen3PromptEmbedder()
        self._empty_prompt_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str = DEFAULT_HF_REPO,
        prism_checkpoint: Optional[str] = None,
        device: Union[str, torch.device] = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = False,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        token: Optional[Union[bool, str]] = None,
    ) -> "Flux2PRISMPipeline":
        """Load bundled PRISM-Flux from a Hugging Face repo ID or local directory.
        The bundle contains `transformer/prism_dit_ema.safetensors`, `vae/`, `text_encoder/`, and
        `tokenizer/` so only the PRISM DiT is downloaded and loaded (no redundant base transformer).
        """
        if os.path.isdir(pretrained_model_name_or_path):
            model_dir = pretrained_model_name_or_path
        else:
            model_dir = snapshot_download(
                repo_id=pretrained_model_name_or_path,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
            )

        dev = torch.device(device)
        offload = cpu_offload and dev.type == "cuda"

        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
        vae_cfg = ModelConfig(
            path=_resolve_safetensors(model_dir, "vae"),
            computation_device=str(dev),
            computation_dtype=torch_dtype,
        )
        te_cfg = ModelConfig(
            path=_resolve_safetensors(model_dir, "text_encoder"),
            computation_device="cpu" if offload else str(dev),
            computation_dtype=torch_dtype,
        )
        tokenizer_cfg = ModelConfig(path=os.path.join(model_dir, "tokenizer"))

        base_pipe = Flux2ImagePipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device=str(dev),
            model_configs=[vae_cfg, te_cfg],
            tokenizer_config=tokenizer_cfg,
        )
        if offload and base_pipe.text_encoder_qwen3 is not None:
            base_pipe.text_encoder_qwen3.to("cpu")

        # Instantiate Flux2PRISMDiT directly on meta device and assign weights from the PRISM checkpoint
        ckpt_path = _resolve_prism_checkpoint(model_dir, prism_checkpoint)
        with torch.device("meta"):
            base_dit = Flux2DiT(**KLEIN_4B_DIT_KWARGS)
            prism_dit = Flux2PRISMDiT(base_dit, num_modalities=NUM_MODALITIES)

        pipe = cls(
            base_pipe=base_pipe,
            prism_dit=prism_dit,
            device=dev,
            torch_dtype=torch_dtype,
            cpu_offload=offload,
        )
        pipe.load_prism_checkpoint(ckpt_path)
        return pipe

    def load_prism_checkpoint(self, path: str) -> None:
        """Load full Flux2PRISMDiT weights onto `self.device` in `self.torch_dtype`."""
        sd = load_file(path, device="cpu") if path.endswith(".safetensors") else torch.load(path, map_location="cpu", weights_only=True)
        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            for prefix in ("module.", "prism_dit."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]
            cleaned[k] = v.to(dtype=self.torch_dtype)
        missing, unexpected = self.dit.load_state_dict(cleaned, strict=False, assign=True)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading PRISM checkpoint {path}: {unexpected[:10]}")
        if missing:
            raise RuntimeError(f"Missing keys loading PRISM checkpoint {path}: {missing[:10]}")
        self.dit.to(device=self.device, dtype=self.torch_dtype)
        self.dit.eval()

    @torch.no_grad()
    def encode_prompts(self, prompts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of prompts with Qwen3-4B (caching '' and batching unique non-empty prompts)."""
        if not prompts:
            raise ValueError("prompts must be non-empty")

        need_empty = any(p == "" for p in prompts) and self._empty_prompt_cache is None
        unique_non_empty: List[str] = []
        seen: Dict[str, int] = {}
        for p in prompts:
            if p != "" and p not in seen:
                seen[p] = len(unique_non_empty)
                unique_non_empty.append(p)

        need_qwen = need_empty or bool(unique_non_empty)
        if need_qwen and self.cpu_offload:
            self.qwen3.to(self.device)

        try:
            if need_empty:
                pe0, tid0 = self._prompt_embedder.encode_prompt(
                    text_encoder=self.qwen3,
                    tokenizer=self.tokenizer,
                    prompt=[""],
                    dtype=self.torch_dtype,
                    device=self.device,
                )
                self._empty_prompt_cache = (pe0, tid0)

            non_empty_pe: Optional[torch.Tensor] = None
            non_empty_tids: Optional[torch.Tensor] = None
            if unique_non_empty:
                non_empty_pe, non_empty_tids = self._prompt_embedder.encode_prompt(
                    text_encoder=self.qwen3,
                    tokenizer=self.tokenizer,
                    prompt=unique_non_empty,
                    dtype=self.torch_dtype,
                    device=self.device,
                )
        finally:
            if need_qwen and self.cpu_offload:
                self.qwen3.to("cpu")
                torch.cuda.empty_cache()

        embeds_list: List[torch.Tensor] = []
        ids_list: List[torch.Tensor] = []
        for p in prompts:
            if p == "":
                assert self._empty_prompt_cache is not None
                pe0, tid0 = self._empty_prompt_cache
                embeds_list.append(pe0)
                ids_list.append(tid0)
            else:
                idx = seen[p]
                assert non_empty_pe is not None and non_empty_tids is not None
                embeds_list.append(non_empty_pe[idx : idx + 1])
                ids_list.append(non_empty_tids[idx : idx + 1])
        return torch.cat(embeds_list, dim=0), torch.cat(ids_list, dim=0)

    @torch.no_grad()
    def encode_modality_tensor(self, img_m11: torch.Tensor) -> torch.Tensor:
        """Encode (B, 3, H, W) tensor in [-1, 1] -> (B, 128, H/16, W/16) normalized Flux2VAE latent."""
        return self.vae.encode(img_m11.to(device=self.device, dtype=self.torch_dtype)).to(self.torch_dtype)

    @torch.no_grad()
    def decode_modality_latent(self, latent_bchw: torch.Tensor) -> torch.Tensor:
        """Decode (B, 128, H/16, W/16) Flux2VAE latent -> (B, 3, H, W) float tensor in [-1, 1]."""
        return self.vae.decode(latent_bchw.to(device=self.device, dtype=self.torch_dtype)).clamp(-1.0, 1.0)

    @torch.no_grad()
    def __call__(
        self,
        prompt: str = "",
        negative_prompt: str = "",
        height: int = 512,
        width: int = 688,
        target_modalities: Sequence[str] = MODALITIES,
        cond_images: Optional[Dict[str, Union[Image.Image, torch.Tensor]]] = None,
        cond_masks: Optional[Dict[str, Union[np.ndarray, torch.Tensor, Image.Image]]] = None,
        num_inference_steps: int = 30,
        cfg_scale: float = 4.0,
        cond_cfg_scale: float = 1.0,
        seed: Optional[int] = None,
        progress_bar: bool = True,
    ) -> Dict[str, Union[Dict[str, Image.Image], Dict[str, torch.Tensor]]]:
        """Run unified PRISM generation / inverse rendering / forward rendering / flexible inpainting.
        Args:
            prompt: Text prompt (use "" with cfg_scale=1.0 for RGB->X inverse rendering).
            height, width: Output resolution (must be multiples of 16; trained on 688x512 and 512x512).
            target_modalities: Modalities to participate in joint generation (default all 7).
                Any modality present in `cond_images` is automatically included in the active set.
            cond_images: Optional dict {modality: PIL.Image or Tensor[3, H, W] in [-1, 1]}.
            cond_masks: Optional dict {modality: mask[H, W] or [H/16, W/16]} where 1/True = keep
                clean condition and 0/False = generate/inpaint. If a modality is in `cond_images`
                and absent from `cond_masks`, all its patches are kept clean.
            num_inference_steps: Rectified flow Euler steps (30-50 recommended).
            cfg_scale: Text classifier-free guidance scale (1.0 disables text CFG).
            cond_cfg_scale: Conditioning modality CFG scale dropping `cond_images` in the
                unconditional branch (1.0 disables; 1.5-1.7 recommended for crisp X->RGB / relight).
            seed: Optional RNG seed.
        Returns:
            {"images": {mod: PIL.Image}, "tensors": {mod: Tensor[3, H, W] in [-1, 1]}}
        """
        if height % PATCH_STRIDE != 0 or width % PATCH_STRIDE != 0:
            raise ValueError(f"height ({height}) and width ({width}) must be divisible by {PATCH_STRIDE}")

        cond_images = cond_images or {}
        cond_masks = cond_masks or {}

        # Preserve canonical modality ordering while including any conditioned modalities
        active_set = set(target_modalities) | set(cond_images.keys())
        active_modalities = [m for m in MODALITIES if m in active_set]
        lh, lw = height // PATCH_STRIDE, width // PATCH_STRIDE
        n_tok = lh * lw

        # Encode text prompts (batched in a single Qwen3 call when text or conditioning CFG is active)
        use_text_cfg = cfg_scale > 1.0 and prompt != negative_prompt
        use_cond_cfg = cond_cfg_scale > 1.0 and bool(cond_images)
        if use_text_cfg or use_cond_cfg:
            pe_both, tid_both = self.encode_prompts([prompt, negative_prompt])
            prompt_embeds_pos, text_ids_pos = pe_both[0:1], tid_both[0:1]
            prompt_embeds_neg, text_ids_neg = pe_both[1:2], tid_both[1:2]
        else:
            prompt_embeds_pos, text_ids_pos = self.encode_prompts([prompt])
            prompt_embeds_neg, text_ids_neg = None, None

        # Encode conditioning images & latent-grid conditioning masks
        cond_latents_by_mod: Dict[str, torch.Tensor] = {}
        cond_mask_by_mod: Dict[str, torch.Tensor] = {}
        for m in active_modalities:
            if m in cond_images:
                raw = cond_images[m]
                if isinstance(raw, Image.Image):
                    t_img = pil_to_modality_tensor(raw, width=width, height=height, modality=m)
                else:
                    t_img = raw.float()
                    if t_img.ndim == 4:
                        t_img = t_img[0]
                    if t_img.shape[-2:] != (height, width):
                        t_img = torch.nn.functional.interpolate(
                            t_img.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
                        )[0]
                if m in cond_masks:
                    mk = cond_masks[m]
                    if isinstance(mk, Image.Image):
                        mk_np = (np.array(mk.convert("L")) > 127).astype(np.float32)
                    elif isinstance(mk, torch.Tensor):
                        mk_np = mk.detach().cpu().float().numpy()
                    else:
                        mk_np = np.asarray(mk, dtype=np.float32)
                    if mk_np.ndim == 3:
                        mk_np = mk_np[0]
                    mk_t = torch.from_numpy(mk_np).view(1, 1, mk_np.shape[0], mk_np.shape[1])
                    if mk_t.shape[-2:] != (lh, lw):
                        # Strict hole preservation: any 16x16 latent patch with >10% hole becomes c=0
                        hole_lat = torch.nn.functional.interpolate(1.0 - mk_t, size=(lh, lw), mode="area") > 0.10
                        keep_lat = ~hole_lat
                    else:
                        keep_lat = mk_t > 0.5
                    cond_mask_by_mod[m] = keep_lat.view(1, n_tok).to(self.device)

                    # Masked-VAE parity: neutral gray (0.0 in [-1, 1]) in hole pixels before VAE.encode
                    n_keep = int(keep_lat.sum().item())
                    if 0 < n_keep < n_tok:
                        keep_px = torch.nn.functional.interpolate(
                            keep_lat.float(), size=(height, width), mode="nearest"
                        )[0]  # (1, H, W)
                        t_img = t_img * keep_px
                else:
                    cond_mask_by_mod[m] = torch.ones((1, n_tok), dtype=torch.bool, device=self.device)

                z0 = self.encode_modality_tensor(t_img.unsqueeze(0))  # (1, 128, lh, lw)
                cond_latents_by_mod[m] = pack_latent_grid(z0)  # (1, n_tok, 128)
            else:
                cond_latents_by_mod[m] = torch.zeros((1, n_tok, 128), dtype=self.torch_dtype, device=self.device)
                cond_mask_by_mod[m] = torch.zeros((1, n_tok), dtype=torch.bool, device=self.device)

        x0_cond = torch.cat([cond_latents_by_mod[m] for m in active_modalities], dim=1)  # (1, M*n_tok, 128)
        token_is_cond = torch.cat([cond_mask_by_mod[m] for m in active_modalities], dim=1)  # (1, M*n_tok)
        cond_mask_3d = token_is_cond.unsqueeze(-1)

        # Initialize Gaussian noise across all active modality tokens (integrate Euler in fp32)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))
        x_f32 = torch.randn(x0_cond.shape, generator=gen, dtype=torch.float32).to(device=self.device)
        x_f32 = torch.where(cond_mask_3d, x0_cond.float(), x_f32)
        cond_noise = (
            torch.randn(x0_cond.shape, generator=gen, dtype=torch.float32).to(device=self.device)
            if use_cond_cfg
            else None
        )
        no_cond = torch.zeros_like(token_is_cond)

        img_ids, modality_ids = build_multimodal_ids(active_modalities, lh, lw, device=self.device)

        infer_scheduler = FlowMatchScheduler("FLUX.2")
        infer_scheduler.set_timesteps(num_inference_steps, denoising_strength=1.0, dynamic_shift_len=n_tok)

        iterator = tqdm(enumerate(infer_scheduler.timesteps), total=len(infer_scheduler.timesteps), disable=not progress_bar)
        self.dit.eval()
        for _, timestep in iterator:
            sigma = float(timestep.item()) / 1000.0
            t_in = torch.tensor([sigma], device=self.device, dtype=self.torch_dtype)
            x_in = torch.where(cond_mask_3d, x0_cond, x_f32.to(self.torch_dtype))

            with torch.amp.autocast(device_type=self.device.type, dtype=self.torch_dtype, enabled=(self.device.type == "cuda")):
                v_pos = self.dit(
                    hidden_states=x_in,
                    encoder_hidden_states=prompt_embeds_pos,
                    timestep=t_in,
                    img_ids=img_ids,
                    txt_ids=text_ids_pos,
                    modality_ids=modality_ids,
                    token_is_cond=token_is_cond,
                ).float()

                if use_text_cfg and prompt_embeds_neg is not None and text_ids_neg is not None:
                    v_neg_txt = self.dit(
                        hidden_states=x_in,
                        encoder_hidden_states=prompt_embeds_neg,
                        timestep=t_in,
                        img_ids=img_ids,
                        txt_ids=text_ids_neg,
                        modality_ids=modality_ids,
                        token_is_cond=token_is_cond,
                    ).float()
                else:
                    v_neg_txt = v_pos

                if use_cond_cfg and cond_noise is not None and prompt_embeds_neg is not None and text_ids_neg is not None:
                    x_uncond = torch.where(
                        cond_mask_3d,
                        ((1.0 - sigma) * x0_cond.float() + sigma * cond_noise).to(self.torch_dtype),
                        x_in,
                    )
                    v_uncond = self.dit(
                        hidden_states=x_uncond,
                        encoder_hidden_states=prompt_embeds_neg,
                        timestep=t_in,
                        img_ids=img_ids,
                        txt_ids=text_ids_neg,
                        modality_ids=modality_ids,
                        token_is_cond=no_cond,
                    ).float()
                    v_pred = v_uncond + cond_cfg_scale * (v_neg_txt - v_uncond) + (
                        cfg_scale * (v_pos - v_neg_txt) if use_text_cfg else 0.0
                    )
                elif use_text_cfg:
                    v_pred = v_neg_txt + cfg_scale * (v_pos - v_neg_txt)
                else:
                    v_pred = v_pos

            x_f32 = infer_scheduler.step(v_pred, timestep, x_f32)
            x_f32 = torch.where(cond_mask_3d, x0_cond.float(), x_f32)

        x = x_f32.to(self.torch_dtype)

        # Unpack & decode each modality independently via Flux2VAE
        tensors_out: Dict[str, torch.Tensor] = {}
        images_out: Dict[str, Image.Image] = {}
        for i, m in enumerate(active_modalities):
            z_tok = x[:, i * n_tok : (i + 1) * n_tok, :]
            z_grid = unpack_latent_grid(z_tok, lh, lw)
            decoded = self.decode_modality_latent(z_grid)[0].float().cpu()  # (3, H, W) in [-1, 1]
            tensors_out[m] = decoded
            images_out[m] = modality_tensor_to_pil(m, decoded)

        return {"images": images_out, "tensors": tensors_out}
