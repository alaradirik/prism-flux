#!/usr/bin/env python3
"""Interactive Gradio Demo for PRISM-Flux (FLUX.2-klein-base-4B).
5 unified modes powered by a single model loaded from Hugging Face:
  1. Text -> RGBX   : Prompt -> full pixel-aligned RGBX set (RGB + 6 intrinsic maps).
  2. RGB -> X       : Upload an RGB photo -> decomposes into Albedo, Normal, Depth, Irradiance, Roughness, Metallic.
  3. X -> RGB       : Provide any subset of intrinsic maps + optional prompt -> renders photorealistic RGB.
  4. Relighting     : Upload an RGB photo + desired lighting -> internally runs RGB->X, omits Irradiance, and re-renders X->RGB.
  5. Masked Editing : Paint over a region on an RGB photo + edit prompt -> internally runs RGB->X and edits the masked region across RGBX.
Launch:
    python app.py
    python app.py --model_id adirik/prism-flux2-klein-4B --share
    python app.py --cpu_offload   # for 16-24 GB GPUs
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffsynth.pipelines.flux2_prism import DEFAULT_HF_REPO, Flux2PRISMPipeline
from prism.modalities import MODALITIES

BUCKETS_UI: Dict[str, Tuple[int, int]] = {
    "4:3 Landscape (688×512)": (688, 512),
    "1:1 Square (512×512)": (512, 512),
}
RELIGHT_LOCKED_MODALITIES = ["albedo", "depth", "metallic", "normal", "roughness"]
DEMO_ASSETS = REPO_ROOT / "examples" / "demo_assets"

_PIPE: Optional[Flux2PRISMPipeline] = None
_ACTIVE_KEY: Tuple[str, Optional[str], bool] = ("", None, False)


def auto_bucket(im: Image.Image) -> Tuple[int, int]:
    """Pick the closest PRISM resolution bucket automatically from an uploaded image's aspect ratio."""
    ar = im.width / max(im.height, 1)
    return (688, 512) if ar >= 1.15 else (512, 512)


def get_pipeline(
    model_id: str,
    prism_checkpoint: Optional[str] = None,
    cpu_offload: bool = False,
) -> Flux2PRISMPipeline:
    global _PIPE, _ACTIVE_KEY
    key = (model_id, prism_checkpoint, cpu_offload)
    if _PIPE is None or _ACTIVE_KEY != key:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        _PIPE = Flux2PRISMPipeline.from_pretrained(
            pretrained_model_name_or_path=model_id,
            prism_checkpoint=prism_checkpoint,
            device=device,
            torch_dtype=dtype,
            cpu_offload=cpu_offload,
        )
        _ACTIVE_KEY = key
    return _PIPE


def make_full_rgbx_set(images: Dict[str, Image.Image], order: Sequence[str] = MODALITIES) -> Image.Image:
    keys = [m for m in order if m in images]
    if not keys:
        return Image.new("RGB", (512, 256), (20, 20, 20))
    w, h = images[keys[0]].size
    header = 26
    canvas = Image.new("RGB", (w * len(keys), h + header), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    for i, m in enumerate(keys):
        draw.text((i * w + 8, 6), m.upper(), fill=(240, 240, 240))
        canvas.paste(images[m].resize((w, h), Image.Resampling.BILINEAR), (i * w, header))
    return canvas


def make_side_by_side(left: Image.Image, right: Image.Image, left_lbl: str = "Input", right_lbl: str = "Output") -> Image.Image:
    w, h = right.size
    left_r = left.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    header = 26
    canvas = Image.new("RGB", (w * 2 + 4, h + header), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), left_lbl, fill=(240, 240, 240))
    draw.text((w + 12, 6), right_lbl, fill=(240, 240, 240))
    canvas.paste(left_r, (0, header))
    canvas.paste(right.convert("RGB"), (w + 4, header))
    return canvas


def images_to_gallery(images: Dict[str, Image.Image], order: Sequence[str] = MODALITIES) -> List[Tuple[Image.Image, str]]:
    return [(images[m], m.upper()) for m in order if m in images]


def _extract_editor_image_and_mask(
    editor_val: Any,
    preset_rgb: Optional[Image.Image],
    preset_mask: Optional[Image.Image],
) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    """Extract (rgb_pil, edit_hole_mask_L) from Gradio ImageEditor (or preset example fallback)."""
    rgb_img: Optional[Image.Image] = None
    edit_mask: Optional[Image.Image] = None

    if isinstance(editor_val, dict):
        bg = editor_val.get("background")
        if bg is not None:
            rgb_img = bg.convert("RGB") if isinstance(bg, Image.Image) else Image.fromarray(bg).convert("RGB")
        layers = editor_val.get("layers") or []
        if layers and rgb_img is not None:
            union = np.zeros((rgb_img.height, rgb_img.width), dtype=np.uint8)
            for layer in layers:
                if layer is None:
                    continue
                arr = np.array(
                    layer.convert("RGBA") if isinstance(layer, Image.Image) else Image.fromarray(layer).convert("RGBA")
                )
                if arr.shape[:2] != (rgb_img.height, rgb_img.width):
                    arr = np.array(
                        Image.fromarray(arr).resize((rgb_img.width, rgb_img.height), Image.Resampling.NEAREST)
                    )
                union = np.maximum(union, (arr[..., 3] > 10).astype(np.uint8) * 255)
            if union.max() > 0:
                edit_mask = Image.fromarray(union, mode="L")
    elif isinstance(editor_val, Image.Image):
        rgb_img = editor_val.convert("RGB")

    if rgb_img is None and preset_rgb is not None:
        rgb_img = preset_rgb.convert("RGB")
    if edit_mask is None and preset_mask is not None:
        edit_mask = preset_mask.convert("L")
    return rgb_img, edit_mask


def build_demo(
    model_id: str,
    prism_checkpoint: Optional[str] = None,
    cpu_offload: bool = False,
) -> gr.Blocks:
    def _asset(name: str, fname: str) -> Optional[str]:
        p = DEMO_ASSETS / name / fname
        return str(p) if p.is_file() else None

    # ------------------------------------------------------------------
    # Handlers (each mode handles all internal passes)
    # ------------------------------------------------------------------
    def run_t2rgbx(prompt, aspect_key, steps, cfg, seed, neg_prompt):
        w, h = BUCKETS_UI[aspect_key]
        pipe = get_pipeline(model_id, prism_checkpoint, cpu_offload)
        out = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt or "",
            height=h,
            width=w,
            target_modalities=MODALITIES,
            num_inference_steps=int(steps),
            cfg_scale=float(cfg),
            seed=int(seed),
            progress_bar=False,
        )
        imgs = out["images"]
        return make_full_rgbx_set(imgs), images_to_gallery(imgs)

    def run_rgb2x(rgb_in, steps, seed):
        if rgb_in is None:
            raise gr.Error("Upload or pick an RGB photo first.")
        w, h = auto_bucket(rgb_in)
        pipe = get_pipeline(model_id, prism_checkpoint, cpu_offload)
        out = pipe(
            prompt="",
            height=h,
            width=w,
            target_modalities=MODALITIES,
            cond_images={"rgb": rgb_in.convert("RGB")},
            num_inference_steps=int(steps),
            cfg_scale=1.0,
            seed=int(seed),
            progress_bar=False,
        )
        imgs = out["images"]
        return make_full_rgbx_set(imgs), images_to_gallery(imgs)

    def run_x2rgb(albedo, normal, depth, irradiance, roughness, metallic, prompt, steps, cfg, cond_cfg, seed):
        cond: Dict[str, Image.Image] = {}
        ref_im: Optional[Image.Image] = None
        for m, im in [
            ("albedo", albedo),
            ("normal", normal),
            ("depth", depth),
            ("irradiance", irradiance),
            ("roughness", roughness),
            ("metallic", metallic),
        ]:
            if im is not None:
                c_im = im.convert("RGB")
                cond[m] = c_im
                if ref_im is None:
                    ref_im = c_im
        if not cond or ref_im is None:
            raise gr.Error("Provide at least one intrinsic map (e.g., Albedo, Normal, Depth).")
        w, h = auto_bucket(ref_im)
        pipe = get_pipeline(model_id, prism_checkpoint, cpu_offload)
        out = pipe(
            prompt=prompt or "",
            height=h,
            width=w,
            target_modalities=MODALITIES,
            cond_images=cond,
            num_inference_steps=int(steps),
            cfg_scale=float(cfg),
            cond_cfg_scale=float(cond_cfg),
            seed=int(seed),
            progress_bar=False,
        )
        imgs = out["images"]
        return imgs["rgb"], make_full_rgbx_set(imgs), images_to_gallery(imgs)

    def run_relight(rgb_in, lighting_prompt, target_irr, steps_inv, steps_rel, cfg, cond_cfg, seed):
        """Internal two-stage relighting: RGB -> X, then X (omitting Irradiance) + lighting prompt -> RGB + Irradiance."""
        if rgb_in is None:
            raise gr.Error("Upload or pick an RGB photo first.")
        w, h = auto_bucket(rgb_in)
        pipe = get_pipeline(model_id, prism_checkpoint, cpu_offload)

        # Stage 1: internal RGB -> X decomposition
        inv = pipe(
            prompt="",
            height=h,
            width=w,
            target_modalities=MODALITIES,
            cond_images={"rgb": rgb_in.convert("RGB")},
            num_inference_steps=int(steps_inv),
            cfg_scale=1.0,
            seed=int(seed),
            progress_bar=False,
        )
        # Stage 2: X -> RGB with Irradiance omitted (or replaced by optional target Irradiance map)
        cond: Dict[str, object] = {m: inv["tensors"][m] for m in RELIGHT_LOCKED_MODALITIES if m in inv["tensors"]}
        if target_irr is not None:
            cond["irradiance"] = target_irr.convert("RGB")
        relit = pipe(
            prompt=lighting_prompt or "",
            height=h,
            width=w,
            target_modalities=MODALITIES,
            cond_images=cond,
            num_inference_steps=int(steps_rel),
            cfg_scale=float(cfg),
            cond_cfg_scale=float(cond_cfg),
            seed=int(seed) + 1,
            progress_bar=False,
        )
        imgs = relit["images"]
        compare = make_side_by_side(rgb_in, imgs["rgb"], "Original RGB", "Relit RGB")
        return compare, make_full_rgbx_set(imgs), images_to_gallery(imgs)

    def run_masked_edit(editor_val, edit_prompt, preset_rgb, preset_mask, steps, cfg, seed):
        """Internal unified masked editing: RGB -> X, then coupled masked RGBX editing with masked-VAE parity."""
        rgb_in, edit_hole_mask = _extract_editor_image_and_mask(editor_val, preset_rgb, preset_mask)
        if rgb_in is None:
            raise gr.Error("Upload an image and paint over the region to edit (or click an example below).")
        if edit_hole_mask is None:
            raise gr.Error("Paint over the region you want to edit using the brush tool.")

        w, h = auto_bucket(rgb_in)
        pipe = get_pipeline(model_id, prism_checkpoint, cpu_offload)
        hole_np = np.array(edit_hole_mask.convert("L").resize((w, h), Image.Resampling.NEAREST)) > 127
        keep_np = (~hole_np).astype(np.float32)

        rgb_r = np.array(rgb_in.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        preview_np = rgb_r.copy()
        preview_np[hole_np] = (0.45 * preview_np[hole_np] + 0.55 * np.array([239, 68, 68])).astype(np.uint8)
        masked_preview = Image.fromarray(preview_np)

        # Stage 1: internal RGB -> X decomposition to preserve intrinsics outside the painted region
        inv = pipe(
            prompt="",
            height=h,
            width=w,
            target_modalities=MODALITIES,
            cond_images={"rgb": rgb_in},
            num_inference_steps=max(16, int(steps) // 2),
            cfg_scale=1.0,
            seed=int(seed),
            progress_bar=False,
        )
        # Stage 2: coupled RGBX masked edit (masked-VAE neutral-gray parity applied inside pipe)
        cond_imgs: Dict[str, object] = {"rgb": rgb_in}
        for m in MODALITIES:
            if m != "rgb":
                cond_imgs[m] = inv["tensors"][m]
        cond_masks = {m: keep_np for m in MODALITIES}

        out = pipe(
            prompt=edit_prompt or "",
            height=h,
            width=w,
            target_modalities=MODALITIES,
            cond_images=cond_imgs,
            cond_masks=cond_masks,
            num_inference_steps=int(steps),
            cfg_scale=float(cfg),
            seed=int(seed) + 1,
            progress_bar=False,
        )
        imgs = out["images"]
        # Soft-feather composite original crisp RGB outside the painted region
        alpha = cv2.GaussianBlur(hole_np.astype(np.float32), (15, 15), 3.5)[..., None]
        ed_np = np.array(imgs["rgb"].convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
        comp_rgb = Image.fromarray(
            np.clip(alpha * ed_np + (1.0 - alpha) * rgb_r.astype(np.float32), 0, 255).round().astype(np.uint8)
        )
        imgs = {**imgs, "rgb": comp_rgb}
        cmp_img = make_side_by_side(masked_preview, comp_rgb, "Masked Input", "Edited RGB")
        return cmp_img, make_full_rgbx_set(imgs), images_to_gallery(imgs)

    # ------------------------------------------------------------------
    # Gradio Blocks UI
    # ------------------------------------------------------------------
    with gr.Blocks(title="PRISM-Flux Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # PRISM-Flux
            Unified **Text → RGBX**, **RGB → X**, **X → RGB**, **Relighting**, and **Masked Editing** on `FLUX.2-klein-base-4B`
            (7 pixel-aligned channels: `RGB`, `Albedo`, `Normal`, `Depth`, `Irradiance`, `Roughness`, `Metallic`).
            """
        )

        with gr.Tabs():
            # ==================== TAB 1: TEXT -> RGBX ====================
            with gr.Tab("Text → RGBX"):
                gr.Markdown("Describe a scene (including object materials, colors, and lighting) to synthesize the full 7-channel RGBX set.")
                with gr.Row():
                    with gr.Column(scale=1):
                        t1_prompt = gr.Textbox(
                            label="Scene Prompt",
                            lines=3,
                            value="A sunlit modern Scandinavian living room with warm oak plank floors, a matte cream linen sofa, a brushed brass floor lamp, glossy ceramic vases, and soft daylight streaming through tall windows.",
                        )
                        t1_aspect = gr.Radio(
                            list(BUCKETS_UI.keys()),
                            value="4:3 Landscape (688×512)",
                            label="Aspect Ratio",
                        )
                        t1_btn = gr.Button("Generate Full RGBX Set", variant="primary")
                        with gr.Accordion("Advanced Settings", open=False):
                            t1_neg = gr.Textbox(label="Negative Prompt", value="")
                            t1_steps = gr.Slider(10, 60, value=30, step=1, label="Steps")
                            t1_cfg = gr.Slider(1.0, 8.0, value=4.0, step=0.5, label="CFG Scale")
                            t1_seed = gr.Number(value=42, precision=0, label="Seed")
                    with gr.Column(scale=2):
                        t1_full = gr.Image(label="Full RGBX Set", type="pil")
                        t1_gal = gr.Gallery(label="Individual Maps", columns=4, height=340)

                gr.Examples(
                    examples=[
                        [
                            "A sunlit modern Scandinavian living room with warm oak plank floors, a matte cream linen sofa, a brushed brass floor lamp, glossy ceramic vases, and soft daylight streaming through tall windows.",
                            "4:3 Landscape (688×512)",
                            42,
                        ],
                        [
                            "A sleek commercial espresso bar with polished dark marble countertops, brushed stainless steel espresso machine, matte terracotta tile backsplash, and warm amber pendant lights casting crisp reflections.",
                            "4:3 Landscape (688×512)",
                            101,
                        ],
                        [
                            "A woman in a matte olive linen jacket standing by a sunlit cafe window, realistic skin and facial detail, warm morning light from the left, ceramic cup on a rough oak table.",
                            "1:1 Square (512×512)",
                            77,
                        ],
                        [
                            "Rain-slicked European stone street at dusk with matte ochre plaster buildings, dark green wooden shutters, glowing warm brass streetlamps reflecting sharply on wet grey cobblestones.",
                            "4:3 Landscape (688×512)",
                            202,
                        ],
                    ],
                    inputs=[t1_prompt, t1_aspect, t1_seed],
                    label="Examples (Click to Fill, then Generate)",
                )

            # ==================== TAB 2: RGB -> X ====================
            with gr.Tab("RGB → X"):
                gr.Markdown("Upload any photo to decompose it into pixel-aligned Albedo, Normal, Depth, Irradiance, Roughness, and Metallic maps.")
                with gr.Row():
                    with gr.Column(scale=1):
                        t2_rgb = gr.Image(label="Input RGB Photo", type="pil")
                        t2_btn = gr.Button("Decompose to Full RGBX Set", variant="primary")
                        with gr.Accordion("Advanced Settings", open=False):
                            t2_steps = gr.Slider(10, 60, value=30, step=1, label="Steps")
                            t2_seed = gr.Number(value=42, precision=0, label="Seed")
                    with gr.Column(scale=2):
                        t2_full = gr.Image(label="Full RGBX Set", type="pil")
                        t2_gal = gr.Gallery(label="Individual Maps", columns=4, height=340)

                t2_ex = [
                    [_asset(name, "rgb.png")]
                    for name in (
                        "real_woman_kitchen",
                        "real_woman_cafe",
                        "real_human_outdoor",
                        "real_room_maw",
                        "real_office_eth3d",
                        "real_courtyard_eth3d",
                        "hypersim_val_01",
                        "yellowparrot",
                    )
                    if _asset(name, "rgb.png")
                ]
                if t2_ex:
                    gr.Examples(examples=t2_ex, inputs=[t2_rgb], label="Examples")

            # ==================== TAB 3: X -> RGB ====================
            with gr.Tab("X → RGB"):
                gr.Markdown("Provide any combination of intrinsic maps (plus an optional scene/lighting prompt) to render a photorealistic RGB image.")
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Row():
                            t3_alb = gr.Image(label="Albedo", type="pil", height=180)
                            t3_nrm = gr.Image(label="Normal", type="pil", height=180)
                            t3_dep = gr.Image(label="Depth", type="pil", height=180)
                        with gr.Row():
                            t3_irr = gr.Image(label="Irradiance", type="pil", height=180)
                            t3_rgh = gr.Image(label="Roughness", type="pil", height=180)
                            t3_met = gr.Image(label="Metallic", type="pil", height=180)
                        t3_prompt = gr.Textbox(
                            label="Lighting / Scene Prompt (optional)",
                            lines=3,
                            value="A bright sunlit interior room with crisp natural daylight and soft shadows.",
                        )
                        t3_btn = gr.Button("Render RGB", variant="primary")
                        with gr.Accordion("Advanced Settings", open=False):
                            t3_steps = gr.Slider(10, 60, value=30, step=1, label="Steps")
                            t3_cfg = gr.Slider(1.0, 8.0, value=4.0, step=0.5, label="Text CFG Scale")
                            t3_cond_cfg = gr.Slider(1.0, 2.5, value=1.6, step=0.1, label="Intrinsic Conditioning CFG")
                            t3_seed = gr.Number(value=42, precision=0, label="Seed")
                    with gr.Column(scale=1):
                        t3_rgb = gr.Image(label="Rendered RGB", type="pil")
                        t3_full = gr.Image(label="Full RGBX Set", type="pil")
                        t3_gal = gr.Gallery(label="Individual Maps", columns=4, height=260)

                t3_ex = []
                if _asset("hypersim_val_01", "albedo.png"):
                    t3_ex.append([
                        _asset("hypersim_val_01", "albedo.png"),
                        _asset("hypersim_val_01", "normal.png"),
                        _asset("hypersim_val_01", "depth.png"),
                        _asset("hypersim_val_01", "irradiance.png"),
                        None,
                        None,
                        "A sunlit attic living room with warm natural daylight from skylights and oak wood floors.",
                    ])
                if _asset("yellowparrot", "albedo.png"):
                    t3_ex.append([
                        _asset("yellowparrot", "albedo.png"),
                        _asset("yellowparrot", "normal.png"),
                        _asset("yellowparrot", "depth.png"),
                        None,
                        _asset("yellowparrot", "roughness.png"),
                        _asset("yellowparrot", "metallic.png"),
                        "A cozy vintage jazz lounge illuminated by warm golden brass chandeliers and soft amber table lamps.",
                    ])
                if _asset("southfrance", "albedo.png"):
                    t3_ex.append([
                        _asset("southfrance", "albedo.png"),
                        _asset("southfrance", "normal.png"),
                        _asset("southfrance", "depth.png"),
                        None,
                        _asset("southfrance", "roughness.png"),
                        _asset("southfrance", "metallic.png"),
                        "A sunny Mediterranean courtyard in bright late-afternoon sunlight with crisp shadows.",
                    ])
                if t3_ex:
                    gr.Examples(
                        examples=t3_ex,
                        inputs=[t3_alb, t3_nrm, t3_dep, t3_irr, t3_rgh, t3_met, t3_prompt],
                        label="Examples",
                    )

            # ==================== TAB 4: RELIGHTING ====================
            with gr.Tab("Relighting"):
                gr.Markdown("Upload an RGB photo and describe the new lighting — internally decomposes `RGB → X`, omits Irradiance, and re-renders `X → RGB` while keeping scene geometry and materials fixed.")
                with gr.Row():
                    with gr.Column(scale=1):
                        t4_rgb = gr.Image(label="Input RGB Photo", type="pil")
                        t4_prompt = gr.Textbox(
                            label="Desired Lighting",
                            lines=2,
                            value="Warm golden-hour sunset sunlight streaming through the corner windows, casting long amber light rays and soft warm shadows across the bedroom walls and curtains.",
                        )
                        t4_btn = gr.Button("Relight Photo", variant="primary")
                        with gr.Accordion("Advanced Settings", open=False):
                            t4_irr = gr.Image(label="Optional Target Irradiance Map", type="pil", height=140)
                            t4_steps_inv = gr.Slider(10, 50, value=25, step=1, label="Decomposition Steps")
                            t4_steps_rel = gr.Slider(10, 60, value=30, step=1, label="Relighting Steps")
                            t4_cfg = gr.Slider(1.0, 8.0, value=4.5, step=0.5, label="Text CFG Scale")
                            t4_cond_cfg = gr.Slider(1.0, 2.5, value=1.6, step=0.1, label="Intrinsic Conditioning CFG")
                            t4_seed = gr.Number(value=42, precision=0, label="Seed")
                    with gr.Column(scale=1):
                        t4_cmp = gr.Image(label="Original vs. Relit RGB", type="pil")
                        t4_full = gr.Image(label="Full RGBX Set", type="pil")
                        t4_gal = gr.Gallery(label="Individual Maps", columns=4, height=260)

                t4_ex = []
                for name, pr in [
                    ("real_room_maw", "Warm golden-hour sunset sunlight streaming through the corner windows, casting long amber light rays and soft warm shadows across the bedroom walls and curtains."),
                    ("real_room_maw", "Cozy night lighting with cool blue moonlight outside the windows and a warm glowing amber bedside table lamp illuminating the oak headboard and bed."),
                    ("real_office_eth3d", "Bright crisp morning sunlight streaming through the tall arched window, illuminating the desk and monitors with cool natural daylight and soft shadows."),
                    ("real_office_eth3d", "Cozy late-night office with dark blue night sky outside the tall arched window, warm golden amber desk lamp glowing on the left, and cool cyan light reflecting from the monitors."),
                    ("real_courtyard_eth3d", "Dramatic late-afternoon golden-hour sun hitting the red brick wall at a low angle, casting crisp long shadows across the wooden picnic bench and courtyard."),
                    ("real_courtyard_eth3d", "Blue-hour twilight European courtyard with cool indigo evening light and warm golden cafe string lights casting a cozy amber glow across the wooden picnic bench and red brick wall."),
                    ("real_woman_cafe", "Warm late-afternoon golden-hour sunlight streaming from the right window across the cafe counter, oak wood, and woman's face."),
                    ("hypersim_val_01", "Cozy evening attic living room illuminated by warm glowing amber lamps and candlelight on the dining table, deep cool blue twilight visible through the windows and skylights."),
                ]:
                    p = _asset(name, "rgb.png")
                    if p:
                        t4_ex.append([p, pr])
                if t4_ex:
                    gr.Examples(examples=t4_ex, inputs=[t4_rgb, t4_prompt], label="Examples")

            # ==================== TAB 5: MASKED EDITING ====================
            with gr.Tab("Masked Editing"):
                gr.Markdown("Upload a photo, brush over the region to edit, and describe the desired scene — internally decomposes `RGB → X` and edits the masked region consistently across all RGBX channels.")
                with gr.Row():
                    with gr.Column(scale=1):
                        t5_editor = gr.ImageEditor(
                            label="Upload Photo & Brush Over Region to Edit",
                            type="pil",
                            brush=gr.Brush(default_size=40, colors=["#ef4444"]),
                            height=380,
                        )
                        t5_prompt = gr.Textbox(
                            label="Edit Prompt (describe the edited object / material in the scene)",
                            lines=2,
                            value="A sunlit attic living room with a rich cognac brown glossy leather sofa in the center on the oak wood floor.",
                        )
                        t5_btn = gr.Button("Edit Masked Region", variant="primary")
                        with gr.Accordion("Advanced Settings", open=False):
                            t5_steps = gr.Slider(10, 60, value=30, step=1, label="Steps")
                            t5_cfg = gr.Slider(1.0, 8.0, value=5.0, step=0.5, label="CFG Scale")
                            t5_seed = gr.Number(value=42, precision=0, label="Seed")
                            with gr.Row():
                                t5_preset_rgb = gr.Image(label="Preset RGB (auto-filled by examples)", type="pil", height=120)
                                t5_preset_mask = gr.Image(label="Preset Mask (auto-filled by examples)", type="pil", height=120)
                    with gr.Column(scale=1):
                        t5_cmp = gr.Image(label="Masked Input vs. Edited RGB", type="pil")
                        t5_full = gr.Image(label="Full RGBX Set", type="pil")
                        t5_gal = gr.Gallery(label="Individual Maps", columns=4, height=260)

                def _sync_preset_to_editor(rgb_p, mask_p):
                    if rgb_p is None:
                        return gr.update()
                    bg = rgb_p.convert("RGB")
                    if mask_p is None:
                        return {"background": bg, "layers": [], "composite": bg}
                    mk = np.array(mask_p.convert("L").resize(bg.size, Image.Resampling.NEAREST)) > 127
                    layer_rgba = np.zeros((bg.height, bg.width, 4), dtype=np.uint8)
                    layer_rgba[mk] = [239, 68, 68, 150]
                    layer_pil = Image.fromarray(layer_rgba, mode="RGBA")
                    comp = Image.alpha_composite(bg.convert("RGBA"), layer_pil).convert("RGB")
                    return {"background": bg, "layers": [layer_pil], "composite": comp}

                t5_preset_mask.change(_sync_preset_to_editor, inputs=[t5_preset_rgb, t5_preset_mask], outputs=[t5_editor])

                t5_ex = []
                for name, mfile, pr in [
                    (
                        "hypersim_val_01",
                        "scribble_couch.png",
                        "A sunlit modern attic living room with a rich cognac brown leather sofa in the center on the oak wood floor.",
                    ),
                    (
                        "real_woman_kitchen",
                        "scribble_sweater.png",
                        "A young woman with blonde ponytail wearing a solid deep emerald green ribbed knit wool sweater in a sunlit oak kitchen.",
                    ),
                    (
                        "real_room_maw",
                        "scribble_chair.png",
                        "A sunlit apartment bedroom with a clean empty white window seat cushion and sunlit corner wall by the patterned curtains.",
                    ),
                    (
                        "real_courtyard_eth3d",
                        "scribble_bench.png",
                        "An open European red-brick courtyard with clean empty grey asphalt pavement beside the sunlit brick wall and white sofa.",
                    ),
                ]:
                    rp, mp = _asset(name, "rgb.png"), _asset(name, mfile)
                    if rp and mp:
                        t5_ex.append([rp, mp, pr])
                if t5_ex:
                    gr.Examples(
                        examples=t5_ex,
                        inputs=[t5_preset_rgb, t5_preset_mask, t5_prompt],
                        label="Examples (Click to Load Photo + Brush Mask into Editor)",
                    )

        # Wire buttons
        t1_btn.click(
            run_t2rgbx,
            inputs=[t1_prompt, t1_aspect, t1_steps, t1_cfg, t1_seed, t1_neg],
            outputs=[t1_full, t1_gal],
        )
        t2_btn.click(
            run_rgb2x,
            inputs=[t2_rgb, t2_steps, t2_seed],
            outputs=[t2_full, t2_gal],
        )
        t3_btn.click(
            run_x2rgb,
            inputs=[t3_alb, t3_nrm, t3_dep, t3_irr, t3_rgh, t3_met, t3_prompt, t3_steps, t3_cfg, t3_cond_cfg, t3_seed],
            outputs=[t3_rgb, t3_full, t3_gal],
        )
        t4_btn.click(
            run_relight,
            inputs=[t4_rgb, t4_prompt, t4_irr, t4_steps_inv, t4_steps_rel, t4_cfg, t4_cond_cfg, t4_seed],
            outputs=[t4_cmp, t4_full, t4_gal],
        )
        t5_btn.click(
            run_masked_edit,
            inputs=[t5_editor, t5_prompt, t5_preset_rgb, t5_preset_mask, t5_steps, t5_cfg, t5_seed],
            outputs=[t5_cmp, t5_full, t5_gal],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch PRISM-Flux interactive Gradio demo.")
    parser.add_argument(
        "--model_id",
        type=str,
        default=os.environ.get("PRISM_MODEL_ID", DEFAULT_HF_REPO),
        help=f"Hugging Face repo ID or local bundled directory (default: {DEFAULT_HF_REPO})",
    )
    parser.add_argument("--prism_checkpoint", type=str, default=None, help="Optional custom PRISM DiT checkpoint path")
    parser.add_argument("--cpu_offload", action="store_true", help="Offload Qwen3-4B text encoder to CPU between calls")
    parser.add_argument("--preload", action="store_true", help="Download and load the pipeline before starting the server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public gradio.live link")
    args = parser.parse_args()

    print(
        f"[PRISM-Flux Demo] model_id={args.model_id} | cpu_offload={args.cpu_offload} | host={args.host}:{args.port}",
        flush=True,
    )
    if args.preload:
        get_pipeline(args.model_id, args.prism_checkpoint, args.cpu_offload)

    demo = build_demo(args.model_id, args.prism_checkpoint, args.cpu_offload)
    demo.queue(max_size=16).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
