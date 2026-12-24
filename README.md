# PRISM-Flux

[![arXiv](https://img.shields.io/badge/arXiv-2504.14219-b31b1b.svg)](https://arxiv.org/abs/2504.14219)
[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-adirik%2Fprism--flux2--klein--4B-blue)](https://huggingface.co/adirik/prism-flux2-klein-4B)
[![Demo](https://img.shields.io/badge/🤗%20Demo-PRISM--Flux%20Space-yellow)](https://huggingface.co/spaces/adirik/prism-flux2-klein-4B)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Open-source replication of **PRISM** (*A Unified Framework for Photorealistic Reconstruction and Intrinsic Scene Modeling*, [arXiv:2504.14219](https://arxiv.org/abs/2504.14219)), adapted to **`black-forest-labs/FLUX.2-klein-base-4B`** under the **Apache 2.0 License**.

![PRISM-Flux Teaser](assets/teaser.png)

PRISM-Flux is a single unified 4B rectified-flow DiT that operates over **7 pixel-aligned modalities** (`RGB`, `Albedo`, `Normal`, `Depth`, `Irradiance`, `Roughness`, `Metallic`) and natively supports 5 modes:

1. **Text → RGBX** — Generate photorealistic RGB and corresponding 6 intrinsic maps jointly from text.
2. **RGB → X** — Intrinsic decomposition of real or synthetic RGB images.
3. **X → RGB** — Photorealistic forward rendering from any subset of intrinsic maps (+ optional lighting prompt).
4. **Relighting** — Decompose `RGB → X`, drop/replace Irradiance, and re-render `X → RGB` under new lighting while keeping geometry and materials fixed.
5. **Masked Editing** — Brush over a region to replace objects/materials or remove objects consistently across all RGBX channels.

---

## Architecture Overview

![PRISM-Flux Architecture](assets/prism_flux_arch.png)

- **Base backbone**: `black-forest-labs/FLUX.2-klein-base-4B` (Apache 2.0; 4B undistilled DiT + Qwen3-4B text encoder + 32-ch 8×8 FLUX.2 VAE).
- **Minimal architectural changes**: keeps the `Flux2DiT` backbone intact, only adjusting positional/modality embeddings (`t = 0, 10, ..., 60` on 4D RoPE axis 0) and applying per-token timestep modulation (`σ = 0` for clean conditioning tokens, `σ` for noisy target tokens).
- **Native resolution buckets**: `688×512` (4:3 landscape) and `512×512` (1:1 square).

### Supported Modalities

| Modality | Representation | Notes |
|---|---|---|
| `rgb` | sRGB `[0, 1]` | RGB image |
| `albedo` | sRGB diffuse albedo (`linear^(1/2.2)`) | Base surface reflectance |
| `normal` | OpenCV camera-space unit normals `[-1, 1]` | `+X` right, `+Y` down, `+Z` into scene (flip `Y, Z` for OpenGL convention) |
| `depth` | Affine-invariant `[P2, P98]` disparity (`1/z`) | Near = bright, far = dark (Inferno colormap in PNG) |
| `irradiance` | Bijective Reinhard-sRGB HDR `(e / (1 + e))^(1/2.2)` | Invertible to linear HDR via `decode_irradiance_hdr` |
| `roughness` | Linear PBR roughness `[0, 1]` | Grayscale 3-ch |
| `metallic` | Linear PBR metallic `[0, 1]` | Grayscale 3-ch |

---

## Installation

```bash
git clone https://github.com/alaradirik/prism-flux.git
cd prism-flux2-klein
pip install -r requirements.txt
# or editable install:
# pip install -e ".[demo]"
```

> **VRAM note**: Full bf16 weights (PRISM DiT ~7.8 GB + Qwen3-4B ~8 GB + VAE ~0.35 GB) fit on a single 24–32 GB+ GPU. Pass `--cpu_offload` (or `cpu_offload=True`) to keep Qwen3-4B on CPU between prompt encodings for 16–24 GB GPUs.

---

## Interactive Gradio Demo

Launch the 5-tab interactive demo (loads `adirik/prism-flux2-klein-4B` automatically from Hugging Face):

```bash
python app.py
# Public link or lower VRAM:
python app.py --share --cpu_offload --preload
```

---

## CLI Usage (`inference.py`)

All 5 modes are available from `inference.py` (pass `--save_raw_npy` to also export decoded float32 physical `.npy` maps, and `--cpu_offload` for lower VRAM):

### 1. Text → RGBX
```bash
python inference.py --mode t2rgbx \
  --prompt "A sunlit modern Scandinavian living room with warm oak plank floors, a matte cream linen sofa, and a brushed brass floor lamp." \
  --width 688 --height 512 --steps 30 --cfg_scale 4.0 --seed 42 \
  --output_dir outputs/t2rgbx
```

### 2. RGB → X (Intrinsic Decomposition)
```bash
python inference.py --mode rgb2x \
  --rgb examples/demo_assets/real_woman_cafe/rgb.png \
  --width 688 --height 512 --steps 30 --seed 42 \
  --output_dir outputs/rgb2x --save_raw_npy
```

### 3. X → RGB (Forward Rendering)
```bash
python inference.py --mode x2rgb \
  --albedo examples/demo_assets/yellowparrot/albedo.png \
  --normal examples/demo_assets/yellowparrot/normal.png \
  --depth examples/demo_assets/yellowparrot/depth.png \
  --roughness examples/demo_assets/yellowparrot/roughness.png \
  --metallic examples/demo_assets/yellowparrot/metallic.png \
  --prompt "A cozy vintage jazz lounge illuminated by warm golden brass chandeliers." \
  --output_dir outputs/x2rgb
```

### 4. Relighting
```bash
python inference.py --mode relight \
  --rgb examples/demo_assets/real_room_maw/rgb.png \
  --prompt "Warm golden-hour sunset sunlight streaming through the corner windows, casting long amber light rays." \
  --output_dir outputs/relight
```

### 5. Masked Editing
```bash
# Using a white=edit brush mask (pass --invert_mask; omit if white=keep)
python inference.py --mode inpaint \
  --rgb examples/demo_assets/hypersim_val_01/rgb.png \
  --mask examples/demo_assets/hypersim_val_01/scribble_couch.png --invert_mask \
  --prompt "A sunlit modern attic living room with a rich cognac brown leather sofa in the center on the oak wood floor." \
  --output_dir outputs/inpaint
```

---

## Python API

```python
import torch
from PIL import Image
from diffsynth.pipelines.flux2_prism import Flux2PRISMPipeline

pipe = Flux2PRISMPipeline.from_pretrained(
    "adirik/prism-flux2-klein-4B",
    device="cuda",
    torch_dtype=torch.bfloat16,
    cpu_offload=False,  # set True for 16-24 GB GPUs
)

# 1. Text -> RGBX
out = pipe(
    prompt="A sleek commercial espresso bar with polished dark marble countertops and warm amber pendant lights.",
    width=688,
    height=512,
    num_inference_steps=30,
    cfg_scale=4.0,
    seed=101,
)
for name, img in out["images"].items():
    img.save(f"t2rgbx_{name}.png")

# 2. RGB -> X
photo = Image.open("examples/demo_assets/real_room_maw/rgb.png").convert("RGB")
decomp = pipe(
    prompt="",
    cond_images={"rgb": photo},
    width=688,
    height=512,
    num_inference_steps=30,
    cfg_scale=1.0,
    seed=42,
)
decomp["images"]["albedo"].save("albedo.png")
decomp["images"]["normal"].save("normal.png")

# 3. X -> RGB
rendered = pipe(
    prompt="A cozy vintage jazz lounge illuminated by warm golden brass chandeliers.",
    cond_images={
        "albedo": Image.open("examples/demo_assets/yellowparrot/albedo.png").convert("RGB"),
        "normal": Image.open("examples/demo_assets/yellowparrot/normal.png").convert("RGB"),
        "depth": Image.open("examples/demo_assets/yellowparrot/depth.png").convert("RGB"),
        "roughness": Image.open("examples/demo_assets/yellowparrot/roughness.png").convert("RGB"),
        "metallic": Image.open("examples/demo_assets/yellowparrot/metallic.png").convert("RGB"),
    },
    width=688,
    height=512,
    num_inference_steps=30,
    cfg_scale=4.0,
    cond_cfg_scale=1.6,
    seed=42,
)
rendered["images"]["rgb"].save("x2rgb.png")
```

---

## Benchmark Summary

Zero-shot evaluation against the original PRISM paper ([arXiv:2504.14219v2](https://arxiv.org/abs/2504.14219)):

| Benchmark | Metric | PRISM-Flux (4B) | PRISM Paper |
|---|---|---:|---:|
| **Hypersim Test** | Albedo PSNR ↑ / LPIPS ↓ | `18.76` / `0.178` | `19.3` / `0.18` |
| | Normal PSNR ↑ / LPIPS ↓ | `19.08` / `0.228` | `19.9` / `0.18` |
| | Irradiance PSNR ↑ / LPIPS ↓ | `18.08` / `0.217` | `18.5` / `0.20` |
| | Diffuse Recon. PSNR ↑ / LPIPS ↓ | `21.48` / `0.137` | `22.38` / `0.15` |
| **InteriorVerse Test** | Albedo PSNR ↑ / LPIPS ↓ | `19.81` / `0.148` | `19.9` / `0.14` |
| | Normal PSNR ↑ / LPIPS ↓ | **`22.10`** / **`0.127`** | `21.2` / `0.15` |
| **MAW Real Albedo** | Intensity (×100) ↓ / CIEDE2000 ↓ | **`0.43`** / `4.10` | `0.71` / `3.92` |
| **NYU-v2 Test** | Depth AbsRel ↓ / δ₁ ↑ | **`0.050`** / **`0.973`** | `0.061` / `0.922` |
| **ETH3D High-Res** | Depth AbsRel ↓ / δ₁ ↑ | **`0.040`** / **`0.983`** | `0.142` / `0.836` |

---

## License & Acknowledgements

This repository and model weights are released under the **[Apache License 2.0](LICENSE)**.

- Built on [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (Apache 2.0) and Qwen3-4B (Apache 2.0).
- Inference core adapted from [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (Apache 2.0).

## Citation

If you find this model or code useful, please cite the original PRISM paper:

```bibtex
@inproceedings{Dirik2025PRISMAU,
  title={PRISM: A Unified Framework for Photorealistic Reconstruction and Intrinsic Scene Modeling},
  author={Alara Dirik and Tuan-Feng Y. Wang and Duygu Ceylan and Stefanos P. Zafeiriou and Anna Fr{\"u}hst{\"u}ck},
  booktitle={International Conference on Pattern Recognition},
  year={2025},
  url={https://api.semanticscholar.org/CorpusID:277955224}
}
```
