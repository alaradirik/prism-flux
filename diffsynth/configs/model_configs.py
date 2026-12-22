"""Minimized DiffSynth-Studio model registry trimmed to FLUX.2-klein-4B (PRISM)."""

flux2_series = [
    {
        # black-forest-labs/FLUX.2-klein-base-4B & FLUX.2-klein-4B transformer
        "model_hash": "3bde7b817fec8143028b6825a63180df",
        "model_name": "flux2_dit",
        "model_class": "diffsynth.models.flux2_dit.Flux2DiT",
        "extra_kwargs": {
            "guidance_embeds": False,
            "joint_attention_dim": 7680,
            "num_attention_heads": 24,
            "num_layers": 5,
            "num_single_layers": 20,
        },
    },
    {
        # black-forest-labs/FLUX.2-klein-base-4B Qwen3-4B text encoder
        "model_hash": "0f050f62a88876fea6eae0a18dac5a2e",
        "model_name": "z_image_text_encoder",
        "model_class": "diffsynth.models.z_image_text_encoder.ZImageTextEncoder",
    },
    {
        # black-forest-labs/FLUX.2-klein-base-4B 32-ch VAE
        "model_hash": "c54288e3ee12ca215898840682337b95",
        "model_name": "flux2_vae",
        "model_class": "diffsynth.models.flux2_vae.Flux2VAE",
    },
]

MODEL_CONFIGS = flux2_series
