"""Sidecar PRISM multi-modal wrapper for unmodified Flux2DiT (FLUX.2-klein-base-4B).

Key design invariants (preserving exact step-0 pre-trained weights):
  1. Wraps unmodified `Flux2DiT` (`self.dit`) so base checkpoints load bit-for-bit identically.
  2. Adds zero-initialized `modality_embed(7, D)` and `cond_state_embed(2, D)` so step-0
     single-modality (`rgb`, `t=0`, `is_cond=False`) forward pass is bit-identical to `Flux2DiT`.
  3. Per-token AdaLN modulation: clean conditioning tokens (`token_is_cond=True`) receive exact
     sigma=0 modulation while noisy target tokens (`token_is_cond=False`) receive sigma modulation,
     enabling arbitrary per-modality and per-patch spatial inpainting with zero changes to
     `Flux2TransformerBlock` / `Flux2SingleTransformerBlock`.
  4. Variable active modality sets: unavailable modalities are omitted from the token sequence
     (never zero-padded), keeping FlashAttention/SDPA dense and making Real-RGB anchor steps
     native 1x FLUX.2 T2I.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..core.gradient import gradient_checkpoint_forward
from .flux2_dit import Flux2DiT


class Flux2PRISMDiT(nn.Module):
    """Unified multi-modal PRISM transformer wrapping pre-trained `Flux2DiT`."""

    _repeated_blocks = ["Flux2TransformerBlock", "Flux2SingleTransformerBlock"]

    def __init__(self, dit: Flux2DiT, num_modalities: int = 7):
        super().__init__()
        self.dit = dit
        self.num_modalities = num_modalities
        self.inner_dim = dit.inner_dim
        self.out_channels = dit.out_channels

        # Zero-initialized lightweight embeddings -> exact pre-trained Flux2DiT behavior at step 0
        self.modality_embed = nn.Embedding(num_modalities, self.inner_dim)
        self.cond_state_embed = nn.Embedding(2, self.inner_dim)  # 0 = noisy target, 1 = clean condition
        nn.init.zeros_(self.modality_embed.weight)
        nn.init.zeros_(self.cond_state_embed.weight)

    def _select_mod_tuple(
        self,
        mod_noisy: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mod_clean: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cond_mask_3d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(torch.where(cond_mask_3d, c, n) for n, c in zip(mod_noisy, mod_clean))  # type: ignore[return-value]

    def _apply_norm_out_per_token(
        self,
        hidden_states: torch.Tensor,
        temb_noisy: torch.Tensor,
        temb_clean: torch.Tensor,
        cond_mask_3d: torch.Tensor,
    ) -> torch.Tensor:
        norm_out = self.dit.norm_out
        emb_n = norm_out.linear(norm_out.silu(temb_noisy).to(hidden_states.dtype))
        scale_n, shift_n = torch.chunk(emb_n, 2, dim=1)
        emb_c = norm_out.linear(norm_out.silu(temb_clean).to(hidden_states.dtype))
        scale_c, shift_c = torch.chunk(emb_c, 2, dim=1)
        scale = torch.where(cond_mask_3d, scale_c[:, None, :], scale_n[:, None, :])
        shift = torch.where(cond_mask_3d, shift_c[:, None, :], shift_n[:, None, :])
        return norm_out.norm(hidden_states) * (1.0 + scale) + shift

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        modality_ids: Optional[torch.Tensor] = None,
        token_is_cond: Optional[torch.Tensor] = None,
        guidance: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, N_vis, C=128) concatenated patchified modality tokens.
            encoder_hidden_states: (B, L_txt, D_txt) text encoder embeddings.
            timestep: (B,) in [0, 1] (scaled x1000 inside, matching Flux2DiT).
            img_ids: (N_vis, 4) or (B, N_vis, 4) 4D RoPE IDs (t=10*m, h, w, 0).
            txt_ids: (L_txt, 4) or (B, L_txt, 4) 4D RoPE IDs (0, 0, 0, 0..L_txt-1).
            modality_ids: (B, N_vis) or (N_vis,) int64 modality indices in [0, M-1].
            token_is_cond: (B, N_vis) bool mask (True = clean condition -> sigma=0 AdaLN).
            guidance: optional (B,) guidance tensor (None for FLUX.2-klein).
        """
        bsz, n_vis, _ = hidden_states.shape
        num_txt_tokens = encoder_hidden_states.shape[1]

        # 1. Timestep embeddings (noisy sigma vs clean 0)
        timestep_scaled = timestep.to(hidden_states.dtype) * 1000.0
        if timestep_scaled.ndim == 0:
            timestep_scaled = timestep_scaled.expand(bsz)
        guidance_scaled = guidance.to(hidden_states.dtype) * 1000.0 if guidance is not None else None

        temb_noisy = self.dit.time_guidance_embed(timestep_scaled, guidance_scaled)
        double_mod_img_noisy = self.dit.double_stream_modulation_img(temb_noisy)
        double_mod_txt = self.dit.double_stream_modulation_txt(temb_noisy)
        single_mod_noisy = self.dit.single_stream_modulation(temb_noisy)[0]

        has_cond = token_is_cond is not None and bool(token_is_cond.any().item())
        if has_cond:
            assert token_is_cond is not None
            t_zero = torch.zeros_like(timestep_scaled)
            temb_clean = self.dit.time_guidance_embed(t_zero, guidance_scaled)
            double_mod_img_clean = self.dit.double_stream_modulation_img(temb_clean)
            single_mod_clean = self.dit.single_stream_modulation(temb_clean)[0]

            cond_mask_3d = token_is_cond.unsqueeze(-1)  # (B, N_vis, 1)
            double_stream_mod_img = tuple(
                self._select_mod_tuple(mn, mc, cond_mask_3d)
                for mn, mc in zip(double_mod_img_noisy, double_mod_img_clean)
            )
            # Single stream operates on [txt, vis]: txt uses noisy temb, vis uses per-token noisy/clean
            full_cond_mask = torch.cat(
                [
                    torch.zeros((bsz, num_txt_tokens, 1), dtype=torch.bool, device=hidden_states.device),
                    cond_mask_3d,
                ],
                dim=1,
            )
            single_stream_mod = self._select_mod_tuple(single_mod_noisy, single_mod_clean, full_cond_mask)
        else:
            temb_clean = None
            cond_mask_3d = None
            double_stream_mod_img = double_mod_img_noisy
            single_stream_mod = single_mod_noisy

        # 2. Input projections + zero-init modality & condition-state embeddings
        hidden_states = self.dit.x_embedder(hidden_states)
        if modality_ids is not None:
            if modality_ids.ndim == 1:
                mod_emb = self.modality_embed(modality_ids).unsqueeze(0)
            else:
                mod_emb = self.modality_embed(modality_ids)
            hidden_states = hidden_states + mod_emb.to(hidden_states.dtype)
        if token_is_cond is not None:
            state_emb = self.cond_state_embed(token_is_cond.long())
            hidden_states = hidden_states + state_emb.to(hidden_states.dtype)

        encoder_hidden_states = self.dit.context_embedder(encoder_hidden_states)

        # 3. 4D RoPE embeddings (shared across batch; img_ids/txt_ids matched per bucket/step)
        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]

        image_rotary_emb = self.dit.pos_embed(img_ids)
        text_rotary_emb = self.dit.pos_embed(txt_ids)
        concat_rotary_emb = (
            torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
            torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
        )

        # 4. Double-stream transformer blocks (unmodified Flux2TransformerBlock)
        for block in self.dit.transformer_blocks:
            encoder_hidden_states, hidden_states = gradient_checkpoint_forward(
                block,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb_mod_params_img=double_stream_mod_img,
                temb_mod_params_txt=double_mod_txt,
                image_rotary_emb=image_rotary_emb,
                text_rotary_emb=text_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        # 5. Single-stream transformer blocks (unmodified Flux2SingleTransformerBlock)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        for block in self.dit.single_transformer_blocks:
            hidden_states = gradient_checkpoint_forward(
                block,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                hidden_states=hidden_states,
                encoder_hidden_states=None,
                temb_mod_params=single_stream_mod,
                image_rotary_emb=concat_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        hidden_states = hidden_states[:, num_txt_tokens:, ...]

        # 6. Output layer
        if has_cond and temb_clean is not None and cond_mask_3d is not None:
            hidden_states = self._apply_norm_out_per_token(hidden_states, temb_noisy, temb_clean, cond_mask_3d)
        else:
            hidden_states = self.dit.norm_out(hidden_states, temb_noisy)
        output = self.dit.proj_out(hidden_states)
        return output
