# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Muse-Glimmer (model_type muse_glimmer, Meta, Aug 2026): code path 'glimmer', the plain decoder path (DecoderArch)
with the three things its TextModel / ForConditionalGeneration forward does beyond a Llama-style decoder
(transformers 5.22.2, models/muse_glimmer/modeling_muse_glimmer.py):
  - the token embedding is followed by a weightless RMS norm (MuseGlimmerTextNormedEmbedding, eps = rms_norm_eps);
  - layers with layer_rope_theta[l] == 0 (the full-attention layers) get position_embeddings=None (no positions);
  - the logits are T * tanh(head(h) * output_multiplier / T), T = final_logit_softcapping.
Everything else (sliding-window / full masks, sandwich norms, the gated attention: sigmoid(self_attn.gate_proj(x))
times the attention output before o_proj) is inside the decoder layer, called as MuseGlimmerTextModel.forward calls
it; the names are in fitq/format/models/muse_glimmer.json."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from fitq.convert.families import DecoderArch, register_family


@register_family("glimmer")
class MuseGlimmerArch(DecoderArch):
    CODE_PATH = "glimmer"

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):
        super().__init__(path, device, dtype, settings)
        self.embed_norm = self.M.MuseGlimmerRMSNorm(eps=self.tc.rms_norm_eps, with_scale=False)
        self.nope = [not th for th in self.tc.layer_rope_theta]
        self.mult = float(self.tc.output_multiplier)
        self.cap = float(self.tc.final_logit_softcapping)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(F.embedding(ids.to(self.dev), self.embed_w))

    def layer_kwargs_for(self, l: int, B: int, S: int) -> dict:
        kw = self.layer_kwargs(B, S)[self.layer_types[l]]
        return dict(kw, position_embeddings=None) if self.nope[l] else kw

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        z = F.linear(h, W) * self.mult
        return torch.tanh(z / self.cap) * self.cap
