# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""GLM-5.3 Flash (transformers 5.22 `glm5_next`, text model `glm5_next_text` under text_config), one decoder layer at
a time (fitq.convert.arch contract; code path 'glm5n').

Source: transformers 5.22.2 models/glm5_next/modeling_glm5_next.py (Glm5NextTextModel.forward,
Glm5NextTextDecoderLayer, Glm5NextPreTrainedModel). The decoder layers are transformers' own, called exactly as
Glm5NextTextModel.forward calls them; tests/test_glm_arch.py proves the layer-by-layer outputs equal its forward.

What differs from the decoder code path (fitq.convert.arch.DecoderArch, whose read_layer this keeps: the checkpoint renames,
the q/k/v_conv1d concatenation and the per-expert stacking, all named by the settings):
- the hidden state between layers is the 4 hyper-connection streams [B, S, hc_mult, D], carried as [B, S, W] with
  W = hc_mult x D (`embed` repeats the token embedding into the streams; `final` = the final norm of the streams'
  mean, norm(hc_head(h)));
- NoPE: no rotary embedding, every layer gets position_embeddings None; the mask of both layer types is
  create_recurrent_attention_mask's (None on an unpadded batch), replaced by an all-True [B, S] bool as the model's
  forward does (the sparse layers' indexer needs it);
- a layer takes prev_topk_indices and returns (hidden, topk_indices): the top-k is handed on only to a following
  'shared' indexer layer (indexer_types). The converter runs one layer at a time on many batches, so a config with a
  'shared' indexer is refused, prev_topk_indices is None and a returned top-k is an error;
- the parameters transformers keeps in fp32 in a 16-bit model (Glm5NextPreTrainedModel._keep_in_fp32_modules_strict:
  conv1d, dt_bias, A_log, e_score_correction_bias) are filled in fp32 (the other code paths cast every parameter to the
  model dtype);
- routed experts (the 'sparse' entries of mlp_layer_types; the dense layers have none): fitq.convert.arch's grouped forward
  with the class's own _apply_gate (clamped SwiGLU), the router pinned to 'sigmoid_bias_group_topk_scaled';
- the drafting layer (checkpoint layer num_hidden_layers = 45; transformers drops it on load: no reference forward in
  transformers). Its tensors are those of a sparse-attention MoE layer WITHOUT hyper-connections plus eh_proj, enorm,
  hnorm and shared_head.norm (DraftLayer; module names = checkpoint names under the layer prefix, so its records keep
  them, layer field 45). Its forward, the DeepSeek-V3 multi-token-prediction rule as the serving code runs GLM-5.3
  Flash (read: vLLM vllm/models/glm5next/common/mtp.py Glm5NextMultiTokenPredictorLayer.forward;
  exllamav3 1.5.4 exllamav3/architecture/glm5_next_mtp.py + modules/arch_specific/qwen3_5_mtp.py, the Lab's
  exllamav3-upstream-1006 checkout, sha256 ad8080ba... / 9e425fd1...):
      h_t = the trunk's head input norm(mean of the last layer's streams)        (= mtp_input: final())
      x   = eh_proj(cat(enorm(embed(token t+1)), hnorm(h_t)))                    (embedding first)
      y   = x + self_attn(input_layernorm(x))          (its own full indexer, all-True mask, NoPE)
      z   = y + mlp(post_attention_layernorm(y))       (router + routed experts + shared expert)
      out = shared_head.norm(z)  -> the model's lm_head (predicts token t+2)
  at positions 0..S-2; row 0 is not masked (SGLang's rule; vLLM zeroes the embedding at position 0).
"""
from __future__ import annotations

import copy
import hashlib
import json
import importlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.arch import DecoderArch, grouped_experts_forward, pin_router, refuse_empty_buffers, register_family
from fitq.convert.ckpt import Checkpoint
from fitq.convert.settings import for_model


class DraftLayer(nn.Module):
    """The drafting layer as stored: eh_proj, enorm, hnorm, shared_head.norm and one sparse-attention decoder layer
    without hyper-connections (input_layernorm, self_attn, post_attention_layernorm, mlp), transformers' own modules.
    Module names = the checkpoint names under its layer prefix."""

    def __init__(self, M, tc, l: int, moe: bool):
        super().__init__()
        D, eps = tc.hidden_size, tc.rms_norm_eps
        self.eh_proj = nn.Linear(2 * D, D, bias=False)
        self.enorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.hnorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.shared_head = nn.Module()
        self.shared_head.norm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.input_layernorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.post_attention_layernorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.self_attn = M.Glm5NextTextAttention(tc, l)
        self.mlp = M.Glm5NextTextMoE(tc) if moe else M.Glm5NextTextMLP(tc)

    def forward(self, emb: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """emb = the next tokens' embeddings, h = the trunk's head input at the same rows, mask = all-True [B, S]"""
        x = self.eh_proj(torch.cat([self.enorm(emb), self.hnorm(h)], dim=-1))
        a, _, top = self.self_attn(hidden_states=self.input_layernorm(x), attention_mask=mask, past_key_values=None,
                                   prev_topk_indices=None)
        if top is not None:
            raise RuntimeError("drafting layer: its attention handed on a top-k (a 'shared' indexer after it)")
        y = x + a
        z = y + self.mlp(self.post_attention_layernorm(y))
        return self.shared_head.norm(z)


@register_family("glm5n")
class Glm5NextArch(DecoderArch):
    """GLM-5.3 Flash text model (+ drafting layer), one decoder layer at a time (module docstring)."""
    CODE_PATH = "glm5n"

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):   # noqa: D401 (own config)
        from transformers import AutoConfig
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        cfg = AutoConfig.from_pretrained(path)
        self.model_type = cfg.model_type
        if self.model_type not in st.model_types or st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(f"{path}: model_type {self.model_type!r} with settings {st.name} (code path "
                             f"{st.arch['code_path']}) is not a {type(self).__name__} model")
        self.M = M = importlib.import_module(st.arch["transformers_module"])
        c = st.arch["classes"]
        self.Layer, self.Norm, self.Rot = getattr(M, c["layer"]), getattr(M, c["norm"]), None
        self.tc = getattr(cfg, st.arch["text_config"]) if st.arch["text_config"] else cfg
        self.tc._attn_implementation = "sdpa"
        self.tc.use_cache = False
        self.check_layer_types()
        shared = [i for i, t in enumerate(self.tc.indexer_types) if t != "full"]
        if shared:
            raise ValueError(f"{path}: indexer_types not 'full' at layers {shared}: a shared top-k is carried from "
                             f"layer to layer, which a layer-at-a-time conversion does not do")
        self.mtp_at = self.tc.num_hidden_layers   # the drafting layer's checkpoint layer (= the config's layer count)
        self.trim = self._trim()
        self.n_layers = self.trim["layers"] if self.trim else self.mtp_at
        self.D = self.tc.hidden_size
        self.hc = self.tc.hc_mult
        self.W = self.hc * self.D     # width of the hidden states passed from layer to layer: the 4 streams
        self.moe = st.moe
        self.tied = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(self.tc, "tie_word_embeddings", False))
        if self.tied or not self.ck.has(st.head_name):
            raise ValueError(f"glm5_next: the converter expects an untied {st.head_name}")
        self.head_name = st.head_name
        # transformers keeps these in fp32 in a 16-bit model (substring of the parameter name, as its dtype plan)
        self.keep_fp32 = tuple(M.Glm5NextPreTrainedModel._keep_in_fp32_modules_strict or ())
        self.embed_w = self.ck.get(st.embedding_name).to(device, dtype)
        with torch.device("meta"):
            norm = self.Norm(self.D, eps=self.tc.rms_norm_eps)
        self.norm = self._fill(norm, {"weight": self.ck.get(st.final_norm_name)}, "final norm")
        self.rotary = None
        self._kw: dict = {}

    def _trim(self) -> dict | None:
        """A cut checkpoint (TRIM.json beside config.json, engine/glm/lab/trim-glm.py: layers 0..N-1, the drafting layer
        and the ends of the original; config.json unchanged). The trunk is then layers 0..N-1 and the ends (drafting
        layer, head, output statistics) are calibrated on layer N-1's output, as the engine runs the cut
        (TF_GLM_LAYERS=N): an engine-check file, NOT the model (meta.trim; in the signature through identity()).
        None without TRIM.json."""
        p = self.path / "TRIM.json"
        if not p.exists():
            return None
        raw = p.read_bytes()
        t = json.loads(raw)
        n, of = t.get("layers"), self.mtp_at
        if not isinstance(n, int) or not 1 <= n < of:
            raise ValueError(f"{p}: layers {n!r} must be an int in 1..{of - 1} (config num_hidden_layers {of})")
        if t.get("mtp") and t.get("mtp_layer") != of:
            raise ValueError(f"{p}: mtp_layer {t.get('mtp_layer')!r} != config num_hidden_layers {of}")
        have = [l for l in range(of + 1) if self.ck.names(self.layer_prefix(l))]
        want = list(range(n)) + ([of] if t.get("mtp") else [])
        if have != want:
            raise ValueError(f"{p}: the checkpoint's layers {have} are not the cut's {want} (layers 0..{n - 1}"
                             f"{' + drafting layer ' + str(of) if t.get('mtp') else ''})")
        return dict(layers=n, of=of, mtp=bool(t.get("mtp")), what="engine-check cut: NOT the model",
                    trim_sha256=hashlib.sha256(raw).hexdigest())

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W)
        if self.trim:   # absent on a whole model: its identity (and signature) unchanged
            d["trim"] = self.trim
        return d

    # -- layers ---------------------------------------------------------------------------------------------------------
    def _fill(self, mod: nn.Module, raw: dict, where: str) -> nn.Module:
        """mod (on the meta device) filled from raw (name -> checkpoint tensor, every parameter and buffer exactly once)
        in the model dtype, the fp32-kept ones in fp32; routed experts and router patched."""
        from fitq.convert.arch import set_module_tensor
        offload_names, chunk_size = self._plan_layer_offload(raw, where)
        params = dict(mod.named_parameters()) | dict(mod.named_buffers())
        low = self.dtype in (torch.float16, torch.bfloat16)
        filled = set()
        for name, t in raw.items():
            if name not in params:
                raise KeyError(f"{where}: checkpoint tensor {name} is not a parameter of {type(mod).__name__}")
            p = params[name]
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"{where}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
            want = ((torch.float32 if low and any(k in name for k in self.keep_fp32) else self.dtype)
                    if p.is_floating_point() else p.dtype)
            target_dev = torch.device("cpu") if name in offload_names else self.dev
            set_module_tensor(mod, name, t.to(target_dev, want))
            filled.add(name)
        missing = [n for n in params if n not in filled]
        if missing:
            raise KeyError(f"{where}: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(mod, where, filled)
        mod.eval().requires_grad_(False)
        ex = self.experts(mod)
        if ex is not None:
            ex.forward = grouped_experts_forward.__get__(ex)
            if offload_names:
                self._mark_offloaded_experts(ex, chunk_size)
            pin_router(self.router(mod), self.st.arch["routers"])
        return mod

    def build_layer(self, l: int, raw: dict | None = None) -> nn.Module:
        raw = self.read_layer(l, self.read_pool) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        return self._fill(layer, raw, f"layer {l}")

    def layer_kwargs(self, B: int, S: int) -> dict:
        """The kwargs Glm5NextTextModel.forward passes to a decoder layer of each type (unpadded batch, no cache)."""
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            kw = {}
            for t, fn in self.st.arch["layer_types"].items():
                m = getattr(self.M, fn)(config=self.tc, inputs_embeds=x, attention_mask=None, past_key_values=None)
                m = (torch.ones(B, S, dtype=torch.bool, device=self.dev) if m is None else m).bool()
                kw[t] = dict(attention_mask=m, position_ids=pos, position_embeddings=None, past_key_values=None,
                             prev_topk_indices=None)
            self._kw = {key: kw}
        return self._kw[key]

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Decoder layer l on the streams x [B, S, W] (unpadded, positions 0..S-1); ids unused."""
        B, S, _ = x.shape
        y, top = layer(x.view(B, S, self.hc, self.D), **self.layer_kwargs_for(l, B, S))
        if top is not None:
            raise RuntimeError(f"layer {l} handed on a top-k (a 'shared' indexer layer follows): not supported")
        return y.reshape(B, S, self.W)

    # -- ends -------------------------------------------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w).repeat(1, 1, self.hc)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        """The head's input: the final norm of the mean of the last layer's streams ([B, S, W] -> D)."""
        x = x.to(self.dev)
        return self.norm(x.view(*x.shape[:-1], self.hc, self.D).mean(dim=-2))

    # -- drafting layer (module docstring); mtp_input = final (Qwen35Arch's): the trunk's head input
    def mtp_layer(self, m) -> nn.Module:
        return m

    @property
    def mtp_records(self) -> tuple:
        """records of the drafting layer: names under the layer prefix (its own), layer field num_hidden_layers"""
        return self.mtp_at, ""

    def build_mtp(self) -> nn.Module:
        pre = self.check_mtp()
        L = self.mtp_at
        if pre != self.layer_prefix(L):
            raise ValueError(f"drafting prefix {pre!r}: GLM-5.3 Flash keeps it at layer num_hidden_layers "
                             f"({self.layer_prefix(L)!r})")
        raw = self.read_layer(L, self.read_pool)
        tc_m = copy.deepcopy(self.tc)
        tc_m.num_hidden_layers = L + 1
        tc_m.layer_types = list(self.tc.layer_types) + ["indexed_attention"]
        tc_m.mlp_layer_types = list(self.tc.mlp_layer_types) + ["sparse"]
        tc_m.indexer_types = list(self.tc.indexer_types) + ["full"]
        moe = any(k.startswith(self.st.experts_module + ".") for k in raw)
        with torch.device("meta"):
            m = DraftLayer(self.M, tc_m, L, moe)
        return self._fill(m, raw, "drafting layer")

    def run_mtp(self, m, h_final: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The drafting layer's output (shared_head.norm, the head's input) at positions 0..S-2: predicts token t+2
        from the trunk's head input h_final [B, S, D] at t and token t+1."""
        emb = F.embedding(ids[:, 1:].to(self.dev), self.embed_w)
        h = h_final[:, :-1].to(self.dev)
        mask = torch.ones(h.shape[0], h.shape[1], dtype=torch.bool, device=self.dev)
        return m(emb, h, mask)
