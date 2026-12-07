# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Targeted unit tests + planted-fault RED controls for routed output-perturbation energy and per-expert automap."""
from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import auto_sensitivity, automap
from fitq.budget.rules import WIDTH_BITS, WIDTH_MSE


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_moe_headers(
    model_dir: Path,
    *,
    n_layers: int = 4,
    D: int = 64,
    I: int = 64,
    V: int = 256,
    n_experts: int = 16,
    top_k: int = 2,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "moe_intermediate_size": I,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": V,
        "tie_word_embeddings": False,
    }))
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate.weight"] = ([n_experts, D], "BF16")
        tensors[p + "mlp.experts.gate_up_proj"] = ([n_experts, 2 * I, D], "BF16")
        tensors[p + "mlp.experts.down_proj"] = ([n_experts, D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    _write_st_header(model_dir / "model.safetensors", tensors)


class _ImpactSkewMoEExperts(nn.Module):
    """MoE experts where all experts have IDENTICAL weight Frobenius norms (flat ||Q-W||/||W||),
    yet experts 0..1 have ~100x larger residual-stream impact than experts 2..3 via routing weights
    and down-projection / activation alignment."""

    def __init__(self, E: int, D: int, I: int, *, use_post_norm: bool = False):
        super().__init__()
        self.num_experts = E
        g = torch.Generator().manual_seed(1234)
        gu = torch.randn(E, 2 * I, D, generator=g) * 0.2
        dn = torch.randn(E, D, I, generator=g) * 0.2
        # Normalize every expert to IDENTICAL Frobenius norm so ||Q-W||/||W|| is flat across experts!
        for e in range(E):
            gu[e] = gu[e] / gu[e].norm().clamp_min(1e-6) * 2.0
            dn[e] = dn[e] / dn[e].norm().clamp_min(1e-6) * 2.0
        # Amplify experts 0..1 by 10x in weight scale (which leaves RELATIVE ||Q-W||/||W|| invariant!)
        # so residual-stream perturbation ||g_e (y_{q,e} - y_{0,e})||^2 is ~100x-10000x larger on experts 0..1!
        gu[0] *= 6.0
        gu[1] *= 6.0
        dn[0] *= 6.0
        dn[1] *= 6.0
        self.gate_up_proj = nn.Parameter(gu)
        self.down_proj = nn.Parameter(dn)
        self.act_fn = F.silu
        if use_post_norm:
            self.post_expert_norm = self._PerExpertNorm(E, D)

    class _PerExpertNorm(nn.Module):
        def __init__(self, E: int, D: int):
            super().__init__()
            w = torch.ones(E, D)
            w[0] *= 5.0
            w[1] *= 5.0
            self.weight = nn.Parameter(w)

        def forward(self, y: torch.Tensor, e: int) -> torch.Tensor:
            rms = y.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            return (y.float() * rms).to(y.dtype) * self.weight[e]

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)
        inter = self.down_proj.shape[-1]
        for e in range(self.num_experts):
            mask = idx_flat == e
            if not bool(mask.any()):
                continue
            tp, kp = torch.where(mask)
            gu = F.linear(x_flat[tp], self.gate_up_proj[e])
            g, u = gu[:, :inter], gu[:, inter:]
            h = self.act_fn(g) * u
            ye = F.linear(h, self.down_proj[e])
            if hasattr(self, "post_expert_norm"):
                ye = self.post_expert_norm(ye, e)
            out.index_add_(0, tp, ye * w_flat[tp, kp].unsqueeze(-1))
        return out.reshape(orig_shape)


class _BalancedRouterMoEMlp(nn.Module):
    """Routes EVERY token uniformly to all 4 experts (identical hit counts!), isolating pure output impact."""

    def __init__(self, E: int, D: int, I: int, *, use_post_norm: bool = False):
        super().__init__()
        self.E = E
        self.gate = nn.Linear(D, E, bias=False)
        self.experts = _ImpactSkewMoEExperts(E, D, I, use_post_norm=use_post_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        # Balanced deterministic routing: every expert gets exact same hit count & equal g_e = 0.5!
        T = B * S
        idx = torch.tensor([[0, 1] if (t % 2 == 0) else [2, 3] for t in range(T)], device=x.device, dtype=torch.long)
        wts = torch.full((T, 2), 0.5, device=x.device, dtype=x.dtype)
        return self.experts(x.reshape(T, -1), idx, wts).reshape(B, S, -1)


class _TinyImpactLayer(nn.Module):
    def __init__(self, E: int, D: int, I: int, *, use_post_norm: bool = False):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(D, D, bias=False)
        self.self_attn.k_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.v_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.o_proj = nn.Linear(D, D, bias=False)
        self.mlp = _BalancedRouterMoEMlp(E, D, I, use_post_norm=use_post_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.self_attn.o_proj(self.self_attn.q_proj(x) * 0.05)
        h = x + a
        return h + self.mlp(h)


def _make_impact_arch(n_layers: int = 2, E: int = 4, D: int = 32, I: int = 32, V: int = 64, *, use_post_norm: bool = False):
    class _Arch:
        def __init__(self):
            torch.manual_seed(99)
            self._emb = nn.Embedding(V, D)
            self._head = torch.randn(V, D) * 0.1
            self._layers = [_TinyImpactLayer(E, D, I, use_post_norm=use_post_norm) for _ in range(n_layers)]
            self.schedule = [(l, 0) for l in range(n_layers)]
            self.layer_types = ["full_attention"] * n_layers
            self.read_pool = None

        def embed(self, ids):
            return self._emb(ids)

        def read_layer(self, l: int, pool=None):
            return {k: v.detach().clone() for k, v in self._layers[l].state_dict().items()}

        def build_layer(self, l: int, raw: dict | None = None):
            m = _TinyImpactLayer(E, D, I, use_post_norm=use_post_norm)
            m.load_state_dict(raw if raw is not None else self._layers[l].state_dict())
            return m

        def layer_prefix(self, l: int):
            return f"model.layers.{l}."

        def experts(self, mod):
            return mod.mlp.experts

        def router(self, mod):
            return mod.mlp.gate

        def run_layer(self, mod, l, x, ids, app: int | None = None):
            return mod(x)

        def final(self, x):
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def head_weight(self):
            return self._head

        def logits(self, h, W):
            return h @ W.T

    return _Arch


def test_routed_energy_separates_high_vs_low_impact_experts_where_rel_err_is_flat(tmp_path: Path, monkeypatch):
    """auto_sensitivity records per-expert routed output-perturbation energy separately for gate_up & down,
    clearly separating high-impact experts (0,1) from low-impact experts (2,3) even when BOTH route counts
    AND relative weight error ||Q-W||/||W|| are completely flat! Also verifies sharded merge bit-exactness
    and post_expert_norm (Ergo-like) support."""
    import fitq.convert.arch as conv_arch

    mdir = tmp_path / "m_impact"
    _make_moe_headers(mdir, n_layers=2, D=32, I=32, V=64, n_experts=4, top_k=2)
    tdir = tmp_path / "t_impact"
    tdir.mkdir()
    g = torch.Generator().manual_seed(55)
    # 8 rows x 32 tokens (4 code + 4 tools -> 64 hits/expert/domain, above the 16-hit empirical-Bayes prior)
    torch.save(torch.randint(0, 64, (8, 32), generator=g, dtype=torch.long), tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(json.dumps({
        "rows": 8, "seq_len": 32,
        "row_categories": ["code", "code", "code", "code", "tools", "tools", "tools", "tools"],
    }))

    ArchCls = _make_impact_arch(n_layers=2, E=4, D=32, I=32, V=64, use_post_norm=False)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls())

    res = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sens_1s", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
    )
    doc = res["document"]
    assert "routed_energy" in doc
    re_doc = doc["routed_energy"]
    assert set(re_doc.keys()) == {"gate_up", "down", "counts"}

    # Exact hit-count parity with route_counts when route_rows == max_rows
    assert re_doc["counts"] == doc["route_counts"]

    for l_str in ("0", "1"):
        # Confirm planted setup: BOTH route counts AND expert_errors (||Q-W||/||W||) are flat!
        rc_code = doc["route_counts"]["code"][l_str]
        assert rc_code == [64, 64, 64, 64], rc_code
        ee_gu = doc["expert_errors"][f"L{l_str}.experts.gate_up"]
        ee_dn = doc["expert_errors"][f"L{l_str}.experts.down"]
        # Relative weight error max/min is near 1.0 (completely flat!)
        assert max(ee_gu) / min(ee_gu) < 1.35, ee_gu
        assert max(ee_dn) / min(ee_dn) < 1.35, ee_dn

        # Routed output-perturbation energy MUST strongly separate high-impact (0,1) vs low-impact (2,3)!
        for kind in ("gate_up", "down"):
            e_vec = [re_doc[kind]["code"][l_str][i] + re_doc[kind]["tools"][l_str][i] for i in range(4)]
            hot_min = min(e_vec[0], e_vec[1])
            cold_max = max(e_vec[2], e_vec[3])
            assert hot_min > 50.0 * cold_max, f"L{l_str}.{kind}: routed energy failed to separate hot vs cold: {e_vec}"

    # Multi-shard (0/2 + 1/2) merge MUST match 1-shard routed_energy bit-exactly!
    cc_dir = tmp_path / "cc_re"
    auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sh0", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
        shard="0/2", clean_cache_dir=cc_dir,
    )
    auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sh1", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
        shard="1/2", clean_cache_dir=cc_dir,
    )
    merged = auto_sensitivity.merge_shards([tmp_path / "sh0", tmp_path / "sh1"], tmp_path / "merged")["document"]
    assert merged["routed_energy"] == doc["routed_energy"]

    # Post-expert-norm (Ergo-like) MoE family also separates high-impact experts cleanly!
    ArchPN = _make_impact_arch(n_layers=2, E=4, D=32, I=32, V=64, use_post_norm=True)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchPN())
    doc_pn = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sens_pn", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
    )["document"]
    for kind in ("gate_up", "down"):
        ev_pn = [doc_pn["routed_energy"][kind]["code"]["0"][i] for i in range(4)]
        assert min(ev_pn[0], ev_pn[1]) > 10.0 * max(ev_pn[2], ev_pn[3]), (kind, ev_pn)

    # Downstream automap consumes routed_energy and assigns strictly wider codes to experts 0,1 than 2,3!
    # Planted-fault RED control: stripping routed_energy (leaving flat route_counts + flat expert_errors)
    # loses the high-impact expert preference!
    gen_re = automap.generate(
        mdir, bpw=3.0, alloc="sensitivity", sensitivity_dir=tmp_path / "sens_1s", per_expert=True, allow_lowbit=True,
    )
    wm_re = gen_re["width_map"]["groups"]
    for kind in ("gate_up", "down"):
        w_hot = [WIDTH_BITS[wm_re[f"model.layers.0.mlp.experts.{e}.{kind}"]] for e in (0, 1)]
        w_cold = [WIDTH_BITS[wm_re[f"model.layers.0.mlp.experts.{e}.{kind}"]] for e in (2, 3)]
        assert min(w_hot) > max(w_cold), f"L0.{kind} with routed_energy failed to protect hot experts: hot={w_hot}, cold={w_cold}"

    sens_stripped = tmp_path / "sens_no_re"
    sens_stripped.mkdir()
    doc_no_re = dict(doc)
    doc_no_re.pop("routed_energy")
    (sens_stripped / "sensitivity.json").write_text(json.dumps(doc_no_re))
    gen_flat = automap.generate(
        mdir, bpw=3.0, alloc="sensitivity", sensitivity_dir=sens_stripped, per_expert=True, allow_lowbit=True,
    )
    wm_flat = gen_flat["width_map"]["groups"]
    # Without routed_energy (flat route_counts + flat expert_errors), experts cannot achieve the same clean hot > cold split!
    hot_beat_all = True
    for kind in ("gate_up", "down"):
        if f"model.layers.0.mlp.experts.{kind}" in wm_flat:
            hot_beat_all = False
        else:
            wh = [WIDTH_BITS[wm_flat[f"model.layers.0.mlp.experts.{e}.{kind}"]] for e in (0, 1)]
            wc = [WIDTH_BITS[wm_flat[f"model.layers.0.mlp.experts.{e}.{kind}"]] for e in (2, 3)]
            if not (min(wh) > max(wc)):
                hot_beat_all = False
    assert not hot_beat_all, "planted-fault control FAILED: flat expert_errors unexpectedly separated hot vs cold!"


def test_automap_no_3bit_cliff_exact_budget_role_mses_and_backward_compat(tmp_path: Path):
    """automap splits cleanly at target_mean=3.0 (allow_lowbit=True) and bpw=3.20 (BOTH allow_lowbit=False
    and allow_lowbit=True), uses role-specific codes_fitq10.json MSE curves and beta=1.00, preserves exact
    byte-budget conservation (+0 B), and remains backward-compatible with older sensitivity.json files."""
    mdir = tmp_path / "m_cliff"
    n_layers = 4
    E = 16
    _make_moe_headers(mdir, n_layers=n_layers, D=128, I=128, V=512, n_experts=E, top_k=2)
    info = automap.inspect_model(mdir)

    # Verify role-specific MSE curves loaded from codes_fitq10.json differ cleanly between gate_up and down
    role_mses = automap._load_expert_role_mses()
    assert set(role_mses.keys()) == {"gate_up", "down"}
    assert role_mses["gate_up"]["3"] == pytest.approx(WIDTH_MSE["3"])
    assert role_mses["down"]["3"] == pytest.approx(WIDTH_MSE["3"])
    assert role_mses["down"]["t6"] != role_mses["gate_up"]["t6"]

    # Build skewed sensitivity + route_counts + routed_energy (high spread across experts, realistic multi-domain)
    rng = np.random.default_rng(7)
    units_sens: dict[str, dict[str, float]] = {}
    rc: dict[str, dict[str, list[int]]] = {"code": {}, "tools": {}}
    re_gu: dict[str, dict[str, list[float]]] = {"code": {}, "tools": {}}
    re_dn: dict[str, dict[str, list[float]]] = {"code": {}, "tools": {}}
    for l in range(n_layers):
        l_scale = 1.0 + 0.25 * l
        for grp in ("attn_qkv", "attn_o"):
            units_sens[f"L{l}.{grp}"] = {w: round(0.02 * l_scale * WIDTH_MSE[w] / WIDTH_MSE["4"], 8) for w in automap.WIDTH_ORDER}
        for suf in ("gate_up", "down"):
            units_sens[f"L{l}.experts.{suf}"] = {w: round(0.05 * l_scale * WIDTH_MSE[w] / WIDTH_MSE["3"], 8) for w in automap.WIDTH_ORDER}
        # Strongly skewed counts & per-hit routed energy (first 4 experts hot & high-impact, last 4 cold)
        base_cnt = np.array([400, 320, 260, 200, 140, 110, 90, 80, 60, 50, 45, 40, 30, 25, 20, 15], dtype=int)
        base_ehit = np.array([12.0, 9.0, 7.0, 5.0, 3.0, 2.2, 1.8, 1.4, 1.0, 0.8, 0.6, 0.5, 0.35, 0.25, 0.18, 0.12])
        for dom in ("code", "tools"):
            c_d = np.maximum(1, (base_cnt * rng.uniform(0.85, 1.15, size=E)).astype(int))
            rc[dom][str(l)] = c_d.tolist()
            re_gu[dom][str(l)] = (c_d * base_ehit * rng.uniform(0.9, 1.1, size=E)).tolist()
            re_dn[dom][str(l)] = (c_d * base_ehit * 1.15 * rng.uniform(0.9, 1.1, size=E)).tolist()
    units_sens["head"] = {"t6": 0.0002, "8": 0.0001}

    sdir_v2 = tmp_path / "sens_v2"
    sdir_v2.mkdir()
    (sdir_v2 / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1",
        "units": units_sens,
        "route_counts": rc,
        "routed_energy": {"gate_up": re_gu, "down": re_dn, "counts": rc},
    }))

    # 1. Direct _evaluate_per_expert_option at target_mean=3.0 (allow_lowbit=True) MUST split cleanly with +0 B!
    u_ex = next(u for u in info["units"] if u.is_expert)
    rc_loaded = automap._load_route_counts(sdir_v2)
    re_loaded = automap._load_routed_energy(sdir_v2)
    assert rc_loaded is not None and re_loaded is not None
    opt_3_lb1 = automap._evaluate_per_expert_option(
        u_ex, "3", E, 2, rc_loaded, routed_energy=re_loaded, allow_lowbit=True,
    )
    assert opt_3_lb1 is not None
    ws_3 = opt_3_lb1["widths"]
    assert len(set(ws_3)) >= 2 and len(set(ws_3)) <= 4
    assert sum(WIDTH_BITS[w] for w in ws_3) == pytest.approx(3.0 * E, abs=1e-9)
    assert WIDTH_BITS[ws_3[0]] > WIDTH_BITS[ws_3[-1]]

    # 2. Direct _evaluate_per_expert_option at fractional mean 3.25 with allow_lowbit=False splits with ZERO <3b!
    opt_325_lb0 = automap._evaluate_per_expert_option(
        u_ex, "3.25", E, 2, rc_loaded, routed_energy=re_loaded, allow_lowbit=False,
    )
    assert opt_325_lb0 is not None
    ws_325 = opt_325_lb0["widths"]
    assert len(set(ws_325)) >= 2 and len(set(ws_325)) <= 4
    assert all(WIDTH_BITS[w] >= 3.0 - 1e-9 for w in ws_325)
    assert sum(WIDTH_BITS[w] for w in ws_325) == pytest.approx(3.25 * E, abs=1e-9)

    # 3. End-to-end automap.generate at bpw=3.00 (allow_lowbit=True) AND bpw=3.20 (BOTH allow_lowbit=False & True)
    def _audit_splits(gen_res: dict) -> tuple[int, int, int, list[str]]:
        wm = gen_res["width_map"]["groups"]
        n_split = 0
        n_tot = 0
        uni_widths: list[str] = []
        for u in info["units"]:
            if not u.is_expert:
                continue
            n_tot += 1
            base_k, suf = u.keys[0].rsplit(".", 1)
            if u.keys[0] in wm:
                assert wm[u.keys[0]] in WIDTH_BITS
                uni_widths.append(wm[u.keys[0]])
            else:
                ws = [wm[f"{base_k}.{e}.{suf}"] for e in range(E)]
                assert all(w in WIDTH_BITS for w in ws), f"invalid non-canonical width emitted: {ws}"
                assert len(set(ws)) <= 4
                if len(set(ws)) > 1:
                    n_split += 1
                else:
                    uni_widths.append(ws[0])
        return n_split, n_tot, gen_res["summary"]["lowbit_params"], uni_widths

    g300_lb1 = automap.generate(
        mdir, bpw=3.00, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=True,
    )
    sp300, tot300, _, uni300 = _audit_splits(g300_lb1)
    assert sp300 == tot300, f"expected all {tot300} expert units to split at 3.00 bpw (allow_lowbit=True), got {sp300} (uni={uni300})"

    g320_lb0 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=False,
    )
    sp320_0, tot320_0, lb320_0, uni320_0 = _audit_splits(g320_lb0)
    assert lb320_0 == 0, f"allow_lowbit=False leaked {lb320_0} lowbit params!"
    assert sp320_0 >= tot320_0 // 2, f"3.20 bpw (allow_lowbit=False) collapsed to uniform: {sp320_0}/{tot320_0} split"
    # Every uniform unit under allow_lowbit=False MUST be strictly on the 3.0 floor (zero cliff above 3.0!)
    assert all(w == "3" for w in uni320_0), f"non-floor uniform units at 3.20 bpw (allow_lowbit=False): {uni320_0}"

    g320_lb1 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=True,
    )
    sp320_1, tot320_1, _, uni320_1 = _audit_splits(g320_lb1)
    assert sp320_1 == tot320_1, f"expected all {tot320_1} units to split at 3.20 bpw (allow_lowbit=True), got {sp320_1} (uni={uni320_1})"

    # 4. Strict byte-cap compliance under --target-gb with fractional per-expert splits (+0 B overshoot!)
    cap_gb = g320_lb0["summary"]["predicted_gb"]
    g_cap = automap.generate(
        mdir, target_gb=cap_gb, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=False,
    )
    assert g_cap["summary"]["predicted_gb"] <= cap_gb + 1e-6
    assert g_cap["summary"]["lowbit_params"] == 0
    # Recompute exact payload bytes from emitted groups and assert exact match with predicted_bpw!
    wm_cap = g_cap["width_map"]["groups"]
    recomputed_payload = 0.0
    for u in info["units"]:
        if u.is_expert and u.keys[0] not in wm_cap:
            base_k, suf = u.keys[0].rsplit(".", 1)
            per_e = u.numel // E
            recomputed_payload += sum(per_e * (WIDTH_BITS[wm_cap[f"{base_k}.{e}.{suf}"]] / 8.0) for e in range(E))
        else:
            recomputed_payload += u.payload_bytes(wm_cap[u.keys[0]])
    recomputed_bpw = round((recomputed_payload * 8.0) / float(info["mapped_params"]), 4)
    assert recomputed_bpw == g_cap["summary"]["predicted_bpw"]

    # 5. Backward compatibility with older sensitivity.json lacking routed_energy
    sdir_old = tmp_path / "sens_old"
    sdir_old.mkdir()
    (sdir_old / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1",
        "units": units_sens,
        "route_counts": rc,
    }))
    g_old = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir_old, per_expert=True, allow_lowbit=False,
    )
    sp_old, tot_old, lb_old, uni_old = _audit_splits(g_old)
    assert lb_old == 0 and sp_old >= tot_old // 2 and all(w == "3" for w in uni_old)

    # 6. Planted-fault RED control: explicit allow_lowbit=False at exact 3.0 floor with NO headroom
    #    MUST refuse splitting below 3.0 (never silently emit 2/2.5-bit weights)!
    opt_3_lb0 = automap._evaluate_per_expert_option(
        u_ex, "3", E, 2, rc_loaded, routed_energy=re_loaded, allow_lowbit=False,
    )
    assert opt_3_lb0 is None
