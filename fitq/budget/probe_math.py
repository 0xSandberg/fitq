# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Pure-math stand-in quantization, floor-cancelling 2-point curve fitting, and regime interpolation for auto_sensitivity."""
from __future__ import annotations

import math
from typing import Any

import torch

from fitq.budget.rules import WIDTH_MSE, WIDTH_ORDER

TRUNK_PROBE_BITS = 5
SENSITIVITY_MODES: tuple[str, ...] = ("2pt-fp32", "1pt-legacy")
DEFAULT_SENSITIVITY_MODE = "2pt-fp32"

# Gaussian-sigma clipped rotated stand-in probe specs: name -> (qmax, clip_sigma)
PROBE_SPECS: dict[str, tuple[float, float]] = {
    "t2p5_eq": (4.0, 2.55),   # realized post-RHT rel_mse ~ 0.0355 (matches t2p5 = 0.03520)
    "t3_eq": (6.0, 2.88),     # realized post-RHT rel_mse ~ 0.0198 (matches t3   = 0.01910)
    "t4_eq": (15.0, 3.55),    # realized post-RHT rel_mse ~ 0.0047 (matches t4   = 0.00452)
    "t5_eq": (31.0, 3.85),    # realized post-RHT rel_mse ~ 0.00116 (matches t5  = 0.00115)
}
PROBE_PAIRS: dict[str, dict[str, str]] = {
    "t2p5_t5": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t5_eq"},
    "t3_t5": {"low_mlp": "t3_eq", "low_attn": "t3_eq", "high": "t5_eq"},
    "t2p5_t4": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t4_eq"},
}
DEFAULT_PROBE_PAIR = "t2p5_t5"

GAMMA_DEFAULT = 0.50
GAMMA_MIN = 0.25
GAMMA_MAX = 1.35

ROLE_GROUPS_2PT: tuple[str, ...] = ("attn", "mlp", "experts_down", "experts_gate_up")

_WIDTH_SORT_ORDER: dict[str, float] = {
    "2": 2.0, "2.5": 2.5, "3": 3.0, "3.5": 3.5, "4": 4.0, "t5": 5.0, "t6": 6.0, "8": 8.0,
}


def _rht_signs_batched(count: int, dim: int, seed_base: int, seed_stride: int, device: torch.device) -> torch.Tensor:
    rows = [
        torch.randint(
            0, 2, (dim,), generator=torch.Generator().manual_seed(int(seed_base + i * seed_stride)), dtype=torch.int8
        ) * 2 - 1
        for i in range(count)
    ]
    return torch.stack(rows, dim=0).to(device=device, dtype=torch.float32)


def _standin_scale_from_stats(
    row_amax: torch.Tensor,
    row_std: torch.Tensor | None,
    eff_qmax: float,
    clip_sigma: float | None,
) -> torch.Tensor:
    if clip_sigma is not None:
        assert row_std is not None
        clip_val = torch.where(row_std > 1e-12, float(clip_sigma) * row_std, row_amax)
    else:
        clip_val = row_amax
    return (clip_val / float(eff_qmax)).half().float().clamp_min(1e-30)


def _standin_scale(Wr: torch.Tensor, eff_qmax: float, clip_sigma: float | None) -> torch.Tensor:
    row_amax = Wr.abs().amax(dim=-1, keepdim=True)
    row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if clip_sigma is not None else None
    return _standin_scale_from_stats(row_amax, row_std, eff_qmax, clip_sigma)


def _rotated_standin_2d_multi(
    W2: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    chunk_rows: int = 8192,
) -> list[tuple[torch.Tensor, float, float]]:
    """Fused multi-spec 2D rotated stand-in: runs forward RHT, stats, and norm ONCE across all ``specs``."""
    N, K = int(W2.shape[0]), int(W2.shape[1])
    orig_dtype, dev = W2.dtype, W2.device
    from fitq.format.hadamard import RHT
    Ui = RHT(K, seed, device=dev) if (K >= 16 and K % 16 == 0) else None
    Uo = RHT(N, seed + 1, 128, device=dev) if (bool(rot_out) and N >= 16 and N % 16 == 0) else None
    b_out = int(Uo.b) if Uo is not None else 1
    step = max(b_out, (int(chunk_rows) // b_out) * b_out) if Uo is not None else max(1, int(chunk_rows))
    need_std = any(cs is not None for _qm, cs in specs)
    M = len(specs)
    err_accs = [torch.zeros((), dtype=torch.float64, device=dev) for _ in range(M)]
    norm_acc = torch.zeros((), dtype=torch.float64, device=dev)
    outs = [torch.empty_like(W2) for _ in range(M)]
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        Wf = W2[r0:r1].float()
        Wr_in = Ui.fwd(Wf) if Ui is not None else Wf
        Uo_c = None if Uo is None else (Uo if (r0 == 0 and r1 == N) else RHT.from_signs(Uo.signs[r0:r1] < 0, b_out, device=dev))
        Wr = Uo_c.fwd(Wr_in.T).T if Uo_c is not None else Wr_in
        norm_acc += Wf.pow(2).sum(dtype=torch.float64)
        row_amax = Wr.abs().amax(dim=-1, keepdim=True)
        row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if need_std else None
        for j, (eff_qmax, clip_sigma) in enumerate(specs):
            scale = _standin_scale_from_stats(row_amax, row_std, float(eff_qmax), clip_sigma)
            Qr = (Wr / scale).round().clamp(-float(eff_qmax), float(eff_qmax)) * scale
            Q_in = Uo_c.inv(Qr.T).T if Uo_c is not None else Qr
            Q = Ui.inv(Q_in) if Ui is not None else Q_in
            err_accs[j] += (Q - Wf).pow(2).sum(dtype=torch.float64)
            outs[j][r0:r1] = Q.to(orig_dtype)
            del scale, Qr, Q_in, Q
        del Wf, Wr_in, Wr, row_amax, row_std
    vals = torch.stack([norm_acc, *err_accs]).cpu().tolist()
    norm_sq = float(vals[0])
    return [(outs[j], float(vals[j + 1]), norm_sq) for j in range(M)]


def _rotated_standin_2d(
    W2: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True, chunk_rows: int = 8192,
    qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Rotated-basis uniform stand-in quantization on 2D ``[N, K]`` (supports Gaussian-sigma clipping or amax RTN)."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_2d_multi(
        W2, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out, chunk_rows=chunk_rows,
    )[0]


def _rotated_standin_3d_multi(
    W3: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
) -> list[tuple[torch.Tensor, float, float, list[float]]]:
    """Fused multi-spec batched 3D MoE rotated stand-in: runs sign RNG, forward RHT, and norm ONCE."""
    E, N, K = int(W3.shape[0]), int(W3.shape[1]), int(W3.shape[2])
    orig_dtype, out_dev = W3.dtype, W3.device
    dev = compute_dev if (compute_dev is not None and compute_dev.type == "cuda") else out_dev
    use_rot_in, use_rot_out = (K >= 16 and K % 16 == 0), (bool(rot_out) and N >= 16 and N % 16 == 0)
    from fitq.format.hadamard import hadamard_matrix, pow2_block
    b_in, b_out = (pow2_block(K) if use_rot_in else 1), (pow2_block(N, 128) if use_rot_out else 1)
    H_in = hadamard_matrix(b_in, dev, torch.float32) if use_rot_in else None
    H_out = hadamard_matrix(b_out, dev, torch.float32) if use_rot_out else None
    M = len(specs)
    out_storage_dev = out_dev
    if out_dev.type == "cuda":
        need_b = M * int(W3.numel()) * int(W3.element_size())
        try:
            free_b, total_b = torch.cuda.mem_get_info(out_dev)
            flush_res_b = min(6 << 30, int(total_b * 0.12)) if total_b > 0 else (6 << 30)
            fallback_res_b = min(4 << 30, int(total_b * 0.08)) if total_b > 0 else (4 << 30)
            if free_b < need_b + flush_res_b:
                torch.cuda.empty_cache()
                free_b, _ = torch.cuda.mem_get_info(out_dev)
            if free_b < need_b + fallback_res_b:
                out_storage_dev = torch.device("cpu")
        except Exception:
            pass
    need_std = any(cs is not None for _qm, cs in specs)
    outs = [torch.empty(W3.shape, dtype=orig_dtype, device=out_storage_dev) for _ in range(M)]
    err_mat = torch.empty((M, E), dtype=torch.float64, device=dev)
    norm_vec = torch.empty(E, dtype=torch.float64, device=dev)
    step = max(1, int(expert_batch))
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        Be = e1 - e0
        Wf = W3[e0:e1].to(dev, dtype=torch.float32)
        si = _rht_signs_batched(Be, K, seed + e0 * 31, 31, dev) if use_rot_in else None
        Wr_in = ((Wf * si[:, None, :]).reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) if use_rot_in else Wf
        so = _rht_signs_batched(Be, N, seed + e0 * 31 + 1, 31, dev) if use_rot_out else None
        Wr = (((Wr_in.transpose(-2, -1) * so[:, None, :]).reshape(Be, K, N // b_out, b_out) @ H_out)
              .reshape(Be, K, N).transpose(-2, -1)) if use_rot_out else Wr_in
        norm_vec[e0:e1] = Wf.pow(2).sum(dim=(-2, -1), dtype=torch.float64)
        row_amax = Wr.abs().amax(dim=-1, keepdim=True)
        row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if need_std else None
        for j, (eff_qmax, clip_sigma) in enumerate(specs):
            scale = _standin_scale_from_stats(row_amax, row_std, float(eff_qmax), clip_sigma)
            Qr = (Wr / scale).round().clamp(-float(eff_qmax), float(eff_qmax)) * scale
            Q_in = (((Qr.transpose(-2, -1).reshape(Be, K, N // b_out, b_out) @ H_out).reshape(Be, K, N) * so[:, None, :])
                    .transpose(-2, -1)) if use_rot_out else Qr
            Q = ((Q_in.reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) * si[:, None, :]) if use_rot_in else Q_in
            err_mat[j, e0:e1] = (Q - Wf).pow(2).sum(dim=(-2, -1), dtype=torch.float64)
            outs[j][e0:e1] = Q.to(out_storage_dev, dtype=orig_dtype)
            del scale, Qr, Q_in, Q
        del Wf, Wr_in, Wr, row_amax, row_std, si, so
    stacked_cpu = torch.cat([norm_vec.unsqueeze(0), err_mat], dim=0).cpu().tolist()
    norm_list = stacked_cpu[0]
    norm_sum = float(sum(norm_list))
    results: list[tuple[torch.Tensor, float, float, list[float]]] = []
    for j in range(M):
        err_list = stacked_cpu[j + 1]
        results.append((
            outs[j],
            float(sum(err_list)),
            norm_sum,
            [round(er / max(nr, 1e-30), 10) for er, nr in zip(err_list, norm_list)],
        ))
    return results


def _rotated_standin_3d(
    W3: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True, expert_batch: int = 32,
    compute_dev: torch.device | None = None, qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float, list[float]]:
    """Batched 3D MoE rotated-basis stand-in quantization with single-sync per-expert error reduction."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_3d_multi(
        W3, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out,
        expert_batch=expert_batch, compute_dev=compute_dev,
    )[0]


def _rotated_standin_multi_detail(
    W: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    chunk_rows: int = 8192,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
) -> list[tuple[torch.Tensor, float, float, list[float] | None]]:
    """Fused multi-spec stand-in quantization sharing forward RHT + sign RNG across ``specs``."""
    if W.ndim == 3:
        return [
            (q3, er, nr, pe)
            for q3, er, nr, pe in _rotated_standin_3d_multi(
                W, specs, seed=seed, rot_out=rot_out, expert_batch=expert_batch, compute_dev=compute_dev,
            )
        ]
    if W.ndim == 2:
        return [
            (q2, er, nr, None)
            for q2, er, nr in _rotated_standin_2d_multi(
                W, specs, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows,
            )
        ]
    return [(W.clone(), 0.0, 0.0, None) for _ in specs]


def _rotated_standin_detail(
    W: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True, chunk_rows: int = 8192,
    expert_batch: int = 32, compute_dev: torch.device | None = None,
    qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float, list[float] | None]:
    if W.ndim == 3:
        return _rotated_standin_3d(
            W, bits=bits, seed=seed, rot_out=rot_out, expert_batch=expert_batch,
            compute_dev=compute_dev, qmax=qmax, clip_sigma=clip_sigma,
        )
    if W.ndim == 2:
        q2, err_sq, norm_sq = _rotated_standin_2d(
            W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows, qmax=qmax, clip_sigma=clip_sigma,
        )
        return q2, err_sq, norm_sq, None
    return W.clone(), 0.0, 0.0, None


def _rotated_standin(W: torch.Tensor, bits: int, seed: int, *, rot_out: bool = True, chunk_rows: int = 8192) -> tuple[torch.Tensor, float]:
    q, err_sq, norm_sq, _ = _rotated_standin_detail(W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows)
    return q, ((err_sq / norm_sq) if norm_sq > 0.0 else 0.0)


def _rotated_standin_clipped(
    W: torch.Tensor, qmax: float, clip_sigma: float, seed: int, *, rot_out: bool = True,
    chunk_rows: int = 8192, expert_batch: int = 32, compute_dev: torch.device | None = None,
) -> tuple[torch.Tensor, float]:
    """Gaussian-sigma clipped rotated symmetric stand-in returning ``(W_q, realized_rel_mse)``."""
    q, err_sq, norm_sq, _ = _rotated_standin_detail(
        W, bits=TRUNK_PROBE_BITS, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows,
        expert_batch=expert_batch, compute_dev=compute_dev, qmax=float(qmax), clip_sigma=float(clip_sigma),
    )
    return q, ((err_sq / norm_sq) if norm_sq > 0.0 else 0.0)


def _probe_spec_for_unit(role: str, pt: str, probe_pair: str = DEFAULT_PROBE_PAIR) -> tuple[str, float, float]:
    """Resolve ``(spec_name, qmax, clip_sigma)`` for a unit role and 2-point probe tag ``'lo'`` or ``'hi'``."""
    pair = PROBE_PAIRS.get(probe_pair)
    if pair is None:
        raise ValueError(f"unknown probe_pair {probe_pair!r}; expected one of {tuple(PROBE_PAIRS)}")
    if pt == "hi":
        name = pair["high"]
    elif pt == "lo":
        is_mlp_low = str(role).lower() in ("experts", "mlp", "mlp_up", "mlp_down")
        name = pair["low_mlp"] if is_mlp_low else pair["low_attn"]
    else:
        raise ValueError(f"unknown probe tag {pt!r}; expected 'lo' or 'hi'")
    qmax, clip_sigma = PROBE_SPECS[name]
    return name, qmax, clip_sigma


def _sublayer_of_role(role: str) -> str:
    return "mlp" if str(role).lower() in ("experts", "shared", "mlp", "mlp_up", "mlp_down") else "attn"


def _sublayer_of_uid(uid: str, role: str | None = None) -> str:
    if role:
        return _sublayer_of_role(role)
    lo = str(uid).lower()
    return "mlp" if any(tok in lo for tok in (".experts", ".mlp", ".shared", ".gate_proj", ".up_proj", ".down_proj", ".w1", ".w2", ".w3")) else "attn"


def _role_group_of_unit(uid: str, role: str | None = None) -> str:
    """Role-separated 2-point anchor group: ``experts_down`` | ``experts_gate_up`` | ``attn`` | ``mlp``."""
    r = str(role or "").lower()
    u_lo = str(uid).lower()
    if r == "experts" or ".experts." in u_lo:
        return "experts_down" if u_lo.endswith(".down") else "experts_gate_up"
    return _sublayer_of_uid(uid, role)


def _select_anchor_layers(n_layers: int, loop_passes: dict[int, int] | None = None, regimes: list[str] | None = None) -> set[int]:
    """Select anchor layers covering boundaries, loop transitions, regimes, and <= 8-layer max gap."""
    anchors = set(range(n_layers)) if n_layers <= 6 else (set(range(0, n_layers, max(1, (n_layers - 1) // 5))) | {1, n_layers - 1})
    if loop_passes:
        loop_ls = sorted(int(l) for l, p in loop_passes.items() if int(p) > 1)
        if loop_ls:
            for b in (loop_ls[0] - 1, loop_ls[0], loop_ls[-1], loop_ls[-1] + 1):
                if 0 <= b < n_layers:
                    anchors.add(b)
    if regimes:
        by_reg: dict[str, list[int]] = {}
        for li, reg in enumerate(regimes[:n_layers]):
            by_reg.setdefault(reg, []).append(li)
        for idxs in by_reg.values():
            n_reg = len(idxs)
            if n_reg >= 1:
                anchors.update((idxs[0], idxs[-1]))
            if n_reg >= 3 and idxs[0] == 0:
                anchors.add(idxs[1])
            if n_reg >= 4:
                n_want = 3 if n_reg < 6 else (4 if n_reg < 14 else 5)
                if sum(1 for li in idxs if li in anchors) < n_want:
                    anchors.update(idxs[int(round(k * (n_reg - 1) / float(n_want - 1)))] for k in range(1, n_want - 1))
            idx_pos = {li: pos for pos, li in enumerate(idxs)}
            while True:
                reg_anc = [li for li in idxs if li in anchors]
                added = False
                for a, b in zip(reg_anc, reg_anc[1:]):
                    if b - a > 8 and idx_pos[b] - idx_pos[a] > 1:
                        anchors.add(idxs[(idx_pos[a] + idx_pos[b]) // 2])
                        added = True
                if not added:
                    break
    return anchors


def _layer_regimes(n_layers: int, arch: Any, loop_passes: dict[int, int] | None = None) -> list[str]:
    ltypes = getattr(arch, "layer_types", None)
    lp = {int(l): int(p) for l, p in (loop_passes or {}).items() if int(p) > 1}
    ls, le = (min(lp), max(lp) + 1) if lp else (-1, -1)
    return [
        f"{('pre' if l < ls else 'loop' if l < le else 'post') if lp else 'trunk'}:"
        f"{str(ltypes[l]) if (isinstance(ltypes, (list, tuple)) and l < len(ltypes)) else 'full'}"
        for l in range(n_layers)
    ]


def _interp_map_kl_by_regime(anchor_map_kl: dict[int, float], n_layers: int, regimes: list[str] | None = None) -> dict[int, float]:
    """Log-linear interpolation of anchor map KL per ``(loop_regime, layer_type)`` regime."""
    if not anchor_map_kl:
        return {l: 1.0 for l in range(n_layers)}
    all_xs = sorted(anchor_map_kl)
    by_reg: dict[str, list[int]] = {}
    if regimes and len(regimes) == n_layers:
        for l in all_xs:
            by_reg.setdefault(regimes[l], []).append(l)

    def _interp_from(l: int, xs: list[int]) -> float:
        if l in anchor_map_kl:
            return anchor_map_kl[l]
        if l <= xs[0]:
            return anchor_map_kl[xs[0]]
        if l >= xs[-1]:
            return anchor_map_kl[xs[-1]]
        lo, hi = max(x for x in xs if x < l), min(x for x in xs if x > l)
        v0, v1, t = float(anchor_map_kl[lo]), float(anchor_map_kl[hi]), (l - lo) / float(hi - lo)
        return math.exp(math.log(v0) + t * (math.log(v1) - math.log(v0))) if (v0 > 0.0 and v1 > 0.0) else (v0 + (v1 - v0) * t)

    return {
        l: max(1e-12, _interp_from(l, (by_reg.get(regimes[l], []) if (regimes and l < len(regimes)) else []) or all_xs))
        for l in range(n_layers)
    }


def _curve_from_probe(kl_probe: float, mse_probe: float | None = None) -> dict[str, float]:
    kl_p = max(0.0, float(kl_probe))
    ref_mse = float(mse_probe) if (mse_probe is not None and mse_probe > 1e-12) else WIDTH_MSE["t5"]
    curve = {w: round(kl_p * (WIDTH_MSE[w] / ref_mse), 10) for w in WIDTH_ORDER}
    run = None
    for w in WIDTH_ORDER:
        run = curve[w] if run is None else min(run, curve[w])
        curve[w] = run
    return curve


def _slope_from_2pt(kl_l: float, ml: float, kl_h: float, mh: float) -> float:
    """Floor-cancelling linear KL/MSE slope from non-negative 2-point ``(low, high)`` measurements.

    Returns ``0.0`` whenever ``dkl <= 1e-15`` or ``dm <= 1e-12`` (noise floor swallowed the slope)
    rather than falling back to ``kl_h / mh``, which would divide the chaos floor by a tiny high-bit MSE.
    """
    dm = ml - mh
    dkl = kl_l - kl_h
    if dm > 1e-12 and dkl > 1e-15:
        return dkl / dm
    return 0.0


def _curve_from_2pt(kl_lo: float, m_lo: float, kl_hi: float, m_hi: float) -> tuple[dict[str, float], float]:
    """Reconstruct strictly convex floor-cancelled KL(w) across WIDTH_ORDER and diagnostic ``gamma``."""
    raw_kl_l, raw_kl_h = float(kl_lo), float(kl_hi)
    ml, mh = float(m_lo), float(m_hi)
    if not (math.isfinite(raw_kl_l) and math.isfinite(raw_kl_h) and math.isfinite(ml) and math.isfinite(mh)):
        raise ValueError(f"non-finite 2-point probe inputs: kl=({kl_lo}, {kl_hi}), mse=({m_lo}, {m_hi})")
    kl_l, kl_h = max(0.0, raw_kl_l), max(0.0, raw_kl_h)
    if mh <= 1e-12 or ml <= mh * 1.01 or kl_h <= 1e-15 or kl_l <= 1.01 * kl_h:
        gamma = GAMMA_DEFAULT
    else:
        raw_gamma = math.log(kl_l / kl_h) / math.log(ml / mh)
        gamma = max(GAMMA_MIN, min(GAMMA_MAX, raw_gamma))
    slope = _slope_from_2pt(kl_l, ml, kl_h, mh)
    curve = {w: round(slope * WIDTH_MSE[w], 10) for w in WIDTH_ORDER}
    run = None
    for w in WIDTH_ORDER:
        run = curve[w] if run is None else min(run, curve[w])
        curve[w] = run
    return curve, float(gamma)


def _median_pos(vals: list[float]) -> float:
    pos = sorted(v for v in vals if v > 0.0 and math.isfinite(v))
    if not pos:
        return 1.0
    m = len(pos) // 2
    return pos[m] if len(pos) % 2 == 1 else 0.5 * (pos[m - 1] + pos[m])


def _sorted_width_keys(keys) -> list[str]:
    return sorted(keys, key=lambda k: (_WIDTH_SORT_ORDER.get(str(k), 99.0), str(k)))


def _combine_domain_curves(
    domain_curves: dict[str, dict[str, dict[str, float]]], all_uids: list[str], *, max_weight: float = 0.3,
) -> dict[str, dict[str, float]]:
    """Combine median-normalized per-domain curves via ``max_weight*max + (1-max_weight)*mean``."""
    if not (0.0 <= max_weight <= 1.0):
        raise ValueError(f"max_weight must be in [0, 1], got {max_weight}")
    doms = sorted(domain_curves.keys())
    if not doms:
        return {}
    if len(doms) == 1:
        return {
            uid: {w: domain_curves[doms[0]][uid][w] for w in _sorted_width_keys(domain_curves[doms[0]][uid])}
            for uid in all_uids if uid in domain_curves[doms[0]]
        }
    dom_scales = {
        d: _median_pos([float(c.get("4", c.get("t6", 0.0))) for uid, c in domain_curves[d].items() if uid != "head"])
        for d in doms
    }
    global_scale = _median_pos(list(dom_scales.values()))
    combined: dict[str, dict[str, float]] = {}
    for uid in all_uids:
        present = [d for d in doms if uid in domain_curves[d]]
        if not present:
            continue
        w_keys = _sorted_width_keys(domain_curves[present[0]][uid].keys())
        curve: dict[str, float] = {}
        for w in w_keys:
            norm_vals = [float(domain_curves[d][uid][w]) / max(dom_scales[d], 1e-12) for d in present if w in domain_curves[d][uid]]
            mean_v = sum(norm_vals) / float(max(1, len(norm_vals)))
            max_v = max(norm_vals) if norm_vals else 0.0
            curve[w] = round((max_weight * max_v + (1.0 - max_weight) * mean_v) * global_scale, 10)
        run = None
        for w in w_keys:
            run = curve[w] if run is None else min(run, curve[w])
            curve[w] = run
        combined[uid] = curve
    return combined


def _resolve_probe_kls_for_domain(
    *, units_meta: list[dict], n_layers: int, layer_regimes: list[str] | None,
    d_iso: dict[str, list[float]], d_l_iso: dict[int, float], d_map_kl: dict[int, float],
    d_sub_raw: dict[str, dict[int, float]], d_direct_raw: dict[str, float],
    group_names: tuple[str, ...], group_fn, default_mse: float,
    grp_share_override: dict[str, float] | None = None,
    layer_ratio_override: dict[str, float] | None = None,
) -> tuple[dict[str, tuple[float, float]], dict[int, float]]:
    """Resolve ``{uid: (kl_probe, rel_mse)}`` and layer gains for one domain and one probe width."""
    interp_kl = _interp_map_kl_by_regime(d_map_kl, n_layers, regimes=layer_regimes)
    interp_sub_kl = {
        grp: _interp_map_kl_by_regime(d_sub_raw[grp], n_layers, regimes=layer_regimes)
        for grp in group_names if d_sub_raw.get(grp)
    }
    lg = {
        l: max((interp_kl[l] / float(d_l_iso.get(l, 0.0))) if float(d_l_iso.get(l, 0.0)) > 1e-18 else interp_kl[l], 1e-9)
        for l in range(n_layers)
    }
    grp_iso_sum: dict[tuple[int, str], float] = {}
    grp_unit_cnt: dict[tuple[int, str], int] = {}
    for um in units_meta:
        key = (int(um["layer"]), group_fn(um["uid"], um.get("role")))
        grp_iso_sum[key] = grp_iso_sum.get(key, 0.0) + max(0.0, float((d_iso.get(um["uid"]) or [0.0])[0]))
        grp_unit_cnt[key] = grp_unit_cnt.get(key, 0) + 1

    d_direct = {k: max(0.0, float(v)) for k, v in d_direct_raw.items()}
    if d_direct:
        dir_groups: dict[tuple[int, str | None], list[str]] = {}
        for um in units_meta:
            uid = um["uid"]
            if uid not in d_direct:
                continue
            l, grp = int(um["layer"]), group_fn(uid, um.get("role"))
            if (d_sub_raw.get(grp) or {}).get(l) is not None:
                dir_groups.setdefault((l, grp), []).append(uid)
            elif d_map_kl.get(l) is not None:
                dir_groups.setdefault((l, None), []).append(uid)
        for (l, grp), grp_uids in dir_groups.items():
            ref_kl = float(d_sub_raw[grp][l]) if grp is not None else float(d_map_kl[l])
            sum_dir = sum(d_direct[u] for u in grp_uids)
            if ref_kl > 0.0 and sum_dir > ref_kl:
                sc = ref_kl / sum_dir
                for u in grp_uids:
                    d_direct[u] *= sc

    out: dict[str, tuple[float, float]] = {}
    for um in units_meta:
        uid, layer = um["uid"], int(um["layer"])
        grp = group_fn(uid, um.get("role"))
        iso_sq, rel_mse = d_iso.get(uid, [0.0, default_mse])
        if uid in d_direct:
            kl_probe = float(d_direct[uid])
        elif grp in interp_sub_kl:
            if grp_share_override is not None and uid in grp_share_override:
                kl_probe = float(interp_sub_kl[grp][layer]) * float(grp_share_override[uid])
            elif grp_unit_cnt.get((layer, grp), 0) == 1:
                kl_probe = float(interp_sub_kl[grp][layer])
            elif grp_iso_sum.get((layer, grp), 0.0) > 1e-18:
                kl_probe = float(interp_sub_kl[grp][layer]) * (max(0.0, float(iso_sq)) / grp_iso_sum[(layer, grp)])
            else:
                kl_probe = lg.get(layer, 1.0) * float(iso_sq)
        elif layer_ratio_override is not None and uid in layer_ratio_override:
            kl_probe = float(interp_kl[layer]) * float(layer_ratio_override[uid])
        else:
            kl_probe = lg.get(layer, 1.0) * float(iso_sq)
        out[uid] = (kl_probe, float(rel_mse))
    return out, lg


def _consistent_2pt_shares(
    units_meta: list[dict],
    d_iso_lo: dict[str, list[float]],
    d_iso_hi: dict[str, list[float]],
    d_l_iso_lo: dict[int, float],
    d_l_iso_hi: dict[int, float],
    group_fn,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute a single consistent per-unit share applied to BOTH low and high 2-point probe KLs.

    Using ``iso_lo / grp_iso_sum_lo`` (falling back to ``iso_hi / grp_iso_sum_hi`` when ``lo`` sum <= 1e-18)
    guarantees that whenever ``sub_kl_lo > sub_kl_hi``, every positive-share unit in that group has
    ``kl_lo > kl_hi``, preventing sub-linear ``iso_sq`` drift from inverting 2-point slopes.
    """
    grp_sum_lo: dict[tuple[int, str], float] = {}
    grp_sum_hi: dict[tuple[int, str], float] = {}
    grp_cnt: dict[tuple[int, str], int] = {}
    for um in units_meta:
        uid, layer = um["uid"], int(um["layer"])
        key = (layer, group_fn(uid, um.get("role")))
        grp_sum_lo[key] = grp_sum_lo.get(key, 0.0) + max(0.0, float((d_iso_lo.get(uid) or [0.0])[0]))
        grp_sum_hi[key] = grp_sum_hi.get(key, 0.0) + max(0.0, float((d_iso_hi.get(uid) or [0.0])[0]))
        grp_cnt[key] = grp_cnt.get(key, 0) + 1

    grp_share: dict[str, float] = {}
    layer_ratio: dict[str, float] = {}
    for um in units_meta:
        uid, layer = um["uid"], int(um["layer"])
        key = (layer, group_fn(uid, um.get("role")))
        iso_lo = max(0.0, float((d_iso_lo.get(uid) or [0.0])[0]))
        iso_hi = max(0.0, float((d_iso_hi.get(uid) or [0.0])[0]))
        if grp_cnt.get(key, 0) == 1:
            grp_share[uid] = 1.0
        elif grp_sum_lo.get(key, 0.0) > 1e-18:
            grp_share[uid] = iso_lo / grp_sum_lo[key]
        elif grp_sum_hi.get(key, 0.0) > 1e-18:
            grp_share[uid] = iso_hi / grp_sum_hi[key]

        l_lo = float(d_l_iso_lo.get(layer, 0.0))
        l_hi = float(d_l_iso_hi.get(layer, 0.0))
        if l_lo > 1e-18:
            layer_ratio[uid] = iso_lo / l_lo
        elif l_hi > 1e-18:
            layer_ratio[uid] = iso_hi / l_hi
    return grp_share, layer_ratio


def _finalize_optional_sections(
    doc: dict[str, Any], *, domains: list[str], domain_curves: dict, rows: int,
    route_counts: dict | None, route_rows: int | None, expert_errors: dict | None, routed_energy: dict | None,
    kl_mask_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(domains) > 1:
        doc["domain_units"] = domain_curves
    if route_counts:
        doc["route_counts"] = route_counts
        doc["route_rows"] = int(route_rows if route_rows is not None else rows)
    if expert_errors:
        doc["expert_errors"] = dict(sorted(expert_errors.items()))
    if routed_energy:
        clean_re = {
            sec: {dom: {str(k): lm[k] for k in sorted(lm, key=lambda x: int(x))}
                  for dom in sorted(sec_m) if isinstance((lm := sec_m.get(dom)), dict) and lm}
            for sec in ("gate_up", "down", "counts") if isinstance((sec_m := routed_energy.get(sec)), dict)
        }
        clean_re = {sec: v for sec, v in clean_re.items() if v}
        if clean_re:
            doc["routed_energy"] = clean_re
    if kl_mask_summary is not None:
        doc["kl_mask_summary"] = kl_mask_summary
    return doc


def _assemble_sensitivity_doc(
    *, model_path: str, rows: int, seq_len: int, seed: int, n_layers: int, domains: list[str],
    units_meta: list[dict], unit_iso_sq_by_domain: dict[str, dict[str, list[float]]],
    layer_iso_sq_by_domain: dict[str, dict[int, float]], layer_map_kl_by_domain: dict[str, dict[int, float]],
    direct_unit_kl_by_domain: dict[str, dict[str, float]], layer_regimes: list[str] | None,
    head_curve_by_domain: dict[str, dict[str, float]] | None, route_counts: dict[str, dict[str, list[int]]] | None,
    expert_errors: dict[str, list[float]] | None,
    sublayer_map_kl_by_domain: dict[str, dict[str, dict[int, float]]] | None = None,
    route_rows: int | None = None, routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None = None,
    kl_mask_summary: dict[str, Any] | None = None,
    sensitivity_format: str = "fitq-sensitivity/1",
) -> dict:
    """Assemble legacy 1-point ``fitq-sensitivity/1`` document from anchor maps, iso^2, and direct L0/L1 KL."""
    domain_curves: dict[str, dict[str, dict[str, float]]] = {}
    layer_gains_by_domain: dict[str, dict[int, float]] = {}
    all_uids = [u["uid"] for u in units_meta] + (["head"] if head_curve_by_domain else [])
    has_sublayer_maps = bool(sublayer_map_kl_by_domain and any(
        bool((sublayer_map_kl_by_domain.get(d) or {}).get(sb)) for d in domains for sb in ("attn", "mlp")))

    for d in domains:
        resolved, lg = _resolve_probe_kls_for_domain(
            units_meta=units_meta, n_layers=n_layers, layer_regimes=layer_regimes,
            d_iso=unit_iso_sq_by_domain.get(d, {}), d_l_iso=layer_iso_sq_by_domain.get(d, {}),
            d_map_kl=layer_map_kl_by_domain.get(d, {}),
            d_sub_raw=(sublayer_map_kl_by_domain.get(d) or {}) if sublayer_map_kl_by_domain else {},
            d_direct_raw=direct_unit_kl_by_domain.get(d, {}),
            group_names=("attn", "mlp"), group_fn=_sublayer_of_uid, default_mse=WIDTH_MSE["t5"],
        )
        layer_gains_by_domain[d] = lg
        dc = {um["uid"]: _curve_from_probe(*resolved[um["uid"]]) for um in units_meta}
        if head_curve_by_domain and d in head_curve_by_domain:
            dc["head"] = {w: head_curve_by_domain[d][w] for w in _sorted_width_keys(head_curve_by_domain[d])}
        domain_curves[d] = dc

    doc: dict[str, Any] = {
        "format": sensitivity_format, "model": str(model_path),
        "method": "rotated_standin_kl_fp32_submapinterp" if has_sublayer_maps else "rotated_standin_kl_fp32_mapinterp",
        "probe_bits": TRUNK_PROBE_BITS, "rows": int(rows), "seq_len": int(seq_len), "seed": int(seed),
        "domains": list(domains),
        "layer_gains": {str(l): round(sum(layer_gains_by_domain[d].get(l, 1.0) for d in domains) / float(max(1, len(domains))), 10)
                        for l in range(n_layers)},
        "units": _combine_domain_curves(domain_curves, all_uids),
    }
    return _finalize_optional_sections(
        doc, domains=domains, domain_curves=domain_curves, rows=rows,
        route_counts=route_counts, route_rows=route_rows, expert_errors=expert_errors, routed_energy=routed_energy,
        kl_mask_summary=kl_mask_summary,
    )


def _assemble_sensitivity_doc_2pt(
    *, model_path: str, rows: int, seq_len: int, seed: int, n_layers: int, domains: list[str],
    units_meta: list[dict], probes: dict[str, dict[str, Any]], probe_pair: str,
    layer_regimes: list[str] | None, head_curve_by_domain: dict[str, dict[str, float]] | None,
    route_counts: dict[str, dict[str, list[int]]] | None, expert_errors: dict[str, list[float]] | None,
    route_rows: int | None = None, routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None = None,
    kl_mask_summary: dict[str, Any] | None = None,
    sensitivity_format: str = "fitq-sensitivity/1",
) -> dict:
    """Assemble floor-cancelling 2-point FP32 ``fitq-sensitivity/1`` document with role-separated anchor streams."""
    domain_curves: dict[str, dict[str, dict[str, float]]] = {}
    layer_gains_by_domain: dict[str, dict[int, float]] = {}
    gamma_accum: dict[str, list[float]] = {u["uid"]: [] for u in units_meta}
    chaos_floor_accum: dict[str, list[float]] = {u["uid"]: [] for u in units_meta}
    all_uids = [u["uid"] for u in units_meta] + (["head"] if head_curve_by_domain else [])

    for d in domains:
        d_iso_lo = probes["lo"]["unit_iso_sq_by_domain"].get(d, {})
        d_iso_hi = probes["hi"]["unit_iso_sq_by_domain"].get(d, {})
        d_l_iso_lo = probes["lo"]["layer_iso_sq_by_domain"].get(d, {})
        d_l_iso_hi = probes["hi"]["layer_iso_sq_by_domain"].get(d, {})
        grp_share, layer_ratio = _consistent_2pt_shares(
            units_meta, d_iso_lo, d_iso_hi, d_l_iso_lo, d_l_iso_hi, _role_group_of_unit,
        )
        res_lo, _ = _resolve_probe_kls_for_domain(
            units_meta=units_meta, n_layers=n_layers, layer_regimes=layer_regimes,
            d_iso=d_iso_lo, d_l_iso=d_l_iso_lo,
            d_map_kl=probes["lo"]["layer_map_kl_by_domain"].get(d, {}),
            d_sub_raw=probes["lo"]["sublayer_map_kl_by_domain"].get(d, {}),
            d_direct_raw=probes["lo"]["direct_unit_kl_by_domain"].get(d, {}),
            group_names=ROLE_GROUPS_2PT, group_fn=_role_group_of_unit, default_mse=WIDTH_MSE["2.5"],
            grp_share_override=grp_share, layer_ratio_override=layer_ratio,
        )
        res_hi, lg_hi = _resolve_probe_kls_for_domain(
            units_meta=units_meta, n_layers=n_layers, layer_regimes=layer_regimes,
            d_iso=d_iso_hi, d_l_iso=d_l_iso_hi,
            d_map_kl=probes["hi"]["layer_map_kl_by_domain"].get(d, {}),
            d_sub_raw=probes["hi"]["sublayer_map_kl_by_domain"].get(d, {}),
            d_direct_raw=probes["hi"]["direct_unit_kl_by_domain"].get(d, {}),
            group_names=ROLE_GROUPS_2PT, group_fn=_role_group_of_unit, default_mse=WIDTH_MSE["t5"],
            grp_share_override=grp_share, layer_ratio_override=layer_ratio,
        )
        layer_gains_by_domain[d] = lg_hi
        dc: dict[str, dict[str, float]] = {}
        for um in units_meta:
            uid = um["uid"]
            kl_lo, m_lo = res_lo[uid]
            kl_hi, m_hi = res_hi[uid]
            curve, gamma = _curve_from_2pt(kl_lo, m_lo, kl_hi, m_hi)
            kl_l_cl, kl_h_cl = max(0.0, float(kl_lo)), max(0.0, float(kl_hi))
            slope = _slope_from_2pt(kl_l_cl, float(m_lo), kl_h_cl, float(m_hi))
            dc[uid] = curve
            gamma_accum[uid].append(gamma)
            chaos_floor_accum[uid].append(max(0.0, kl_h_cl - slope * float(m_hi)))
        if head_curve_by_domain and d in head_curve_by_domain:
            dc["head"] = {w: head_curve_by_domain[d][w] for w in _sorted_width_keys(head_curve_by_domain[d])}
        domain_curves[d] = dc

    doc: dict[str, Any] = {
        "format": sensitivity_format, "model": str(model_path),
        "method": "rotated_standin_2pt_fp32_submapinterp",
        "activation_route": "fp32", "sensitivity_mode": "2pt-fp32",
        "probe_pair": str(probe_pair), "probe_points": dict(PROBE_PAIRS[probe_pair]),
        "gamma_by_unit": {uid: round(sum(gs) / float(len(gs)), 6) for uid, gs in sorted(gamma_accum.items()) if gs},
        "chaos_floor_by_unit": {
            uid: round(sum(fs) / float(len(fs)), 10) for uid, fs in sorted(chaos_floor_accum.items()) if fs
        },
        "rows": int(rows), "seq_len": int(seq_len), "seed": int(seed),
        "domains": list(domains),
        "layer_gains": {str(l): round(sum(layer_gains_by_domain[d].get(l, 1.0) for d in domains) / float(max(1, len(domains))), 10)
                        for l in range(n_layers)},
        "units": _combine_domain_curves(domain_curves, all_uids),
    }
    return _finalize_optional_sections(
        doc, domains=domains, domain_curves=domain_curves, rows=rows,
        route_counts=route_counts, route_rows=route_rows, expert_errors=expert_errors, routed_energy=routed_energy,
        kl_mask_summary=kl_mask_summary,
    )
