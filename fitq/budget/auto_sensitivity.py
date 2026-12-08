# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stratified multi-domain per-unit sensitivity sweep for ``fitq quantize --quality max``.

Runs in FP32 with TF32 on CUDA, streaming one layer at a time with 5-bit rotated RTN trunk probes,
sublayer-isolated anchor map KL interpolation, direct L0/L1 end-to-end KL, batched 3D MoE stand-ins,
adaptive MoE routing coverage, per-expert routed perturbation energy, multi-GPU sharding
(``--shard I/N`` + ``--clean-cache``), and deterministic merging (``--merge``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from fitq.budget import automap
from fitq.budget.rules import WIDTH_MSE, WIDTH_ORDER
from fitq.convert.runner import (
    LayerPrefetcher as _LayerPrefetcher,
    RoutingTap,
    apply_expert_gate as _apply_expert_gate,
    arch_schedule_info,
    available_host_ram_bytes as _available_host_ram_bytes,
    check_cold_expert_coverage as _check_cold_expert_coverage,
    extract_experts_inputs as _extract_experts_inputs,
    free_cuda_mem as _runner_free_cuda_mem,
    looped_vram_reserve_gib as _looped_vram_reserve_gib,
    ple_ctx as _runner_ple_ctx,
    resolve_unit_params,
    run_app as _run_app,
    same_device as _same_device,
    vram_budget_bytes as _vram_budget_bytes,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.text.schema import (
    extract_row_domains as _extract_row_domains,
    stratified_row_indices as _stratified_row_indices,
)

SENSITIVITY_FORMAT = "fitq-sensitivity/1"
SHARD_FORMAT = "fitq-sensitivity-shard/2"
CLEAN_CACHE_FORMAT = "fitq-sens-clean-cache/1"
DEFAULT_MAX_ROWS = 32
DEFAULT_MAX_TOKENS = 1024
DEFAULT_KL_CHUNK_TOKENS = 512
TRUNK_PROBE_BITS = 5
HEAD_T6_VS_PLAIN6_RATIO = 0.262  # fitq/budget/presets/codes_fitq10.json["codes"]["6"]["vs_plain6_role"]["head"]

ADAPTIVE_ROUTE_BATCH_ROWS = 64
ADAPTIVE_ROUTE_MIN_HITS = 10
ADAPTIVE_ROUTE_TAIL_FRAC = 0.05
ADAPTIVE_ROUTE_SPEARMAN_TARGET = 0.99
ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN = 0.995
ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE = 2

_UNCACHEABLE = object()
_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "self_attention")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "ffn")
_DTYPE_BY_STR: dict[str, torch.dtype] = {
    "torch.float32": torch.float32, "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16, "torch.float64": torch.float64,
}
_WIDTH_SORT_ORDER: dict[str, float] = {
    "2": 2.0, "2.5": 2.5, "3": 3.0, "3.5": 3.5, "4": 4.0, "t5": 5.0, "t6": 6.0, "8": 8.0,
}


class AutoSensitivityError(ValueError):
    """Hard refusal for invalid auto-sensitivity inputs, unmatched units, or non-finite measurements."""


# ---------------------------------------------------------------------------------------------------- routing & tokens
def auto_route_rows(n_experts: int, top_k: int, *, base_rows: int = DEFAULT_MAX_ROWS, cap: int = 256) -> int:
    """Initial clean routing-pass row count for MoE expert coverage (``ceil(2 * E / top_k)``, clamped)."""
    if int(n_experts) <= 1:
        return int(base_rows)
    return min(int(cap), max(int(base_rows), int(math.ceil(2.0 * float(n_experts) / float(max(1, int(top_k)))))))


def auto_route_rows_ceiling(n_experts: int, top_k: int, *, base_rows: int = DEFAULT_MAX_ROWS) -> int:
    """Safety ceiling on total adaptive MoE routing rows."""
    if int(n_experts) <= 1:
        return int(base_rows)
    init_r = auto_route_rows(n_experts, top_k, base_rows=base_rows)
    return max(int(base_rows), init_r, max(192, min(512, (16 * int(n_experts)) // max(1, int(top_k)))))


def _is_auto_route_rows(route_rows: int | str | None) -> bool:
    return route_rows is None or (isinstance(route_rows, str) and route_rows.strip().lower() == "auto")


def _resolve_route_rows(route_rows: int | str | None, *, base_rows: int, n_experts: int, top_k: int) -> int:
    if _is_auto_route_rows(route_rows):
        return max(int(base_rows), auto_route_rows(n_experts, top_k, base_rows=int(base_rows)))
    if isinstance(route_rows, bool):
        raise AutoSensitivityError(f"--route-rows must be 'auto' or a positive integer, got {route_rows!r}")
    try:
        val = int(route_rows)
    except (TypeError, ValueError):
        raise AutoSensitivityError(f"--route-rows must be 'auto' or a positive integer, got {route_rows!r}") from None
    if val < 1:
        raise AutoSensitivityError(f"--route-rows must be >= 1, got {val}")
    return val


def _average_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def _spearman_rank_corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n != len(b) or n < 2:
        return 1.0
    ra, rb = _average_ranks([float(x) for x in a]), _average_ranks([float(x) for x in b])
    ma, mb = sum(ra) / float(n), sum(rb) / float(n)
    da, db = [x - ma for x in ra], [x - mb for x in rb]
    na, nb = math.sqrt(sum(x * x for x in da)), math.sqrt(sum(x * x for x in db))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0 if (na <= 1e-12 and nb <= 1e-12) else 0.0
    return max(-1.0, min(1.0, float(sum(x * y for x, y in zip(da, db)) / (na * nb))))


def _routing_tail_under_hits_median(
    route_counts: dict[str, dict[Any, list[int | float]]], n_experts: int, *, min_hits: int = ADAPTIVE_ROUTE_MIN_HITS,
) -> float:
    if n_experts <= 0 or not route_counts:
        return 1.0
    layers = {lk for by_l in route_counts.values() if isinstance(by_l, dict) for lk in by_l}
    if not layers:
        return 1.0
    fracs: list[float] = []
    for lk in sorted(layers, key=lambda x: int(x)):
        cells = under = 0
        for by_l in route_counts.values():
            vec = by_l.get(lk) if isinstance(by_l, dict) else None
            if vec is not None and len(vec) >= n_experts:
                cells += n_experts
                under += sum(1 for c in vec[:n_experts] if float(c) < float(min_hits))
        if cells > 0:
            fracs.append(float(under) / float(cells))
    if not fracs:
        return 1.0
    fracs.sort()
    m = len(fracs) // 2
    return fracs[m] if len(fracs) % 2 == 1 else 0.5 * (fracs[m - 1] + fracs[m])


def _routing_usage_weights_by_layer(route_counts: dict[str, dict[Any, list[int | float]]], n_experts: int) -> dict[int, list[float]]:
    if n_experts <= 0 or not route_counts:
        return {}
    rc_int: dict[str, dict[int, list[float]]] = {}
    layers: set[int] = set()
    for dom, by_l in route_counts.items():
        if not isinstance(by_l, dict):
            continue
        d_map = {int(lk): [float(x) for x in vec] for lk, vec in by_l.items()
                 if isinstance(vec, list) and len(vec) == n_experts}
        if d_map:
            rc_int[str(dom)] = d_map
            layers.update(d_map)
    out: dict[int, list[float]] = {}
    for li in sorted(layers):
        res = automap._compute_per_expert_usage_and_shares(li, n_experts, rc_int)
        if res is not None:
            out[li] = res[0]
    return out


class _AdaptiveRoutingStopper:
    """Convergence checker for adaptive streaming MoE routing coverage (tail hits + Spearman stability)."""

    def __init__(
        self, n_experts: int, *, min_hits: int = ADAPTIVE_ROUTE_MIN_HITS,
        tail_frac_target: float = ADAPTIVE_ROUTE_TAIL_FRAC, spearman_target: float = ADAPTIVE_ROUTE_SPEARMAN_TARGET,
        dead_expert_spearman_target: float = ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN,
        dead_expert_consecutive: int = ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE,
    ):
        self.n_experts, self.min_hits = int(n_experts), int(min_hits)
        self.tail_frac_target, self.spearman_target = float(tail_frac_target), float(spearman_target)
        self.dead_expert_spearman_target = float(dead_expert_spearman_target)
        self.dead_expert_consecutive = max(1, int(dead_expert_consecutive))
        self.batches_seen = self.high_stab_streak = 0
        self.prev_weights: dict[int, list[float]] | None = None
        self.last_tail_frac, self.last_mean_spearman, self.stop_reason = 1.0, None, None

    def update(self, route_counts: dict[str, dict[Any, list[int | float]]]) -> tuple[bool, dict[str, Any]]:
        self.batches_seen += 1
        tail_frac = _routing_tail_under_hits_median(route_counts, self.n_experts, min_hits=self.min_hits)
        cur_weights = _routing_usage_weights_by_layer(route_counts, self.n_experts)
        mean_spearman: float | None = None
        if self.prev_weights is not None and cur_weights:
            common = sorted(set(self.prev_weights) & set(cur_weights))
            if common:
                mean_spearman = sum(_spearman_rank_corr(self.prev_weights[li], cur_weights[li]) for li in common) / float(len(common))
        self.prev_weights, self.last_tail_frac, self.last_mean_spearman = cur_weights, tail_frac, mean_spearman
        self.high_stab_streak = (self.high_stab_streak + 1
                                 if (mean_spearman is not None and mean_spearman >= self.dead_expert_spearman_target) else 0)
        tail_ok = tail_frac <= self.tail_frac_target + 1e-12
        rank_ok = self.batches_seen < 2 or (mean_spearman is not None and mean_spearman >= self.spearman_target - 1e-12)
        if tail_ok and rank_ok:
            should_stop, reason = True, "converged"
        elif self.high_stab_streak >= self.dead_expert_consecutive:
            should_stop, reason = True, "ranking_stabilized_dead_experts"
        else:
            should_stop, reason = False, None
        self.stop_reason = reason
        return should_stop, {
            "batches_seen": self.batches_seen, "tail_under_min_frac": tail_frac,
            "mean_spearman": mean_spearman, "high_stab_streak": self.high_stab_streak, "reason": reason,
        }


def _median_pos(vals: list[float]) -> float:
    pos = sorted(v for v in vals if v > 0.0 and math.isfinite(v))
    if not pos:
        return 1.0
    m = len(pos) // 2
    return pos[m] if len(pos) % 2 == 1 else 0.5 * (pos[m - 1] + pos[m])


def _load_calib_tokens_stratified_plan(
    text_dir: Path, max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int = DEFAULT_MAX_TOKENS,
    *, route_rows: int | None = None,
) -> tuple[torch.Tensor, list[str], list[int], torch.Tensor | None, list[str], list[int]]:
    """Load stratified KL token IDs ``[B, S]`` plus strictly disjoint extra routing rows up to ``route_rows``."""
    p = Path(text_dir)
    man: dict | None = None
    if p.is_file():
        tok_path = p
    elif (p / "tokens.pt").is_file():
        tok_path = p / "tokens.pt"
        if (p / "manifest.json").is_file():
            try:
                man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                man = None
    elif (p / "manifest.json").is_file():
        man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        first = next(iter(man.get("files") or {}), None)
        if first is None or not (p / first).is_file():
            raise AutoSensitivityError(f"--text {text_dir}: manifest lists no readable token file")
        tok_path = p / first
    else:
        raise AutoSensitivityError(f"--text {text_dir}: tokens.pt or manifest.json not found")

    ids = torch.load(tok_path, map_location="cpu", weights_only=True)
    if isinstance(ids, dict):
        ids = next((ids[k] for k in ("ids", "input_ids") if ids.get(k) is not None), next(iter(ids.values()), None))
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.numel() == 0:
        raise AutoSensitivityError(f"--text {tok_path}: expected non-empty 2D int token tensor")
    ids = ids.to(torch.int64)
    n_total = int(ids.shape[0])
    n_pool = min(n_total, int(man["base_rows"])) if (isinstance(man, dict) and isinstance(man.get("base_rows"), int) and man["base_rows"] > 0) else n_total
    raw_unb = man.get("row_is_unbroken") if isinstance(man, dict) else None

    all_domains = _extract_row_domains(man, n_pool)
    row_unb = [bool(x) for x in raw_unb[:n_pool]] if (isinstance(raw_unb, list) and len(raw_unb) >= n_pool) else None
    chosen = _stratified_row_indices(all_domains, max_rows=max_rows, is_unbroken=row_unb)
    seq = max(2, int(max_tokens))
    sel_ids, sel_domains = ids[chosen, :seq].contiguous(), [all_domains[i] for i in chosen]

    extra_ids: torch.Tensor | None = None
    extra_domains: list[str] = []
    extra_indices: list[int] = []
    target_route = int(route_rows) if route_rows is not None else len(chosen)
    if target_route > len(chosen):
        kl_set = set(chosen)
        chosen_base_route = _stratified_row_indices(all_domains, max_rows=min(target_route, n_pool), is_unbroken=row_unb)
        if chosen_base_route[: len(chosen)] != chosen:
            raise AutoSensitivityError("internal error: stratified route prefix mismatch against KL row selection")
        extra_base = [i for i in chosen_base_route if i not in kl_set]
        extra_indices.extend(extra_base)
        extra_domains.extend(all_domains[i] for i in extra_base)
        if len(chosen) + len(extra_indices) < target_route and n_total > n_pool:
            rem = target_route - (len(chosen) + len(extra_indices))
            full_domains = _extract_row_domains(man, n_total)
            tail_unb = [bool(x) for x in raw_unb[n_pool:n_total]] if (isinstance(raw_unb, list) and len(raw_unb) >= n_total) else None
            seen_all = kl_set | set(extra_indices)
            for ri in _stratified_row_indices(full_domains[n_pool:n_total], max_rows=rem, is_unbroken=tail_unb):
                abs_i = n_pool + ri
                if abs_i not in seen_all:
                    seen_all.add(abs_i)
                    extra_indices.append(abs_i)
                    extra_domains.append(full_domains[abs_i])
        if len(extra_indices) != len(set(extra_indices)) or not kl_set.isdisjoint(extra_indices):
            raise AutoSensitivityError("internal error: extra routing row indices overlap KL rows or contain duplicates")
        if extra_indices:
            extra_ids = ids[extra_indices, :seq].contiguous()
    return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices


# ---------------------------------------------------------------------------------------------------- stand-ins & KL
def _rht_signs_batched(count: int, dim: int, seed_base: int, seed_stride: int, device: torch.device) -> torch.Tensor:
    rows = [torch.randint(0, 2, (dim,), generator=torch.Generator().manual_seed(int(seed_base + i * seed_stride)),
                          dtype=torch.int8) * 2 - 1 for i in range(count)]
    return torch.stack(rows, dim=0).to(device=device, dtype=torch.float32)


def _rotated_standin_2d(
    W2: torch.Tensor, bits: int, seed: int, *, rot_out: bool = True, chunk_rows: int = 8192,
) -> tuple[torch.Tensor, float, float]:
    """Rotated-basis uniform stand-in quantization on 2D ``[N, K]`` with row chunking."""
    N, K = int(W2.shape[0]), int(W2.shape[1])
    orig_dtype, dev = W2.dtype, W2.device
    qmax = float((1 << (bits - 1)) - 1)
    from fitq.format.hadamard import RHT
    Ui = RHT(K, seed, device=dev) if (K >= 16 and K % 16 == 0) else None
    Uo = RHT(N, seed + 1, 128, device=dev) if (bool(rot_out) and N >= 16 and N % 16 == 0) else None
    b_out = int(Uo.b) if Uo is not None else 1
    step = max(b_out, (int(chunk_rows) // b_out) * b_out) if Uo is not None else max(1, int(chunk_rows))
    err_acc = torch.zeros((), dtype=torch.float64, device=dev)
    norm_acc = torch.zeros((), dtype=torch.float64, device=dev)
    out = torch.empty_like(W2)
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        Wf = W2[r0:r1].float()
        Wr_in = Ui.fwd(Wf) if Ui is not None else Wf
        Uo_c = None if Uo is None else (Uo if (r0 == 0 and r1 == N) else RHT.from_signs(Uo.signs[r0:r1] < 0, b_out, device=dev))
        Wr = Uo_c.fwd(Wr_in.T).T if Uo_c is not None else Wr_in
        scale = (Wr.abs().amax(dim=-1, keepdim=True) / qmax).half().float().clamp_min(1e-30)
        Qr = (Wr / scale).round().clamp(-qmax, qmax) * scale
        Q_in = Uo_c.inv(Qr.T).T if Uo_c is not None else Qr
        Q = Ui.inv(Q_in) if Ui is not None else Q_in
        norm_acc += Wf.pow(2).sum(dtype=torch.float64)
        err_acc += (Q - Wf).pow(2).sum(dtype=torch.float64)
        out[r0:r1] = Q.to(orig_dtype)
        del Wf, Wr_in, Wr, scale, Qr, Q_in, Q
    return out, float(err_acc.item()), float(norm_acc.item())


def _rotated_standin_3d(
    W3: torch.Tensor, bits: int, seed: int, *, rot_out: bool = True, expert_batch: int = 32,
    compute_dev: torch.device | None = None,
) -> tuple[torch.Tensor, float, float, list[float]]:
    """Batched 3D MoE rotated-basis stand-in quantization with single-sync per-expert error reduction."""
    E, N, K = int(W3.shape[0]), int(W3.shape[1]), int(W3.shape[2])
    orig_dtype, out_dev = W3.dtype, W3.device
    dev = compute_dev if (compute_dev is not None and compute_dev.type == "cuda") else out_dev
    qmax = float((1 << (bits - 1)) - 1)
    use_rot_in, use_rot_out = (K >= 16 and K % 16 == 0), (bool(rot_out) and N >= 16 and N % 16 == 0)
    from fitq.format.hadamard import hadamard_matrix, pow2_block
    b_in, b_out = (pow2_block(K) if use_rot_in else 1), (pow2_block(N, 128) if use_rot_out else 1)
    H_in = hadamard_matrix(b_in, dev, torch.float32) if use_rot_in else None
    H_out = hadamard_matrix(b_out, dev, torch.float32) if use_rot_out else None
    out = torch.empty_like(W3)
    err_vec = torch.empty(E, dtype=torch.float64, device=dev)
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
        scale = (Wr.abs().amax(dim=-1, keepdim=True) / qmax).half().float().clamp_min(1e-30)
        Qr = (Wr / scale).round().clamp(-qmax, qmax) * scale
        Q_in = (((Qr.transpose(-2, -1).reshape(Be, K, N // b_out, b_out) @ H_out).reshape(Be, K, N) * so[:, None, :])
                .transpose(-2, -1)) if use_rot_out else Qr
        Q = ((Q_in.reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) * si[:, None, :]) if use_rot_in else Q_in
        norm_vec[e0:e1] = Wf.pow(2).sum(dim=(-2, -1), dtype=torch.float64)
        err_vec[e0:e1] = (Q - Wf).pow(2).sum(dim=(-2, -1), dtype=torch.float64)
        out[e0:e1] = Q.to(out_dev, dtype=orig_dtype)
        del Wf, Wr_in, Wr, scale, Qr, Q_in, Q, si, so
    err_list, norm_list = err_vec.cpu().tolist(), norm_vec.cpu().tolist()
    return out, float(sum(err_list)), float(sum(norm_list)), [round(er / max(nr, 1e-30), 10) for er, nr in zip(err_list, norm_list)]


def _rotated_standin_detail(
    W: torch.Tensor, bits: int, seed: int, *, rot_out: bool = True, chunk_rows: int = 8192,
    expert_batch: int = 32, compute_dev: torch.device | None = None,
) -> tuple[torch.Tensor, float, float, list[float] | None]:
    if W.ndim == 3:
        return _rotated_standin_3d(W, bits=bits, seed=seed, rot_out=rot_out, expert_batch=expert_batch, compute_dev=compute_dev)
    if W.ndim == 2:
        q2, err_sq, norm_sq = _rotated_standin_2d(W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows)
        return q2, err_sq, norm_sq, None
    return W.clone(), 0.0, 0.0, None


def _rotated_standin(W: torch.Tensor, bits: int, seed: int, *, rot_out: bool = True, chunk_rows: int = 8192) -> tuple[torch.Tensor, float]:
    q, err_sq, norm_sq, _ = _rotated_standin_detail(W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows)
    return q, ((err_sq / norm_sq) if norm_sq > 0.0 else 0.0)


def _unit_seed(uid: str, base_seed: int) -> int:
    return int(hashlib.sha256(f"{base_seed}:{uid}".encode("utf-8")).hexdigest()[:8], 16)


def _match_unit_params(layer_mod, layer_idx: int, layer_pfx: str, u: automap.AllocUnit, st=None) -> list[torch.nn.Parameter]:
    return resolve_unit_params(layer_mod, layer_idx, layer_pfx, u.keys, u.role, u.uid, st=st, error_cls=AutoSensitivityError)


def _stream_kl_batched(
    arch, h_ref_norm_cpu: torch.Tensor, W_ref_dev: torch.Tensor, targets: list[torch.Tensor],
    dev: torch.device, dtype: torch.dtype, *, mode: str, chunk_tokens: int = DEFAULT_KL_CHUNK_TOKENS,
) -> list[list[float]]:
    """Per-row KL for K perturbed hidden states (``mode='hidden'``) or head weights (``mode='head'``)."""
    K = len(targets)
    if K == 0:
        return []
    B, S = int(h_ref_norm_cpu.shape[0]), int(h_ref_norm_cpu.shape[1])
    step, inv_s = max(1, int(chunk_tokens)), 1.0 / float(max(1, S))
    out: list[list[float]] = [[] for _ in range(K)]
    for r in range(B):
        accs = torch.zeros(K, dtype=torch.float64, device=dev)
        for t0 in range(0, S, step):
            t1 = min(S, t0 + step)
            hr = h_ref_norm_cpu[r : r + 1, t0:t1].to(dev, dtype)
            lp0 = F.log_softmax(arch.logits(hr, W_ref_dev).float(), dim=-1)
            p0 = lp0.exp()
            for k, tgt in enumerate(targets):
                lq = arch.logits(tgt[r : r + 1, t0:t1].to(dev, dtype), W_ref_dev) if mode == "hidden" else arch.logits(hr, tgt)
                lpq = F.log_softmax(lq.float(), dim=-1)
                accs[k] = accs[k] + (p0 * (lp0 - lpq)).sum(dtype=torch.float64)
                del lq, lpq
            del hr, lp0, p0
        for k, kl_sum in enumerate(accs.detach().cpu().tolist()):
            if not math.isfinite(kl_sum):
                raise AutoSensitivityError(f"non-finite KL encountered during auto sensitivity sweep: {kl_sum!r}")
            out[k].append(max(0.0, float(kl_sum) * inv_s))
    return out


# ---------------------------------------------------------------------------------------------------- regimes & curves
def _sublayer_of_role(role: str) -> str:
    return "mlp" if str(role).lower() in ("experts", "shared", "mlp", "mlp_up", "mlp_down") else "attn"


def _sublayer_of_uid(uid: str, role: str | None = None) -> str:
    if role:
        return _sublayer_of_role(role)
    lo = str(uid).lower()
    return "mlp" if any(tok in lo for tok in (".experts", ".mlp", ".shared", ".gate_proj", ".up_proj", ".down_proj", ".w1", ".w2", ".w3")) else "attn"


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


def _layer_regimes(n_layers: int, arch, loop_passes: dict[int, int] | None = None) -> list[str]:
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

    return {l: max(1e-12, _interp_from(l, (by_reg.get(regimes[l], []) if (regimes and l < len(regimes)) else []) or all_xs))
            for l in range(n_layers)}


def _curve_from_probe(kl_probe: float, mse_probe: float | None = None) -> dict[str, float]:
    kl_p = max(0.0, float(kl_probe))
    ref_mse = float(mse_probe) if (mse_probe is not None and mse_probe > 1e-12) else WIDTH_MSE["t5"]
    curve = {w: round(kl_p * (WIDTH_MSE[w] / ref_mse), 10) for w in WIDTH_ORDER}
    run = None
    for w in WIDTH_ORDER:
        run = curve[w] if run is None else min(run, curve[w])
        curve[w] = run
    return curve


def _accumulate_routed_energy_chunk(
    ex_mod: torch.nn.Module, kind: str, orig_w: torch.Tensor, x: torch.Tensor,
    top_k_index: torch.Tensor, top_k_weights: torch.Tensor, chunk_dom_ids: list[int],
    n_experts: int, e_acc: torch.Tensor, c_acc: torch.Tensor | None,
) -> None:
    """Accumulate per-domain per-expert routed perturbation energy ``E_d[||g_e (y_{q,e} - y_{0,e})||^2]``."""
    W_gu_cur, W_dn_cur = getattr(ex_mod, "gate_up_proj", None), getattr(ex_mod, "down_proj", None)
    b_cur = len(chunk_dom_ids)
    if not (b_cur > 0 and isinstance(W_gu_cur, torch.Tensor) and W_gu_cur.ndim == 3
            and isinstance(W_dn_cur, torch.Tensor) and W_dn_cur.ndim == 3):
        return
    dev = x.device
    x_flat = x.reshape(-1, x.shape[-1])
    idx_flat, wts_flat = top_k_index.reshape(-1, top_k_index.shape[-1]), top_k_weights.reshape(-1, top_k_weights.shape[-1])
    T, K = int(idx_flat.shape[0]), int(idx_flat.shape[1])
    if T <= 0 or K <= 0 or T != int(x_flat.shape[0]) or (T % b_cur != 0):
        return
    tok_dom = torch.tensor(chunk_dom_ids, device=dev, dtype=torch.int64).repeat_interleave(T // b_cur)
    flat_e = idx_flat.reshape(-1).long()
    order = torch.argsort(flat_e, stable=True)
    cnt_list = torch.bincount(flat_e, minlength=n_experts).tolist()
    tok_idx, wts = order // K, wts_flat.reshape(-1)[order].float()
    dom_ord = tok_dom[tok_idx]
    W_gu_d, W_dn_d = W_gu_cur.data, W_dn_cur.data
    inter_dim, post_norm = int(W_dn_d.shape[-1]), getattr(ex_mod, "post_expert_norm", None)
    orig_same, gu_same, dn_same = _same_device(orig_w.device, dev), _same_device(W_gu_d.device, dev), _same_device(W_dn_d.device, dev)
    a0 = 0
    for e_i, c in enumerate(cnt_list[:n_experts]):
        if c == 0:
            continue
        t, g, d_vec = tok_idx[a0 : a0 + c], wts[a0 : a0 + c, None], dom_ord[a0 : a0 + c]
        x_e = x_flat[t]
        w_gu_e = W_gu_d[e_i] if gu_same else W_gu_d[e_i].to(dev)
        w_dn_e = W_dn_d[e_i] if dn_same else W_dn_d[e_i].to(dev)
        if kind == "gate_up":
            w0_gu = orig_w[e_i] if orig_same else orig_w[e_i].to(dev, W_gu_d.dtype)
            h0, hq = _apply_expert_gate(ex_mod, F.linear(x_e, w0_gu), inter_dim), _apply_expert_gate(ex_mod, F.linear(x_e, w_gu_e), inter_dim)
            dy = ((post_norm(F.linear(hq, w_dn_e), e_i) - post_norm(F.linear(h0, w_dn_e), e_i)).float() * g
                  if post_norm is not None else F.linear(hq - h0, w_dn_e).float() * g)
        else:
            w0_dn = orig_w[e_i] if orig_same else orig_w[e_i].to(dev, W_dn_d.dtype)
            h0 = _apply_expert_gate(ex_mod, F.linear(x_e, w_gu_e), inter_dim)
            dy = ((post_norm(F.linear(h0, w_dn_e), e_i) - post_norm(F.linear(h0, w0_dn), e_i)).float() * g
                  if post_norm is not None else F.linear(h0, w_dn_e - w0_dn).float() * g)
        e_acc[e_i].scatter_add_(0, d_vec, dy.pow(2).sum(dim=-1, dtype=torch.float64))
        if c_acc is not None:
            c_acc[e_i].scatter_add_(0, d_vec, torch.ones_like(d_vec, dtype=torch.int64))
        a0 += c


# ---------------------------------------------------------------------------------------------------- stores & memo
def _free_mem(dev: torch.device, *, force: bool = False) -> None:
    if not force and dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_vram, total_vram = torch.cuda.mem_get_info(dev)
            if total_vram > 0 and free_vram >= int(total_vram * 0.25):
                return
        except Exception:
            pass
    _runner_free_cuda_mem(dev)


def _save_params(params: list[torch.nn.Parameter], dev: torch.device) -> list[torch.Tensor]:
    if dev.type == "cuda" and sum(int(p.numel()) * int(p.element_size()) for p in params) <= _vram_budget_bytes(dev, reserve_gib=4.0):
        return [p.data.detach().clone() for p in params]
    return [p.data.detach().cpu().clone() for p in params]


def _restore_params(params: list[torch.nn.Parameter], saved: list[torch.Tensor], dev: torch.device) -> None:
    for p, orig in zip(params, saved):
        p.data.copy_(orig if orig.device == p.device else orig.to(p.device))


def _parse_shard(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 0, 1
    parts = str(spec).strip().split("/")
    if len(parts) != 2:
        raise AutoSensitivityError(f"--shard {spec!r}: expected I/N (e.g. 0/2)")
    try:
        idx, total = int(parts[0]), int(parts[1])
    except ValueError:
        raise AutoSensitivityError(f"--shard {spec!r}: shard index and count must be integers") from None
    if total < 1 or not (0 <= idx < total):
        raise AutoSensitivityError(f"--shard {spec!r}: require 0 <= I < N and N >= 1")
    return idx, total


def _group_rows_by_domain(row_domains: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for idx, d in enumerate(row_domains):
        out.setdefault(d, []).append(idx)
    return out


def _fadvise_dontneed(fd: int, off: int = 0, nbytes: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _write_raw_tensor_bin(fp: Path, t_cpu: torch.Tensor) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
    t_c = t_cpu.detach().cpu().contiguous()
    tb = int(t_c.numel()) * int(t_c.element_size())
    row_b = int(t_c[0].numel()) * int(t_c.element_size()) if (t_c.ndim >= 1 and t_c.shape[0] > 0) else tb
    fd = os.open(fp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with memoryview(t_c.view(torch.uint8).numpy()).cast("B") as mv:
            off = 0
            while off < len(mv):
                off += os.write(fd, mv[off:])
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)
    return (fp, tuple(t_c.shape), t_c.dtype, row_b)


def _read_raw_tensor_slice(
    meta: tuple[Path, tuple[int, ...], torch.dtype, int], r0: int, r1: int, *, drop_cache: bool = True,
) -> torch.Tensor:
    fp, shape, dt, row_b = meta
    n_total = int(shape[0]) if shape else 0
    r0_c = max(0, min(n_total, int(r0)))
    r1_c = max(r0_c, min(n_total, int(r1)))
    n_rows = r1_c - r0_c
    if n_rows == 0:
        return torch.empty((0, *shape[1:]), dtype=dt)
    nbytes, off = n_rows * row_b, r0_c * row_b
    fd = os.open(fp, os.O_RDONLY)
    try:
        buf, rem, cur_off = bytearray(), nbytes, off
        while rem > 0:
            chunk = os.pread(fd, rem, cur_off)
            if not chunk:
                raise EOFError(f"{fp}: short read at byte {cur_off}")
            buf.extend(chunk)
            cur_off += len(chunk)
            rem -= len(chunk)
        if drop_cache:
            _fadvise_dontneed(fd, off, nbytes)
    finally:
        os.close(fd)
    return torch.frombuffer(buf, dtype=dt).reshape((n_rows, *shape[1:]))


class _TensorSpillStore:
    """Bounded-VRAM / bounded-RAM CPU / raw-binary disk spill store (shared by history, stream bank, and q-cache)."""

    def __init__(self, spill_dir: Path, mem_cap_bytes: int, *, prefix: str = "h",
                 vram_dev: torch.device | None = None, vram_cap_bytes: int = 0):
        self.spill_dir, self.mem_cap_bytes, self._prefix = Path(spill_dir), max(0, int(mem_cap_bytes)), prefix
        self.vram_dev = vram_dev if (vram_dev is not None and vram_dev.type == "cuda") else None
        self.vram_cap_bytes = max(0, int(vram_cap_bytes)) if self.vram_dev is not None else 0
        self._vram: dict[int, torch.Tensor] = {}
        self._mem: dict[int, torch.Tensor] = {}
        self._disk: dict[int, tuple[Path, tuple[int, ...], torch.dtype, int]] = {}
        self._vram_bytes = self._mem_bytes = self._seq = 0

    def put(self, key: int, t: torch.Tensor, *, first_wins: bool = False, overwrite_file: bool = False) -> None:
        if first_wins and (key in self._vram or key in self._mem or key in self._disk):
            return
        tb = int(t.numel()) * int(t.element_size())
        if not first_wins:
            self.pop(key, keep_disk=overwrite_file)
        if self.vram_dev is not None and _same_device(t.device, self.vram_dev) and (self._vram_bytes + tb <= self.vram_cap_bytes):
            self._vram[key] = t.detach().clone()
            self._vram_bytes += tb
            return
        t_cpu = t.detach().to("cpu", copy=True).contiguous() if (first_wins or t.is_cuda) else t.detach().cpu().contiguous()
        if not (overwrite_file and key in self._disk) and (self._mem_bytes + tb <= self.mem_cap_bytes):
            self._disk.pop(key, None)
            self._mem[key] = t_cpu
            self._mem_bytes += tb
            return
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        fp = self._disk[key][0] if (overwrite_file and key in self._disk) else (self.spill_dir / f"{self._prefix}{self._seq if first_wins else key:03d}.bin")
        self._seq += 1
        self._disk[key] = _write_raw_tensor_bin(fp, t_cpu)
        del t_cpu

    def alloc_slot(self, t: torch.Tensor) -> int:
        k = self._seq
        self._seq += 1
        self.put(k, t)
        return k

    def get_slice(self, key: int, r0: int, r1: int, *, drop_cache: bool = False) -> torch.Tensor:
        return self._mem[key][r0:r1] if key in self._mem else _read_raw_tensor_slice(self._disk[key], r0, r1, drop_cache=drop_cache)

    def get_full(self, key: int, *, drop_cache: bool = False) -> torch.Tensor:
        return self._mem[key] if key in self._mem else self.get_slice(key, 0, int(self._disk[key][1][0]), drop_cache=drop_cache)

    def get(self, key: int, dev: torch.device) -> torch.Tensor | None:
        if key in self._vram:
            t = self._vram[key]
            return t if _same_device(t.device, dev) else t.to(dev)
        if key in self._mem:
            return self._mem[key].to(dev)
        if key in self._disk:
            return self.get_full(key, drop_cache=True).to(dev)
        return None

    def pop(self, key: int, *, keep_disk: bool = False) -> None:
        if key in self._vram:
            old = self._vram.pop(key)
            self._vram_bytes = max(0, self._vram_bytes - int(old.numel()) * int(old.element_size()))
        if key in self._mem:
            old = self._mem.pop(key)
            self._mem_bytes = max(0, self._mem_bytes - int(old.numel()) * int(old.element_size()))
        if not keep_disk and key in self._disk:
            Path(self._disk.pop(key)[0]).unlink(missing_ok=True)

    @property
    def disk_count(self) -> int:
        return len(self._disk)

    def clear(self) -> None:
        self._vram.clear()
        self._mem.clear()
        for meta in self._disk.values():
            Path(meta[0]).unlink(missing_ok=True)
        self._disk.clear()
        self._vram_bytes = self._mem_bytes = 0
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)

    close = clear


class _OverlayHist:
    """Per-stream history view over clean store with mutated overrides."""

    def __init__(self, base: Any, overrides: dict[int, int], slice_fn):
        self.base, self.overrides, self.slice_fn = base, overrides, slice_fn

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        if idx in self.overrides:
            return self.slice_fn(self.overrides[idx], r0, r1)
        return self.base.get_slice(idx, r0, r1) if hasattr(self.base, "get_slice") else self.base[idx][r0:r1]


def _clone_attn_out(obj: Any, keep_on_dev: bool) -> Any:
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone() if keep_on_dev else obj.detach().to("cpu", copy=True)
    if isinstance(obj, tuple):
        vals = [_clone_attn_out(x, keep_on_dev) if (x is None or isinstance(x, torch.Tensor)) else _UNCACHEABLE for x in obj]
        return _UNCACHEABLE if any(v is _UNCACHEABLE for v in vals) else tuple(vals)
    return _UNCACHEABLE


def _attn_out_nbytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    return sum(_attn_out_nbytes(x) for x in obj) if isinstance(obj, tuple) else 0


def _attn_out_to_dev(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone() if _same_device(obj.device, dev) else obj.to(dev)
    return tuple(_attn_out_to_dev(x, dev) for x in obj) if isinstance(obj, tuple) else obj


class _AttnMemo:
    """Bit-exact per-layer attention output memoizer for pure-MLP/expert probes."""

    def __init__(self, layer_mod: torch.nn.Module, dev: torch.device | None = None):
        _find = lambda attrs: next((m for a in attrs if isinstance((m := getattr(layer_mod, a, None)), torch.nn.Module) and any(True for _ in m.parameters())), None)  # noqa: E731
        self.attn_mod, self.mlp_mod = _find(_ATTN_ATTRS), _find(_MLP_ATTRS)
        self.attn_pids = {id(p) for p in self.attn_mod.parameters()} if self.attn_mod is not None else set()
        self.mlp_pids = {id(p) for p in self.mlp_mod.parameters()} if self.mlp_mod is not None else set()
        self.eligible = bool(self.attn_mod is not None and self.mlp_mod is not None and self.attn_mod is not self.mlp_mod
                             and self.attn_pids and self.mlp_pids and self.attn_pids.isdisjoint(self.mlp_pids))
        self._dev = dev if dev is not None else torch.device("cpu")
        self._vram_cap = min(1 << 30, _vram_budget_bytes(self._dev, reserve_gib=4.0)) if self._dev.type == "cuda" else 0
        self._vram_used, self.skip_hits = 0, 0
        self._cache: dict[tuple[int, int], Any] = {}
        self._ready_apps: set[int] = set()
        self._bad_apps: set[int] = set()

    def is_pure_mlp(self, params: list[torch.nn.Parameter]) -> bool:
        return self.eligible and bool(params) and all(id(p) in self.mlp_pids for p in params)

    def has_app(self, app_idx: int) -> bool:
        return self.eligible and (app_idx in self._ready_apps)

    def can_record(self, app_idx: int) -> bool:
        return self.eligible and (app_idx not in self._ready_apps) and (app_idx not in self._bad_apps)

    def record_chunk(self, app_idx: int, chunk_idx: int, fn):
        trace, captured = [], []
        def _ax(_m, _i, o):
            trace.append("ax")
            nb = _attn_out_nbytes(o)
            keep_gpu = self._dev.type == "cuda" and (self._vram_used + nb <= self._vram_cap)
            val = _clone_attn_out(o, keep_on_dev=keep_gpu)
            captured.append((val, nb if (val is not _UNCACHEABLE and keep_gpu) else 0))
        handles = [self.attn_mod.register_forward_pre_hook(lambda _m, _i: trace.append("ae")),
                   self.attn_mod.register_forward_hook(_ax),
                   self.mlp_mod.register_forward_pre_hook(lambda _m, _i: trace.append("me")),
                   self.mlp_mod.register_forward_hook(lambda _m, _i, _o: trace.append("mx"))]
        try:
            out = fn()
        finally:
            for h in handles:
                h.remove()
        if trace == ["ae", "ax", "me", "mx"] and len(captured) == 1 and captured[0][0] is not _UNCACHEABLE:
            self._cache[(app_idx, chunk_idx)], used_nb = captured[0]
            self._vram_used += used_nb
        else:
            self._bad_apps.add(app_idx)
        return out

    def finish_record(self, app_idx: int, n_chunks: int) -> None:
        if app_idx in self._bad_apps:
            for c_i in range(n_chunks):
                popped = self._cache.pop((app_idx, c_i), None)
                if popped is not None and self._dev.type == "cuda" and (
                    (isinstance(popped, torch.Tensor) and popped.is_cuda)
                    or (isinstance(popped, tuple) and any(isinstance(t, torch.Tensor) and t.is_cuda for t in popped))):
                    self._vram_used = max(0, self._vram_used - _attn_out_nbytes(popped))
        elif all((app_idx, c_i) in self._cache for c_i in range(n_chunks)):
            self._ready_apps.add(app_idx)

    def replay_chunk(self, app_idx: int, chunk_idx: int, dev: torch.device, fn):
        cached, orig_fwd, called = self._cache[(app_idx, chunk_idx)], self.attn_mod.forward, [0]
        def _stub(*_args, **_kwargs):
            called[0] += 1
            return _attn_out_to_dev(cached, dev)
        self.attn_mod.forward = _stub
        try:
            out = fn()
        finally:
            self.attn_mod.forward = orig_fwd
        if called[0] == 1:
            self.skip_hits += 1
        return out

    def clear(self) -> None:
        self._cache.clear()
        self._ready_apps.clear()
        self._bad_apps.clear()
        self._vram_used = 0


def _clean_cache_sig(
    model_path: Path, ids: torch.Tensor, domains: list[str], n_layers: int, sched: list[tuple[int, int]],
    dtype: torch.dtype, is_moe: bool, n_experts: int, *, route_rows: int | str | None = None,
) -> dict[str, Any]:
    cfg_p = model_path / "config.json"
    ids_c = ids.detach().cpu().contiguous()
    rr_val: int | str = int(ids_c.shape[0]) if route_rows is None else (str(route_rows) if isinstance(route_rows, str) else int(route_rows))
    return {
        "format": CLEAN_CACHE_FORMAT,
        "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.is_file() else "",
        "ids_sha256": hashlib.sha256(ids_c.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "rows": int(ids_c.shape[0]), "route_rows": rr_val, "seq_len": int(ids_c.shape[1]),
        "domains": list(domains), "n_layers": int(n_layers),
        "schedule": [[int(l), int(p)] for l, p in sched],
        "dtype": str(dtype), "is_moe": bool(is_moe), "n_experts": int(n_experts),
    }


def _write_clean_bin(cache_dir: Path, filename: str, t_cpu: torch.Tensor) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst, tmp = cache_dir / filename, cache_dir / f".{filename}.tmp.{os.getpid()}"
    meta = _write_raw_tensor_bin(tmp, t_cpu)
    os.replace(tmp, dst)
    return {"file": filename, "shape": [int(x) for x in meta[1]], "dtype": str(meta[2]),
            "row_bytes": int(meta[3]), "nbytes": int(dst.stat().st_size)}


class _ReadOnlyCleanStore:
    """Verified read-only view of a shared clean-pass activation cache across shards."""

    def __init__(self, cache_dir: Path, want_sig: dict[str, Any]):
        self.cache_dir, meta_p = Path(cache_dir), Path(cache_dir) / "clean_meta.json"
        if not meta_p.is_file():
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: missing clean_meta.json")
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: unreadable clean_meta.json: {e}") from None
        have_sig = meta.get("signature")
        if have_sig != want_sig:
            diffs = [f"{k}: {have_sig.get(k) if isinstance(have_sig, dict) else None!r} != {want_sig[k]!r}"
                     for k in want_sig if not isinstance(have_sig, dict) or have_sig.get(k) != want_sig[k]]
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: signature mismatch ({'; '.join(diffs[:4])})")
        entries = meta.get("entries") or {}
        self._disk = {idx: self._parse_entry(entries.get(str(idx)), f"entry {idx}") for idx in range(len(want_sig["schedule"]) + 1)}
        self._final_norm = self._parse_entry(meta.get("final_norm"), "final_norm entry")
        self.route_counts: dict[str, dict[str, list[int]]] | None = meta.get("route_counts")
        self.route_rows_used: int | None = int(meta["route_rows_used"]) if meta.get("route_rows_used") is not None else None

    def _parse_entry(self, ent: Any, label: str) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
        if not isinstance(ent, dict):
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: missing {label}")
        fp = self.cache_dir / str(ent["file"])
        if not fp.is_file():
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: missing file {fp.name}")
        if fp.stat().st_size != int(ent["nbytes"]):
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: {fp.name} size {fp.stat().st_size} != expected {ent['nbytes']}")
        dt = _DTYPE_BY_STR.get(str(ent["dtype"]))
        if dt is None:
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: unsupported dtype {ent['dtype']!r}")
        return (fp, tuple(int(x) for x in ent["shape"]), dt, int(ent["row_bytes"]))

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        return _read_raw_tensor_slice(self._disk[idx], r0, r1, drop_cache=False)

    def get_full(self, idx: int) -> torch.Tensor:
        return self.get_slice(idx, 0, int(self._disk[idx][1][0]))

    def get_final_norm(self) -> torch.Tensor:
        return _read_raw_tensor_slice(self._final_norm, 0, int(self._final_norm[1][0]), drop_cache=False)

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------------- sharding & assembly
def _assign_shard_work(
    n_layers: int, units: list[automap.AllocUnit], anchor_layers: set[int], direct_layers: set[int],
    shard_idx: int, num_shards: int, *, schedule: list[tuple[int, int]] | None = None, return_head_shard: bool = False,
):
    """Balance layer isolation, LPT anchor propagation, L0/L1 direct checks, and lm_head across shards."""
    my_layers = [l for l in range(n_layers) if (l % num_shards) == shard_idx]
    if schedule:
        n_apps, first_app = len(schedule), {}
        for ai, (li, _p) in enumerate(schedule):
            first_app.setdefault(li, ai)
    else:
        n_apps, first_app = max(1, int(n_layers)), {l: l for l in range(n_layers)}

    anc_loads, anc_counts = [0] * num_shards, [0] * num_shards
    anc_by_shard: list[set[int]] = [set() for _ in range(num_shards)]
    for l in sorted(anchor_layers, key=lambda l: (-(n_apps - first_app.get(l, l)), l)):
        dst = min(range(num_shards), key=lambda s: (anc_loads[s], anc_counts[s], s))
        anc_by_shard[dst].add(l)
        anc_loads[dst] += max(1, n_apps - first_app.get(l, l))
        anc_counts[dst] += 1

    by_l: dict[int, list[automap.AllocUnit]] = {}
    for u in units:
        by_l.setdefault(u.layer, []).append(u)
    total_loads, my_direct = list(anc_loads), set()
    for i, (uid, l) in enumerate((u.uid, l) for l in sorted(direct_layers) for u in by_l.get(l, [])):
        dst = i % num_shards
        total_loads[dst] += max(1, n_apps - first_app.get(l, l))
        if dst == shard_idx:
            my_direct.add(uid)
    if return_head_shard:
        return my_layers, anc_by_shard[shard_idx], my_direct, min(range(num_shards), key=lambda s: (total_loads[s], s))
    return my_layers, anc_by_shard[shard_idx], my_direct


def _sorted_width_keys(keys) -> list[str]:
    return sorted(keys, key=lambda k: (_WIDTH_SORT_ORDER.get(str(k), 99.0), str(k)))


def _combine_domain_curves(
    domain_curves: dict[str, dict[str, dict[str, float]]], all_uids: list[str], *, max_weight: float = 0.7,
) -> dict[str, dict[str, float]]:
    """Combine median-normalized per-domain curves via ``max_weight*max + (1-max_weight)*mean``."""
    if not (0.0 <= max_weight <= 1.0):
        raise ValueError(f"max_weight must be in [0, 1], got {max_weight}")
    doms = sorted(domain_curves.keys())
    if not doms:
        return {}
    if len(doms) == 1:
        return {uid: {w: domain_curves[doms[0]][uid][w] for w in _sorted_width_keys(domain_curves[doms[0]][uid])}
                for uid in all_uids if uid in domain_curves[doms[0]]}
    dom_scales = {d: _median_pos([float(c.get("4", c.get("t6", 0.0))) for uid, c in domain_curves[d].items() if uid != "head"]) for d in doms}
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


def _assemble_sensitivity_doc(
    *, model_path: str, rows: int, seq_len: int, seed: int, n_layers: int, domains: list[str],
    units_meta: list[dict], unit_iso_sq_by_domain: dict[str, dict[str, list[float]]],
    layer_iso_sq_by_domain: dict[str, dict[int, float]], layer_map_kl_by_domain: dict[str, dict[int, float]],
    direct_unit_kl_by_domain: dict[str, dict[str, float]], layer_regimes: list[str] | None,
    head_curve_by_domain: dict[str, dict[str, float]] | None, route_counts: dict[str, dict[str, list[int]]] | None,
    expert_errors: dict[str, list[float]] | None,
    sublayer_map_kl_by_domain: dict[str, dict[str, dict[int, float]]] | None = None,
    route_rows: int | None = None, routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None = None,
) -> dict:
    """Assemble the final ``fitq-sensitivity/1`` document from anchor maps, iso^2, and direct L0/L1 KL."""
    domain_curves: dict[str, dict[str, dict[str, float]]] = {}
    layer_gains_by_domain: dict[str, dict[int, float]] = {}
    all_uids = [u["uid"] for u in units_meta] + (["head"] if head_curve_by_domain else [])
    has_sublayer_maps = bool(sublayer_map_kl_by_domain and any(
        bool((sublayer_map_kl_by_domain.get(d) or {}).get(sb)) for d in domains for sb in ("attn", "mlp")))

    for d in domains:
        d_map_kl = layer_map_kl_by_domain.get(d, {})
        interp_kl = _interp_map_kl_by_regime(d_map_kl, n_layers, regimes=layer_regimes)
        d_sub_raw = (sublayer_map_kl_by_domain.get(d) or {}) if sublayer_map_kl_by_domain else {}
        interp_sub_kl = {sb: _interp_map_kl_by_regime(d_sub_raw[sb], n_layers, regimes=layer_regimes)
                         for sb in ("attn", "mlp") if d_sub_raw.get(sb)}
        d_l_iso = layer_iso_sq_by_domain.get(d, {})
        lg = {l: max((interp_kl[l] / float(d_l_iso.get(l, 0.0))) if float(d_l_iso.get(l, 0.0)) > 1e-18 else interp_kl[l], 1e-9)
              for l in range(n_layers)}
        layer_gains_by_domain[d] = lg

        d_iso = unit_iso_sq_by_domain.get(d, {})
        sub_iso_sum: dict[tuple[int, str], float] = {}
        for um in units_meta:
            key = (int(um["layer"]), _sublayer_of_uid(um["uid"], um.get("role")))
            sub_iso_sum[key] = sub_iso_sum.get(key, 0.0) + max(0.0, float((d_iso.get(um["uid"]) or [0.0])[0]))

        d_direct = {k: max(0.0, float(v)) for k, v in direct_unit_kl_by_domain.get(d, {}).items()}
        if d_direct:
            dir_groups: dict[tuple[int, str | None], list[str]] = {}
            for um in units_meta:
                uid = um["uid"]
                if uid not in d_direct:
                    continue
                l, sb = int(um["layer"]), _sublayer_of_uid(uid, um.get("role"))
                if (d_sub_raw.get(sb) or {}).get(l) is not None:
                    dir_groups.setdefault((l, sb), []).append(uid)
                elif d_map_kl.get(l) is not None:
                    dir_groups.setdefault((l, None), []).append(uid)
            for (l, sb), grp_uids in dir_groups.items():
                ref_kl = float(d_sub_raw[sb][l]) if sb is not None else float(d_map_kl[l])
                sum_dir = sum(d_direct[u] for u in grp_uids)
                if ref_kl > 0.0 and sum_dir > ref_kl:
                    sc = ref_kl / sum_dir
                    for u in grp_uids:
                        d_direct[u] *= sc

        dc: dict[str, dict[str, float]] = {}
        for um in units_meta:
            uid, layer, sb = um["uid"], int(um["layer"]), _sublayer_of_uid(um["uid"], um.get("role"))
            iso_sq, rel_mse = d_iso.get(uid, [0.0, WIDTH_MSE["t5"]])
            if uid in d_direct:
                kl_probe = float(d_direct[uid])
            elif sb in interp_sub_kl and sub_iso_sum.get((layer, sb), 0.0) > 1e-18:
                kl_probe = float(interp_sub_kl[sb][layer]) * (max(0.0, float(iso_sq)) / sub_iso_sum[(layer, sb)])
            else:
                kl_probe = lg.get(layer, 1.0) * float(iso_sq)
            dc[uid] = _curve_from_probe(kl_probe, mse_probe=float(rel_mse))
        if head_curve_by_domain and d in head_curve_by_domain:
            dc["head"] = {w: head_curve_by_domain[d][w] for w in _sorted_width_keys(head_curve_by_domain[d])}
        domain_curves[d] = dc

    doc: dict[str, Any] = {
        "format": SENSITIVITY_FORMAT, "model": str(model_path),
        "method": "rotated_standin_kl_fp32_submapinterp" if has_sublayer_maps else "rotated_standin_kl_fp32_mapinterp",
        "probe_bits": TRUNK_PROBE_BITS, "rows": int(rows), "seq_len": int(seq_len), "seed": int(seed),
        "domains": list(domains),
        "layer_gains": {str(l): round(sum(layer_gains_by_domain[d].get(l, 1.0) for d in domains) / float(max(1, len(domains))), 10)
                        for l in range(n_layers)},
        "units": _combine_domain_curves(domain_curves, all_uids),
    }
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
    return doc


def _write_sensitivity_json(out_dir: Path | str, doc: dict, filename: str = "sensitivity.json") -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dst = out_path / filename
    atomic_write_json(dst, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(dst), "document": doc}


def merge_shards(shard_inputs: list[Path | str], out_dir: Path | str) -> dict:
    """Deterministically merge ``N`` shard files/dirs from ``--shard I/N`` into ``out_dir/sensitivity.json``."""
    shard_files: list[Path] = []
    for item in shard_inputs:
        p = Path(item)
        if p.is_file():
            shard_files.append(p)
        elif p.is_dir():
            found = sorted(p.glob("shard_*_of_*.json"))
            if not found:
                raise AutoSensitivityError(f"--merge {p}: no shard_*_of_*.json files found")
            shard_files.extend(found)
        else:
            raise AutoSensitivityError(f"--merge {p}: file or directory not found")
    if not shard_files:
        raise AutoSensitivityError("--merge: no shard files supplied")
    shards = [json.loads(fp.read_text(encoding="utf-8")) for fp in shard_files]
    for fp, s in zip(shard_files, shards):
        if s.get("format") != SHARD_FORMAT:
            raise AutoSensitivityError(f"--merge {fp}: unexpected format {s.get('format')!r} (expected {SHARD_FORMAT!r})")
    num_shards = int(shards[0]["num_shards"])
    if sorted(int(s["shard"]) for s in shards) != list(range(num_shards)):
        raise AutoSensitivityError(f"--merge: expected shard indices 0..{num_shards - 1}, got {sorted(int(s['shard']) for s in shards)}")
    ref = shards[0]
    for s in shards[1:]:
        for k in ("model", "rows", "seq_len", "seed", "n_layers", "domains"):
            if s.get(k) != ref.get(k):
                raise AutoSensitivityError(f"--merge: shard mismatch on {k!r}: {s.get(k)!r} != {ref.get(k)!r}")
        if "route_rows" in ref and "route_rows" in s and s.get("route_rows") != ref.get("route_rows"):
            raise AutoSensitivityError(f"--merge: shard mismatch on 'route_rows': {s.get('route_rows')!r} != {ref.get('route_rows')!r}")

    domains = list(ref["domains"])
    unit_iso_sq, direct_unit_kl = {d: {} for d in domains}, {d: {} for d in domains}
    layer_iso_sq: dict[str, dict[int, float]] = {d: {} for d in domains}
    layer_map_kl: dict[str, dict[int, float]] = {d: {} for d in domains}
    sublayer_map_kl: dict[str, dict[str, dict[int, float]]] = {d: {"attn": {}, "mlp": {}} for d in domains}
    head_curve = route_counts = None
    expert_errors: dict[str, list[float]] = {}
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = {sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")}
    for s in sorted(shards, key=lambda d: int(d["shard"])):
        for d in domains:
            unit_iso_sq[d].update(s.get("unit_iso_sq_by_domain", {}).get(d, {}))
            layer_iso_sq[d].update({int(lk): float(iv) for lk, iv in s.get("layer_iso_sq_by_domain", {}).get(d, {}).items()})
            layer_map_kl[d].update({int(lk): float(kv) for lk, kv in s.get("layer_map_kl_by_domain", {}).get(d, {}).items()})
            for sb in ("attn", "mlp"):
                sublayer_map_kl[d][sb].update({int(lk): float(kv) for lk, kv in ((s.get("sublayer_map_kl_by_domain") or {}).get(d) or {}).get(sb, {}).items()})
            direct_unit_kl[d].update(s.get("direct_unit_kl_by_domain", {}).get(d, {}))
        head_curve = s["head_curve_by_domain"] if s.get("head_curve_by_domain") else head_curve
        route_counts = s["route_counts"] if (s.get("route_counts") and route_counts is None) else route_counts
        expert_errors.update(s.get("expert_errors") or {})
        if isinstance(s.get("routed_energy"), dict):
            for sec in ("gate_up", "down", "counts"):
                for d in domains:
                    routed_energy[sec][d].update({str(lk): vec for lk, vec in ((s["routed_energy"].get(sec) or {}).get(d) or {}).items()})
    if route_counts:
        _check_cold_expert_coverage(route_counts, n_layers=int(ref["n_layers"]))
    has_sub = any(bool(sublayer_map_kl[d][sb]) for d in domains for sb in ("attn", "mlp"))
    has_re = any(bool(routed_energy[sec][d]) for sec in ("gate_up", "down") for d in domains)
    return _write_sensitivity_json(out_dir, _assemble_sensitivity_doc(
        model_path=ref["model"], rows=int(ref["rows"]), seq_len=int(ref["seq_len"]), seed=int(ref["seed"]),
        n_layers=int(ref["n_layers"]), domains=domains, units_meta=ref["units_meta"],
        unit_iso_sq_by_domain=unit_iso_sq, layer_iso_sq_by_domain=layer_iso_sq, layer_map_kl_by_domain=layer_map_kl,
        direct_unit_kl_by_domain=direct_unit_kl, layer_regimes=ref.get("layer_regimes"),
        head_curve_by_domain=head_curve, route_counts=route_counts,
        expert_errors=expert_errors or None, sublayer_map_kl_by_domain=sublayer_map_kl if has_sub else None,
        route_rows=ref.get("route_rows"), routed_energy=routed_energy if has_re else None,
    ))


# ---------------------------------------------------------------------------------------------------- main sweep
def _order_probe_units(
    units_to_probe: list[automap.AllocUnit], matched_by_uid: dict[str, list[torch.nn.Parameter]],
    need_iso: bool, need_whole: bool, allow_keep_last: bool = True,
) -> tuple[list[automap.AllocUnit], bool]:
    """Place the largest disjoint unit last when a whole-layer probe follows so it stays quantized in-place."""
    if not (allow_keep_last and need_iso and need_whole and units_to_probe):
        return list(units_to_probe), False
    seen: set[int] = set()
    for u in units_to_probe:
        for p in matched_by_uid[u.uid]:
            if id(p) in seen:
                return list(units_to_probe), False
            seen.add(id(p))
    best_i = max(range(len(units_to_probe)),
                 key=lambda i: sum(int(p.numel()) * int(p.element_size()) for p in matched_by_uid[units_to_probe[i].uid]))
    return [u for i, u in enumerate(units_to_probe) if i != best_i] + [units_to_probe[best_i]], True


@torch.no_grad()
def run_auto_sensitivity(
    model_dir: Path | str, text_dir: Path | str, out_dir: Path | str, *,
    device: str = "cuda", model_settings: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int = DEFAULT_MAX_TOKENS,
    route_rows: int | str | None = "auto", seed: int = 0, shard: str | None = None,
    clean_cache_dir: Path | str | None = None, clean_only: bool = False,
    offload_experts: str = "auto", offload_expert_chunk: int | None = None,
) -> dict:
    """Run deterministic FP32+TF32 multi-domain sensitivity sweep and write ``sensitivity.json`` (or shard)."""
    model_path, text_path, out_path = Path(model_dir), Path(text_dir), Path(out_dir)
    cache_path = Path(clean_cache_dir) if clean_cache_dir is not None else None
    shard_idx, num_shards = _parse_shard(shard)

    info = automap.inspect_model(model_path, model_settings=model_settings)
    units: list[automap.AllocUnit] = list(info["units"])
    lm_head_unit: automap.AllocUnit | None = info["lm_head_unit"]
    n_layers, is_moe = int(info["n_layers"]), bool(info["is_moe"])
    n_experts, top_k = int(info.get("n_experts") or 0), int(info.get("topk") or 0)
    loop_passes, st = dict(info.get("loop_passes") or {}), info.get("settings")

    is_adaptive_route = bool(is_moe and n_experts > 0 and _is_auto_route_rows(route_rows))
    resolved_route_rows = _resolve_route_rows(route_rows, base_rows=int(max_rows), n_experts=(n_experts if is_moe else 0), top_k=top_k)
    route_ceiling = auto_route_rows_ceiling(n_experts, top_k, base_rows=int(max_rows)) if is_adaptive_route else resolved_route_rows
    ids, row_domains, _kl_idxs, all_extra_ids, all_extra_domains, _extra_idxs = _load_calib_tokens_stratified_plan(
        text_path, max_rows=max_rows, max_tokens=max_tokens, route_rows=(route_ceiling if (is_moe and n_experts > 0) else None),
    )
    B, S = int(ids.shape[0]), int(ids.shape[1])
    init_extra_n = min(len(all_extra_domains), max(0, resolved_route_rows - B)) if all_extra_ids is not None else 0
    extra_route_ids = all_extra_ids[:init_extra_n] if (all_extra_ids is not None and init_extra_n > 0) else None
    extra_route_domains = all_extra_domains[:init_extra_n] if init_extra_n > 0 else []
    adapt_extra_ids = (all_extra_ids[init_extra_n:] if (is_adaptive_route and all_extra_ids is not None and len(all_extra_domains) > init_extra_n) else None)
    adapt_extra_domains = all_extra_domains[init_extra_n:] if adapt_extra_ids is not None else []
    del all_extra_ids
    eff_route_rows = B + init_extra_n
    sig_route_rows: int | str = f"auto:{route_ceiling}" if is_adaptive_route else eff_route_rows
    dom_rows = _group_rows_by_domain(row_domains)
    domains = sorted(dom_rows.keys())

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float32
    from fitq.convert.runtime.compat import restore_fp32_state, set_tf32_fp32
    prev_fp32_state = set_tf32_fp32() if dev.type == "cuda" else None

    from fitq.convert.arch import load_arch
    arch = own_read_pool = prefetcher = spill_dir = hist_dir = hist_store = None
    try:
        arch = load_arch(str(model_path), str(dev), dtype, settings=model_settings,
                         offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk)
        if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
            own_read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sens-ck-read")
            arch.read_pool = own_read_pool
        sched_info = arch_schedule_info(arch, n_layers=n_layers)
        sched, is_looped, has_history, apps_of = sched_info.sched, sched_info.is_looped, sched_info.has_history, sched_info.apps_of
        raw_cache_cap = min(4 << 30, max(1 << 30, (8 << 30) // max(1, num_shards))) if is_looped else 0
        prefetcher = _LayerPrefetcher(
            arch, dev=dev, raw_cache_cap_bytes=raw_cache_cap,
            priority_layers={l for l, apps in apps_of.items() if len(apps) > 1},
            vram_reserve_gib=_looped_vram_reserve_gib(dev) if is_looped else 18.0,
        )
        tok_target = (16384 if (fb := _vram_budget_bytes(dev, reserve_gib=4.0)) >= (32 << 30) else (8192 if fb >= (16 << 30) else 4096)) if dev.type == "cuda" else 4096
        row_bs = max(1, min(B, tok_target // max(1, S)))

        if clean_only and cache_path is None:
            raise AutoSensitivityError("--clean-only requires --clean-cache DIR")
        clean_sig = _clean_cache_sig(model_path, ids, domains, n_layers, sched, dtype, is_moe, n_experts, route_rows=sig_route_rows)
        clean_reader: _ReadOnlyCleanStore | None = None
        write_clean_cache = False
        if cache_path is not None:
            if (cache_path / "clean_meta.json").is_file():
                clean_reader = _ReadOnlyCleanStore(cache_path, clean_sig)
                if clean_reader.route_rows_used is not None:
                    eff_route_rows = int(clean_reader.route_rows_used)
                if clean_only:
                    return {"path": str(cache_path / "clean_meta.json"), "clean_only": True}
            else:
                write_clean_cache = True

        need_clean_routes = is_moe and n_experts > 0 and (shard_idx == 0 or write_clean_cache)
        route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains} if need_clean_routes else {}
        if not need_clean_routes or clean_reader is not None:
            extra_route_ids = adapt_extra_ids = None
            extra_route_domains, adapt_extra_domains = [], []
        expert_errors: dict[str, list[float]] = {}
        dom_to_idx, n_doms = {d: i for i, d in enumerate(domains)}, len(domains)
        routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = {sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")}
        re_counts_done_layers: set[int] = set()

        def _ple_ctx(layers_seq, *tok_ids_list: torch.Tensor):
            return _runner_ple_ctx(arch, layers_seq, *(tok_ids_list if tok_ids_list else (ids,)))

        def _pack_input_chunk(hist_map, app_idx: int, r0: int, r1: int) -> torch.Tensor:
            def _sl(idx: int) -> torch.Tensor:
                return hist_map.get_slice(idx, r0, r1) if hasattr(hist_map, "get_slice") else hist_map[idx][r0:r1]
            if has_history:
                need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                return arch.history_pack(app_idx, {j: _sl(j).to(dev, dtype) for j in need})
            return _sl(app_idx).to(dev, dtype)

        def _run_layer_batched(
            layer_mod, l: int, hist_map: Any, app_idx: int, record_routes: bool = False,
            attn_memo: _AttnMemo | None = None, attn_mode: str = "off", *,
            tok_ids: torch.Tensor | None = None, tok_domains: list[str] | None = None,
            routed_energy_ctx: dict[str, Any] | None = None,
        ) -> torch.Tensor:
            cur_ids, cur_doms = (ids if tok_ids is None else tok_ids), (row_domains if tok_domains is None else tok_domains)
            cur_B, out_chunks, hook_handles, n_chunks = int(cur_ids.shape[0]), [], [], 0
            rtap = RoutingTap(arch, layer_mod) if (record_routes and is_moe and n_experts > 0) else None
            re_chunk_dom_ids: list[int] = []
            if routed_energy_ctx is not None:
                def _pre_re(_mod, args, kwargs):
                    xh, ti, tw = _extract_experts_inputs(args, kwargs)
                    if xh is not None and ti is not None and tw is not None:
                        _accumulate_routed_energy_chunk(
                            routed_energy_ctx["ex_mod"], routed_energy_ctx["kind"], routed_energy_ctx["orig_w"],
                            xh, ti, tw, re_chunk_dom_ids, n_experts, routed_energy_ctx["e_acc"], routed_energy_ctx["c_acc"],
                        )
                hook_handles.append(routed_energy_ctx["ex_mod"].register_forward_pre_hook(_pre_re, with_kwargs=True))
            try:
                for c_idx, r0 in enumerate(range(0, cur_B, row_bs)):
                    n_chunks += 1
                    r1 = min(cur_B, r0 + row_bs)
                    xb, idsb = _pack_input_chunk(hist_map, app_idx, r0, r1), cur_ids[r0:r1]
                    if rtap is not None:
                        rtap.reset_chunk()
                    if routed_energy_ctx is not None:
                        re_chunk_dom_ids[:] = [dom_to_idx[cur_doms[i]] for i in range(r0, r1)]
                    fn_run = lambda: _run_app(arch, layer_mod, l, xb, idsb, app_idx, is_looped)  # noqa: E731
                    if attn_memo is not None and attn_mode == "record" and attn_memo.can_record(app_idx):
                        yb = attn_memo.record_chunk(app_idx, c_idx, fn_run)
                    elif attn_memo is not None and attn_mode == "replay" and attn_memo.has_app(app_idx):
                        yb = attn_memo.replay_chunk(app_idx, c_idx, dev, fn_run)
                    else:
                        yb = fn_run()
                    out_chunks.append((arch.history_out(yb) if has_history else yb).detach().cpu())
                    if rtap is not None and need_clean_routes:
                        rtap.accumulate(route_counts, l, cur_doms[r0:r1], n_experts)
                    del xb, yb
                if attn_memo is not None and attn_mode == "record":
                    attn_memo.finish_record(app_idx, n_chunks)
            finally:
                if rtap is not None:
                    rtap.remove()
                for hh in hook_handles:
                    hh.remove()
            return torch.cat(out_chunks, dim=0)

        def _compute_last_use(n_steps: int) -> dict[int, int]:
            if not has_history:
                return {a_i: a_i for a_i in range(n_steps)}
            lu: dict[int, int] = {}
            for a_i in range(n_steps):
                for js in arch.history_refs(a_i).values():
                    for j in js:
                        lu[int(j)] = max(lu.get(int(j), -1), a_i)
            return lu

        def _run_extra_routing_pass(ex_ids: torch.Tensor, ex_domains: list[str]) -> None:
            ex_B = int(ex_ids.shape[0])
            if ex_B <= 0 or not need_clean_routes:
                return
            ex_last_use = _compute_last_use(len(sched))
            for c0 in range(0, ex_B, row_bs):
                c1 = min(ex_B, c0 + row_bs)
                sub_ids, sub_doms = ex_ids[c0:c1], ex_domains[c0:c1]
                eb = arch.embed(sub_ids)
                chunk_hist: dict[int, torch.Tensor] = {0: (arch.history_out(eb) if has_history else eb).detach().cpu()}
                del eb
                try:
                    for app_idx, (l, _p) in enumerate(sched):
                        nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                        with _ple_ctx([l], sub_ids):
                            layer_mod = prefetcher.build(l, nxt_l)
                            y_c = _run_layer_batched(layer_mod, l, chunk_hist, app_idx, record_routes=True,
                                                     tok_ids=sub_ids, tok_domains=sub_doms)
                            del layer_mod
                        if ex_last_use.get(app_idx + 1, -1) > app_idx:
                            chunk_hist[app_idx + 1] = y_c
                        del y_c
                        for jk in [k for k in list(chunk_hist) if ex_last_use.get(k, -1) <= app_idx]:
                            chunk_hist.pop(jk, None)
                        _free_mem(dev)
                finally:
                    chunk_hist.clear()

        def _run_adaptive_routing_batches() -> None:
            nonlocal eff_route_rows
            if not (is_adaptive_route and need_clean_routes):
                return
            stopper = _AdaptiveRoutingStopper(n_experts=n_experts)
            should_stop, st_info = stopper.update(route_counts)
            if should_stop or adapt_extra_ids is None or int(adapt_extra_ids.shape[0]) <= 0:
                return
            n_pool, cursor, batch_sz = int(adapt_extra_ids.shape[0]), 0, max(1, ADAPTIVE_ROUTE_BATCH_ROWS)
            while not should_stop and cursor < n_pool:
                c1 = min(n_pool, cursor + batch_sz)
                _run_extra_routing_pass(adapt_extra_ids[cursor:c1], adapt_extra_domains[cursor:c1])
                eff_route_rows += (c1 - cursor)
                cursor = c1
                should_stop, st_info = stopper.update(route_counts)
            sp_str = f"{st_info['mean_spearman']:.4f}" if st_info["mean_spearman"] is not None else "n/a"
            print(f"[fitq auto_sensitivity] adaptive routing stopped ({st_info['reason'] or 'ceiling_or_pool_reached'}): "
                  f"{eff_route_rows} rows, tail<10={st_info['tail_under_min_frac']:.1%}, spearman={sp_str}",
                  file=sys.stderr, flush=True)

        def _final_norm_from_hist(hist_map: Any) -> torch.Tensor:
            return torch.cat([arch.final(_pack_input_chunk(hist_map, len(sched), r0, min(B, r0 + row_bs))).detach().cpu()
                              for r0 in range(0, B, row_bs)], dim=0)

        regimes = _layer_regimes(n_layers, arch, loop_passes=loop_passes)
        anchor_layers = _select_anchor_layers(n_layers, loop_passes=loop_passes, regimes=regimes)
        by_layer: dict[int, list[automap.AllocUnit]] = {}
        for u in units:
            by_layer.setdefault(u.layer, []).append(u)
        my_layers, my_anchor_layers, my_direct_uids, head_shard = _assign_shard_work(
            n_layers, units, anchor_layers, {0, 1}, shard_idx, num_shards, schedule=sched, return_head_shard=True,
        )
        my_layers_set = set(my_layers)

        unit_iso_sq_by_domain: dict[str, dict[str, list[float]]] = {d: {} for d in domains}
        layer_iso_sq_by_domain: dict[str, dict[int, float]] = {d: {} for d in domains}
        layer_map_kl_by_domain: dict[str, dict[int, float]] = {d: {} for d in domains}
        sublayer_map_kl_by_domain: dict[str, dict[str, dict[int, float]]] = {d: {"attn": {}, "mlp": {}} for d in domains}
        direct_unit_kl_by_domain: dict[str, dict[str, float]] = {d: {} for d in domains}

        spill_dir, hist_dir = out_path / f".sens_spill_s{shard_idx}", out_path / f".sens_hist_s{shard_idx}"
        raw_env_cap = os.environ.get("FITQ_SENS_STREAM_RAM_CAP_BYTES")
        if raw_env_cap is not None and raw_env_cap.strip() != "":
            try:
                stream_ram_cap_bytes = max(0, int(raw_env_cap.strip()))
            except ValueError as e:
                raise AutoSensitivityError(f"invalid FITQ_SENS_STREAM_RAM_CAP_BYTES={raw_env_cap!r}: expected non-negative integer bytes") from e
        else:
            stream_ram_cap_bytes = min(16 << 30, max(1 << 30, int(_available_host_ram_bytes() * 0.30) // max(1, num_shards)))
        hist_ram_cap_bytes = max(2 << 30, (8 << 30) // max(1, num_shards))
        q_cache_cap_bytes = max(2 << 30, (16 << 30) // max(1, num_shards))
        streams = _TensorSpillStore(spill_dir, stream_ram_cap_bytes, prefix="s")

        def _apply_whole_layer_quant_inplace(
            layer_mod, l: int, layer_pfx: str, layer_units: list[automap.AllocUnit], *,
            q_cache: _TensorSpillStore | None = None, skip_pids: set[int] | None = None,
            matched_by_uid: dict[str, list[torch.nn.Parameter]] | None = None, store_in_qcache: bool = False,
        ) -> None:
            seen_pids: set[int] = set()
            for u in layer_units:
                params = matched_by_uid[u.uid] if (matched_by_uid and u.uid in matched_by_uid) else _match_unit_params(layer_mod, l, layer_pfx, u, st=st)
                u_seed = _unit_seed(u.uid, seed)
                for idx_p, p in enumerate(params):
                    pid = id(p)
                    if pid in seen_pids or (skip_pids is not None and pid in skip_pids):
                        continue
                    seen_pids.add(pid)
                    if q_cache is not None and (cached_q := q_cache.get(pid, p.device)) is not None:
                        p.data.copy_(cached_q)
                        del cached_q
                        continue
                    q_w, _e, _n, _pe = _rotated_standin_detail(p.data, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev)
                    p.data.copy_(q_w)
                    if store_in_qcache and q_cache is not None:
                        q_cache.put(pid, q_w, first_wins=True)
                    del q_w

        def _probe_layer(
            layer_mod, l: int, l_apps: list[int], hist_map: Any, y0_by_app: dict[int, torch.Tensor],
            attn_memo: _AttnMemo | None, *, need_iso: bool, need_direct_here: list[automap.AllocUnit],
            need_anchor_here: bool, emit_stream: Callable,
        ) -> None:
            """Unified per-layer unit/submap/whole-layer perturbation engine (non-looped and looped)."""
            layer_units, layer_pfx = by_layer.get(l, []), arch.layer_prefix(l)
            need_whole = bool(need_iso or need_anchor_here)
            units_to_probe = layer_units if need_iso else need_direct_here
            attn_sub_units = [u for u in layer_units if _sublayer_of_role(u.role) == "attn"]
            mlp_sub_units = [u for u in layer_units if _sublayer_of_role(u.role) == "mlp"]
            need_submap = bool(need_anchor_here and attn_sub_units and mlp_sub_units)
            matched_by_uid = {u.uid: _match_unit_params(layer_mod, l, layer_pfx, u, st=st)
                              for u in (layer_units if (need_iso or need_submap) else units_to_probe)}
            probe_order, keep_last_inplace = _order_probe_units(
                units_to_probe, matched_by_uid, need_iso, need_whole, allow_keep_last=not need_submap
            )
            q_cache = (_TensorSpillStore(spill_dir / f"qcache_l{l}", q_cache_cap_bytes, prefix="q",
                                         vram_dev=dev, vram_cap_bytes=_vram_budget_bytes(dev, reserve_gib=6.0))
                       if (need_whole and (probe_order or need_submap)) else None)
            already_q_pids: set[int] = set()
            single_unit_y_q: torch.Tensor | None = None
            y0_norms = {a_i: y0.float().reshape(B, -1).norm(dim=-1).clamp_min(1e-12) for a_i, y0 in y0_by_app.items()} if need_iso else {}

            def _add_iso_sq(accum: torch.Tensor, y_q: torch.Tensor, app_idx: int, err_label: str) -> None:
                iso_app = ((y_q.float() - y0_by_app[app_idx].float()).reshape(B, -1).norm(dim=-1) / y0_norms[app_idx]).double()
                if not bool(torch.isfinite(iso_app).all()):
                    raise AutoSensitivityError(f"non-finite {err_label}")
                accum += iso_app.pow(2)

            try:
                for idx_u, u in enumerate(probe_order):
                    is_last_keep = keep_last_inplace and (idx_u == len(probe_order) - 1)
                    params = matched_by_uid[u.uid]
                    want_re = bool(need_iso and is_moe and n_experts > 0 and u.role == "experts")
                    saved = None if is_last_keep else _save_params(params, dev)
                    orig_re_w = (saved[0] if (want_re and saved is not None and len(saved) == 1)
                                 else (_save_params(params, dev)[0] if (want_re and len(params) == 1) else None))
                    tot_err_sq = tot_norm_sq = 0.0
                    u_seed = _unit_seed(u.uid, seed)
                    for idx_p, p in enumerate(params):
                        q_w, err_sq, norm_sq, per_exp_err = _rotated_standin_detail(
                            p.data, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev,
                        )
                        p.data.copy_(q_w)
                        if q_cache is not None and not is_last_keep:
                            q_cache.put(id(p), q_w, first_wins=True)
                        if is_last_keep:
                            already_q_pids.add(id(p))
                        del q_w
                        tot_err_sq += err_sq
                        tot_norm_sq += norm_sq
                        if need_iso and u.role == "experts" and per_exp_err is not None and len(per_exp_err) == n_experts:
                            expert_errors[u.uid] = per_exp_err

                    ex_mod = (arch.experts(layer_mod) if hasattr(arch, "experts") else None) if (want_re and orig_re_w is not None and len(params) == 1 and params[0].ndim == 3) else None
                    re_ctx = ({"ex_mod": ex_mod, "kind": "down" if u.uid.endswith(".down") else "gate_up", "orig_w": orig_re_w,
                               "e_acc": torch.zeros((n_experts, n_doms), dtype=torch.float64, device=dev),
                               "c_acc": torch.zeros((n_experts, n_doms), dtype=torch.int64, device=dev) if l not in re_counts_done_layers else None}
                              if ex_mod is not None else None)
                    pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(params)
                    iso_sq_accum = torch.zeros(B, dtype=torch.float64)
                    first_y_q: torch.Tensor | None = None
                    for app_idx in (l_apps if need_iso else [l_apps[0]]):
                        a_mode = ("replay" if (pure_mlp and attn_memo.has_app(app_idx))
                                  else ("record" if (pure_mlp and attn_memo.can_record(app_idx)) else "off"))
                        y_q = _run_layer_batched(layer_mod, l, hist_map, app_idx, record_routes=False,
                                                 attn_memo=attn_memo if pure_mlp else None, attn_mode=a_mode, routed_energy_ctx=re_ctx)
                        first_y_q = y_q if first_y_q is None else first_y_q
                        if need_iso:
                            _add_iso_sq(iso_sq_accum, y_q, app_idx, f"isolated error on {u.uid}")
                        if y_q is not first_y_q:
                            del y_q
                    if re_ctx is not None:
                        if not bool(torch.isfinite(re_ctx["e_acc"]).all()):
                            raise AutoSensitivityError(f"non-finite routed output-perturbation energy on {u.uid}")
                        for mat, sec, cast in ((re_ctx["e_acc"], str(re_ctx["kind"]), float), (re_ctx["c_acc"], "counts", int)):
                            if mat is not None:
                                m_list = mat.detach().cpu().tolist()
                                for di, d in enumerate(domains):
                                    routed_energy[sec][d][str(l)] = [cast(m_list[e_i][di]) for e_i in range(n_experts)]
                                if sec == "counts":
                                    re_counts_done_layers.add(l)
                    del re_ctx, orig_re_w
                    if need_iso:
                        iso_sq_per_row = (iso_sq_accum / float(len(l_apps))).tolist()
                        frob_mse = (tot_err_sq / tot_norm_sq) if tot_norm_sq > 0.0 else WIDTH_MSE["t5"]
                        for d, r_idxs in dom_rows.items():
                            unit_iso_sq_by_domain[d][u.uid] = [sum(iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs)), frob_mse]
                    if u.uid in my_direct_uids and first_y_q is not None:
                        emit_stream("direct", u.uid, first_y_q, l=l, start_app=l_apps[0], unit=u)
                    if is_last_keep and len(layer_units) == 1 and len(l_apps) == 1:
                        single_unit_y_q = first_y_q
                    else:
                        del first_y_q
                    if saved is not None:
                        _restore_params(params, saved, dev)
                        del saved

                if need_whole:
                    first_layer_y_q: torch.Tensor | None = None
                    layer_iso_sq_accum = torch.zeros(B, dtype=torch.float64)
                    if single_unit_y_q is not None:
                        first_layer_y_q, single_unit_y_q = single_unit_y_q, None
                        if need_iso:
                            _add_iso_sq(layer_iso_sq_accum, first_layer_y_q, l_apps[0], f"whole-layer isolated error on layer {l}")
                    else:
                        if need_submap:
                            mlp_params_all = [p for u_m in mlp_sub_units for p in matched_by_uid[u_m.uid]]
                            saved_mlp = _save_params(mlp_params_all, dev)
                            _apply_whole_layer_quant_inplace(layer_mod, l, layer_pfx, mlp_sub_units, q_cache=q_cache,
                                                             skip_pids=already_q_pids, matched_by_uid=matched_by_uid, store_in_qcache=True)
                            all_pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(mlp_params_all)
                            emit_stream("submap", (l, "mlp"), _run_layer_batched(
                                layer_mod, l, hist_map, l_apps[0], record_routes=False, attn_memo=attn_memo if all_pure_mlp else None,
                                attn_mode="replay" if (all_pure_mlp and attn_memo.has_app(l_apps[0])) else "off",
                            ), l=l, start_app=l_apps[0], sublayer="mlp")
                            _restore_params(mlp_params_all, saved_mlp, dev)
                            del saved_mlp
                            _apply_whole_layer_quant_inplace(layer_mod, l, layer_pfx, attn_sub_units, q_cache=q_cache,
                                                             skip_pids=already_q_pids, matched_by_uid=matched_by_uid, store_in_qcache=True)
                            emit_stream("submap", (l, "attn"), _run_layer_batched(layer_mod, l, hist_map, l_apps[0], record_routes=False),
                                        l=l, start_app=l_apps[0], sublayer="attn")
                            _apply_whole_layer_quant_inplace(layer_mod, l, layer_pfx, mlp_sub_units, q_cache=q_cache,
                                                             skip_pids=already_q_pids, matched_by_uid=matched_by_uid)
                        else:
                            _apply_whole_layer_quant_inplace(layer_mod, l, layer_pfx, layer_units, q_cache=q_cache,
                                                             skip_pids=already_q_pids, matched_by_uid=matched_by_uid)
                        for app_idx in (l_apps if need_iso else [l_apps[0]]):
                            y_ql = _run_layer_batched(layer_mod, l, hist_map, app_idx, record_routes=False)
                            first_layer_y_q = y_ql if first_layer_y_q is None else first_layer_y_q
                            if need_iso:
                                _add_iso_sq(layer_iso_sq_accum, y_ql, app_idx, f"whole-layer isolated error on layer {l}")
                            if y_ql is not first_layer_y_q:
                                del y_ql
                    if need_iso:
                        layer_iso_sq_per_row = (layer_iso_sq_accum / float(len(l_apps))).tolist()
                        for d, r_idxs in dom_rows.items():
                            layer_iso_sq_by_domain[d][l] = sum(layer_iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs))
                    if need_anchor_here and first_layer_y_q is not None:
                        emit_stream("map", l, first_layer_y_q, l=l, start_app=l_apps[0])
                    del first_layer_y_q
            finally:
                if q_cache is not None:
                    q_cache.clear()
                if attn_memo is not None:
                    attn_memo.clear()

        def _finalize_clean_routes_and_cache(final_hist_map: Any) -> tuple[torch.Tensor | None, dict | None]:
            """Validate route_counts, compute/load final-norm hidden states, and write clean cache if requested."""
            nonlocal route_counts
            if clean_reader is not None:
                if is_moe and n_experts > 0 and shard_idx == 0:
                    route_counts = clean_reader.route_counts or {}
                    if sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
                        raise AutoSensitivityError("MoE route_counts captured 0 routed tokens in clean cache (router/experts hook matched no routing indices)")
                return clean_reader.get_final_norm(), None
            _run_adaptive_routing_batches()
            if need_clean_routes and sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
                raise AutoSensitivityError("MoE route_counts captured 0 routed tokens during clean reference pass (router/experts hook matched no routing indices)")
            h_fn = _final_norm_from_hist(final_hist_map)
            if write_clean_cache and cache_path is not None:
                fn_meta = _write_clean_bin(cache_path, "h_final_norm.bin", h_fn)
                atomic_write_json(cache_path / "clean_meta.json", {
                    "signature": clean_sig, "entries": clean_entries_written, "final_norm": fn_meta,
                    "route_counts": route_counts if (is_moe and n_experts > 0) else None, "route_rows_used": int(eff_route_rows),
                }, indent=2, sort_keys=True, trailing_newline=True)
                if clean_only:
                    if route_counts:
                        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
                    prefetcher.clear_cache()
                    _free_mem(dev, force=True)
                    return None, {"path": str(cache_path / "clean_meta.json"), "clean_only": True}
            if shard_idx != 0:
                route_counts = {}
            return h_fn, None

        h_embed_cpu: torch.Tensor | None = None
        clean_entries_written: dict[str, dict[str, Any]] = {}
        if clean_reader is None:
            h_embed_cpu = torch.cat([(arch.history_out(eb) if has_history else eb).detach().cpu()
                                     for r0 in range(0, B, row_bs) for eb in (arch.embed(ids[r0:min(B, r0 + row_bs)]),)], dim=0)
            if write_clean_cache and cache_path is not None:
                clean_entries_written["0"] = _write_clean_bin(cache_path, "h000.bin", h_embed_cpu)
        final_eval_items: list[tuple[str, int | str, torch.Tensor]] = []

        if not is_looped and not has_history:
            fused_streams: list[list[Any]] = []
            h_extra_cpu: torch.Tensor | None = None
            defer_extra_routes = False
            if clean_reader is not None:
                first_stream_layer = min(list(my_anchor_layers) + [u.layer for u in units if u.uid in my_direct_uids], default=n_layers)
                layers_to_run = [l for l in range(n_layers) if (l in my_layers_set) or (l >= first_stream_layer)]
                h_cur_cpu = None
            else:
                layers_to_run, h_cur_cpu = list(range(n_layers)), h_embed_cpu
                if need_clean_routes and extra_route_ids is not None and int(extra_route_ids.shape[0]) > 0:
                    row_b_est = int(h_cur_cpu[0].numel()) * int(h_cur_cpu.element_size()) if (h_cur_cpu is not None and h_cur_cpu.shape[0] > 0) else 0
                    if int(extra_route_ids.shape[0]) * row_b_est <= max(512 << 20, min(2 << 30, stream_ram_cap_bytes // 2)):
                        h_extra_cpu = torch.cat([arch.embed(extra_route_ids[r0:min(int(extra_route_ids.shape[0]), r0 + row_bs)]).detach().cpu()
                                                 for r0 in range(0, int(extra_route_ids.shape[0]), row_bs)], dim=0)
                    else:
                        defer_extra_routes = True
            del h_embed_cpu

            def _emit_fused(kind, key, tensor, **_kw):
                fused_streams.append([kind, key, streams.alloc_slot(tensor)])

            for pos_l, l in enumerate(layers_to_run):
                nxt_l = layers_to_run[pos_l + 1] if pos_l + 1 < len(layers_to_run) else None
                ple_ids = (ids, extra_route_ids) if (h_extra_cpu is not None and extra_route_ids is not None) else (ids,)
                with _ple_ctx([l], *ple_ids):
                    layer_mod = prefetcher.build(l, nxt_l)
                    need_iso = (not clean_only) and (l in my_layers_set)
                    need_direct_here = [] if clean_only else [u for u in by_layer.get(l, []) if u.uid in my_direct_uids]
                    need_anchor_here = (not clean_only) and (l in my_anchor_layers)
                    attn_memo = _AttnMemo(layer_mod, dev=dev) if (need_iso or need_direct_here) else None
                    if clean_reader is not None:
                        h_cur_cpu, h_out_cpu = clean_reader.get_full(l), clean_reader.get_full(l + 1)
                    want_pin = dev.type == "cuda" and (clean_reader is not None or need_iso or need_direct_here or need_anchor_here)
                    h_cur_run = (h_cur_cpu.to(dev, dtype) if (want_pin and int(h_cur_cpu.numel()) * int(h_cur_cpu.element_size())
                                 <= min(512 << 20, _vram_budget_bytes(dev, reserve_gib=4.0))) else h_cur_cpu)
                    if clean_reader is None:
                        h_out_cpu = _run_layer_batched(layer_mod, l, {l: h_cur_run}, l, record_routes=need_clean_routes,
                                                       attn_memo=attn_memo, attn_mode="record" if attn_memo is not None else "off")
                        if write_clean_cache and cache_path is not None:
                            clean_entries_written[str(l + 1)] = _write_clean_bin(cache_path, f"h{l + 1:03d}.bin", h_out_cpu)
                        if h_extra_cpu is not None and extra_route_ids is not None:
                            h_extra_cpu = _run_layer_batched(layer_mod, l, {l: h_extra_cpu}, l, record_routes=True,
                                                             tok_ids=extra_route_ids, tok_domains=extra_route_domains)
                    for st_item in fused_streams:
                        cur_h = streams.get_full(st_item[2], drop_cache=True)
                        streams.put(st_item[2], _run_layer_batched(layer_mod, l, {l: cur_h}, l, record_routes=False), overwrite_file=True)
                        del cur_h
                    if need_iso or need_direct_here or need_anchor_here:
                        _probe_layer(layer_mod, l, [l], {l: h_cur_run}, {l: h_out_cpu}, attn_memo,
                                     need_iso=need_iso, need_direct_here=need_direct_here,
                                     need_anchor_here=need_anchor_here, emit_stream=_emit_fused)
                    del h_cur_run, layer_mod
                    h_cur_cpu = None if clean_reader is not None else h_out_cpu
                    del h_out_cpu
                _free_mem(dev)

            del h_extra_cpu
            if clean_reader is None and defer_extra_routes and extra_route_ids is not None:
                _run_extra_routing_pass(extra_route_ids, extra_route_domains)
            h_final_norm_cpu, early_ret = _finalize_clean_routes_and_cache({len(sched): h_cur_cpu})
            del h_cur_cpu
            if early_ret is not None:
                return early_ret
            for kind, key, slot in fused_streams:
                end_h = streams.get_full(slot, drop_cache=True)
                final_eval_items.append((kind, key, _final_norm_from_hist({len(sched): end_h})))
                del end_h
                streams.pop(slot)
            fused_streams.clear()
            _free_mem(dev)
        else:
            if clean_reader is not None:
                hist_store = clean_reader
            else:
                hist_store = _TensorSpillStore(hist_dir, hist_ram_cap_bytes, prefix="h")
                hist_store.put(0, h_embed_cpu)
                del h_embed_cpu
                for app_idx, (l, _p) in enumerate(sched):
                    nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                    with _ple_ctx([l]):
                        layer_mod = prefetcher.build(l, nxt_l)
                        y_clean = _run_layer_batched(layer_mod, l, hist_store, app_idx, record_routes=need_clean_routes)
                        hist_store.put(app_idx + 1, y_clean)
                        if write_clean_cache and cache_path is not None:
                            clean_entries_written[str(app_idx + 1)] = _write_clean_bin(cache_path, f"h{app_idx + 1:03d}.bin", y_clean)
                        del y_clean, layer_mod
                    _free_mem(dev)
                if need_clean_routes and extra_route_ids is not None and int(extra_route_ids.shape[0]) > 0:
                    _run_extra_routing_pass(extra_route_ids, extra_route_domains)
            h_final_norm_cpu, early_ret = _finalize_clean_routes_and_cache(hist_store)
            if early_ret is not None:
                return early_ret
            _free_mem(dev)

            last_use = _compute_last_use(len(sched) + 1)
            layers_to_visit = sorted(my_layers_set | my_anchor_layers | {u.layer for u in units if u.uid in my_direct_uids})
            looped_streams: list[dict[str, Any]] = []

            def _emit_looped(kind, key, tensor, *, l, start_app, unit=None, sublayer=None):
                entry = {"kind": kind, "key": key, "layer": l, "unit": unit, "start_app": start_app,
                         "overrides": {start_app + 1: streams.alloc_slot(tensor)}}
                if sublayer is not None:
                    entry["sublayer"] = sublayer
                looped_streams.append(entry)

            for pos_v, l in enumerate(layers_to_visit):
                nxt_v = layers_to_visit[pos_v + 1] if pos_v + 1 < len(layers_to_visit) else None
                with _ple_ctx([l]):
                    layer_mod = prefetcher.build(l, nxt_v)
                    l_apps = apps_of.get(l, [l])
                    need_iso = l in my_layers_set
                    need_direct_here = [u for u in by_layer.get(l, []) if u.uid in my_direct_uids]
                    y0_by_app = {a_i: hist_store.get_full(a_i + 1) for a_i in l_apps} if need_iso else {}
                    attn_memo = _AttnMemo(layer_mod, dev=dev) if (need_iso or need_direct_here) else None
                    _probe_layer(layer_mod, l, l_apps, hist_store, y0_by_app, attn_memo,
                                 need_iso=need_iso, need_direct_here=need_direct_here,
                                 need_anchor_here=(l in my_anchor_layers), emit_stream=_emit_looped)
                    del layer_mod, y0_by_app
                _free_mem(dev)

            if looped_streams:
                _stream_slice = lambda slot, r0, r1: streams.get_slice(slot, r0, r1, drop_cache=True)  # noqa: E731
                def _adv(st_s: dict[str, Any], lm2, l2: int, app2: int) -> None:
                    ov_h = _OverlayHist(hist_store, st_s["overrides"], _stream_slice)
                    st_s["overrides"][app2 + 1] = streams.alloc_slot(_run_layer_batched(lm2, l2, ov_h, app2, record_routes=False))

                min_start = min(int(s["start_app"]) for s in looped_streams)
                active_apps = [a2 for a2 in range(min_start + 1, len(sched)) if any(int(s["start_app"]) < a2 for s in looped_streams)]
                for pos_a, app2 in enumerate(active_apps):
                    l2 = sched[app2][0]
                    nxt_l2 = sched[active_apps[pos_a + 1]][0] if pos_a + 1 < len(active_apps) else None
                    active = [s for s in looped_streams if int(s["start_app"]) < app2]
                    with _ple_ctx([l2]):
                        lm2, lpfx2 = prefetcher.build(l2, nxt_l2), arch.layer_prefix(l2)
                        for s in active:
                            if int(s["layer"]) != l2:
                                _adv(s, lm2, l2, app2)
                        same_l = [s for s in active if int(s["layer"]) == l2]
                        for target_units, grp, restore in (
                            [([s["unit"]], [s], True) for s in same_l if s["kind"] == "direct"]
                            + [([u for u in by_layer.get(l2, []) if _sublayer_of_role(u.role) == sb],
                                [s for s in same_l if s["kind"] == "submap" and s.get("sublayer") == sb], True)
                               for sb in ("mlp", "attn")]
                            + [(by_layer.get(l2, []), [s for s in same_l if s["kind"] == "map"], False)]
                        ):
                            if not grp:
                                continue
                            t_params = [p for u in target_units for p in _match_unit_params(lm2, l2, lpfx2, u, st=st)] if restore else []
                            saved_t = _save_params(t_params, dev) if restore else None
                            _apply_whole_layer_quant_inplace(lm2, l2, lpfx2, target_units)
                            for s in grp:
                                _adv(s, lm2, l2, app2)
                            if saved_t is not None:
                                _restore_params(t_params, saved_t, dev)
                                del saved_t
                    del lm2
                    for s in active:
                        ov = s["overrides"]
                        for jk in [jk for jk in ov if last_use.get(int(jk), -1) <= app2]:
                            streams.pop(ov.pop(jk))
                    _free_mem(dev)
                for s in looped_streams:
                    final_eval_items.append((s["kind"], s["key"], _final_norm_from_hist(_OverlayHist(hist_store, s["overrides"], _stream_slice))))
                    for slot in s["overrides"].values():
                        streams.pop(slot)
                    s["overrides"].clear()
                looped_streams.clear()
                _free_mem(dev)

        prefetcher.clear_cache()
        _free_mem(dev, force=True)

        need_head_curve = lm_head_unit is not None and shard_idx == head_shard
        W_head_dev = arch.head_weight().detach().to(dev, dtype) if (final_eval_items or need_head_curve) else None
        if final_eval_items and W_head_dev is not None:
            for (kind, key, _hn), kl_rows in zip(final_eval_items, _stream_kl_batched(arch, h_final_norm_cpu, W_head_dev, [it[2] for it in final_eval_items], dev, dtype, mode="hidden")):
                for d, r_idxs in dom_rows.items():
                    d_kl = sum(kl_rows[r] for r in r_idxs) / float(len(r_idxs))
                    if kind == "map":
                        layer_map_kl_by_domain[d][int(key)] = max(d_kl, 1e-12)
                    elif kind == "submap":
                        sublayer_map_kl_by_domain[d][str(key[1])][int(key[0])] = max(d_kl, 1e-12)
                    else:
                        direct_unit_kl_by_domain[d][str(key)] = max(d_kl, 0.0)
            final_eval_items.clear()

        head_curve_by_domain: dict[str, dict[str, float]] | None = None
        if need_head_curve and W_head_dev is not None:
            head_curve_by_domain, h_seed = {}, _unit_seed("head", seed)
            head_bytes = int(W_head_dev.numel()) * int(W_head_dev.element_size())
            if dev.type != "cuda" or _vram_budget_bytes(dev, reserve_gib=3.0) >= 3 * head_bytes:
                W_qs = [_rotated_standin(W_head_dev, bits=b_h, seed=h_seed + off_h, rot_out=False, chunk_rows=8192)[0]
                        for b_h, off_h in ((6, 0), (8, 101))]
                kl6_rows, kl8_rows = _stream_kl_batched(arch, h_final_norm_cpu, W_head_dev, W_qs, dev, dtype, mode="head")
                del W_qs
            else:
                res_h = []
                for b_h, off_h in ((6, 0), (8, 101)):
                    W_q, _ = _rotated_standin(W_head_dev, bits=b_h, seed=h_seed + off_h, rot_out=False, chunk_rows=8192)
                    res_h.append(_stream_kl_batched(arch, h_final_norm_cpu, W_head_dev, [W_q], dev, dtype, mode="head")[0])
                    del W_q
                    _free_mem(dev)
                kl6_rows, kl8_rows = res_h
            for d, r_idxs in dom_rows.items():
                kl_p8 = sum(kl8_rows[r] for r in r_idxs) / float(len(r_idxs))
                kl_t6 = max((sum(kl6_rows[r] for r in r_idxs) / float(len(r_idxs))) * HEAD_T6_VS_PLAIN6_RATIO, kl_p8)
                head_curve_by_domain[d] = {"t6": round(kl_t6, 10), "8": round(kl_p8, 10)}
        del W_head_dev, h_final_norm_cpu
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if hist_store is not None:
            hist_store.close()
        for d_rm in (spill_dir, hist_dir):
            if d_rm is not None and d_rm.exists():
                shutil.rmtree(d_rm, ignore_errors=True)
        if own_read_pool is not None:
            own_read_pool.shutdown(wait=True)
            if arch is not None:
                arch.read_pool = None
        del arch
        if dev.type == "cuda" and prev_fp32_state is not None:
            restore_fp32_state(prev_fp32_state)
        _free_mem(dev, force=True)

    if shard_idx == 0 and route_counts:
        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
    units_meta = [{"uid": u.uid, "layer": int(u.layer), "role": str(u.role)} for u in units]
    out_path.mkdir(parents=True, exist_ok=True)
    has_sub_maps = any(bool(sublayer_map_kl_by_domain[d][sb]) for d in domains for sb in ("attn", "mlp"))
    has_routed_energy = any(bool(routed_energy[sec][d]) for sec in ("gate_up", "down") for d in domains)

    if num_shards > 1:
        shard_doc = {
            "format": SHARD_FORMAT, "model": str(model_path), "shard": int(shard_idx), "num_shards": int(num_shards),
            "rows": int(B), "route_rows": int(eff_route_rows), "seq_len": int(S), "seed": int(seed),
            "n_layers": int(n_layers), "domains": domains, "layer_regimes": regimes, "units_meta": units_meta,
            "unit_iso_sq_by_domain": unit_iso_sq_by_domain,
            "layer_iso_sq_by_domain": {d: {str(k): v for k, v in sorted(m.items())} for d, m in layer_iso_sq_by_domain.items()},
            "layer_map_kl_by_domain": {d: {str(k): v for k, v in sorted(m.items())} for d, m in layer_map_kl_by_domain.items()},
            "sublayer_map_kl_by_domain": {d: {sb: {str(k): v for k, v in sorted(m.items())} for sb, m in sm.items()}
                                          for d, sm in sublayer_map_kl_by_domain.items()},
            "direct_unit_kl_by_domain": direct_unit_kl_by_domain, "head_curve_by_domain": head_curve_by_domain,
            "route_counts": route_counts or None, "expert_errors": expert_errors or None,
            "routed_energy": routed_energy if has_routed_energy else None,
        }
        return _write_sensitivity_json(out_path, shard_doc, f"shard_{shard_idx}_of_{num_shards}.json")

    return _write_sensitivity_json(out_path, _assemble_sensitivity_doc(
        model_path=str(model_path), rows=B, seq_len=S, seed=seed, n_layers=n_layers, domains=domains,
        units_meta=units_meta, unit_iso_sq_by_domain=unit_iso_sq_by_domain,
        layer_iso_sq_by_domain=layer_iso_sq_by_domain, layer_map_kl_by_domain=layer_map_kl_by_domain,
        direct_unit_kl_by_domain=direct_unit_kl_by_domain, layer_regimes=regimes,
        head_curve_by_domain=head_curve_by_domain, route_counts=route_counts or None,
        expert_errors=expert_errors or None, sublayer_map_kl_by_domain=sublayer_map_kl_by_domain if has_sub_maps else None,
        route_rows=eff_route_rows, routed_energy=routed_energy if has_routed_energy else None,
    ))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fitq.budget.auto_sensitivity", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="HuggingFace model directory (config.json + safetensors)")
    p.add_argument("--text", default=None, help="Packed calibration text directory (tokens.pt / manifest.json)")
    p.add_argument("--out", required=True, help="Output directory for sensitivity.json (or shard file)")
    p.add_argument("--device", default="cuda", help="Execution device (default: cuda)")
    p.add_argument("--model-settings", default=None, metavar="FILE", help="Optional explicit model settings JSON path")
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help=f"Stratified calibration rows to sweep (default: {DEFAULT_MAX_ROWS})")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"Tokens per row to sweep (default: {DEFAULT_MAX_TOKENS})")
    p.add_argument("--route-rows", default="auto", metavar="auto|N",
                   help="Clean MoE routing rows: 'auto' (adaptive convergence) or positive integer (default: auto)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic rotation seed (default: 0)")
    p.add_argument("--shard", default=None, metavar="I/N", help="Optional 0-based GPU shard I/N (e.g. 0/2, 1/2)")
    p.add_argument("--clean-cache", default=None, metavar="DIR", help="Shared directory to cache/reuse clean-pass activations across shards")
    p.add_argument("--clean-only", action="store_true", help="Populate --clean-cache and exit")
    p.add_argument("--merge", nargs="+", default=None, metavar="SHARD", help="Merge shard files/dirs into --out/sensitivity.json")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"], help="Within-layer MoE expert CPU offload")
    p.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N", help="Experts per GPU transfer chunk")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.offload_expert_chunk is not None and int(a.offload_expert_chunk) < 1:
            raise AutoSensitivityError(f"--offload-expert-chunk must be >= 1, got {a.offload_expert_chunk}")
        if a.merge:
            res = merge_shards(a.merge, a.out)
            print(f"[fitq auto_sensitivity] merged {len(a.merge)} shards ({len(res['document']['units'])} units) -> {res['path']}", flush=True)
            return 0
        if not a.model or not a.text:
            raise AutoSensitivityError("--model and --text are required unless --merge is given")
        res = run_auto_sensitivity(
            a.model, a.text, a.out, device=a.device, model_settings=a.model_settings,
            max_rows=a.max_rows, max_tokens=a.max_tokens, route_rows=a.route_rows, seed=a.seed,
            shard=a.shard, clean_cache_dir=a.clean_cache, clean_only=bool(a.clean_only),
            offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
        )
    except (AutoSensitivityError, automap.AutoMapError, ValueError, FileNotFoundError) as e:
        print(f"fitq auto_sensitivity: {e}", file=sys.stderr)
        return 2
    if a.clean_only:
        print(f"[fitq auto_sensitivity] clean cache populated -> {res['path']}", flush=True)
    elif a.shard:
        print(f"[fitq auto_sensitivity] shard {a.shard} -> {res['path']}", flush=True)
    else:
        print(f"[fitq auto_sensitivity] measured {len(res['document']['units'])} units -> {res['path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
