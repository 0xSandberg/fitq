# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Held-out quality evaluation for FITQ checkpoints (``fitq eval``).

Compares a quantized FITQ model folder (or standalone ``.fitq`` file) against its
original Hugging Face checkpoint on held-out text, streaming one decoder layer at a
time so arbitrarily large dense or MoE models can be evaluated on a single GPU.

Reported metrics (exact fp32 logits over next-token predictions):
  - Forward KL divergence D_KL(P_orig || P_quant): token-weighted mean, equal-row macro mean, p95, p99, max (nats/token)
  - Reverse KL divergence D_KL(P_quant || P_orig): token-weighted mean, equal-row macro mean, p95, p99, max (nats/token)
  - Top-1 and top-5 argmax agreement vs. the original model
  - High-confidence flip rate (original top-1 probability >= 0.90 and argmax changed)
  - Next-token perplexity (original, quantized, and delta)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.a8 import (
    a8_matmul_hilo as _a8_matmul_hilo,
    attach_a8_input_hook as _attach_a8_input_hook,
    bind_a8_experts as _bind_a8_experts,
    bind_a8_linear as _bind_a8_linear,
    quantize_activation_a8,
)
from fitq.convert.runner import (
    LayerPrefetcher,
    arch_schedule_info,
    build_ckpt_local_inv,
    candidate_param_keys,
    free_cuda_mem,
    free_vram_bytes as _free_vram_bytes,
    loop_cache_budget_bytes as _loop_cache_budget_bytes,
    module_bytes as _module_bytes,
    ple_ctx as _ple_ctx,
)
from fitq.format.container import HxFile, resolve_weights_path
from fitq.format.hadamard import RHT, unrotate_weight
from fitq.format.header import (
    MATRIX_KINDS,
    ROW_CHUNK,
    ROW_CHUNK_ABOVE,
    rht_from_signs,
    split_streams_to_states,
    streams_to_states,
    unpack_signs,
    untile,
)
from fitq.plan import PlanError, resolve_model_dir
from fitq.text.ingest import (
    DEFAULT_EVAL_DOMAIN_WEIGHTS,
    IngestError,
    StructuredDoc,
    _allocate_counts,
    _encode_tokens,
    _fingerprint_sources,
    _has_reasoning_trace,
    _load_plan_structured_documents,
    _load_tokenizer,
    _message_char_len,
    _render_chat_messages,
    _stratified_doc_order,
    default_eval_source,
    find_assistant_token_spans as _find_assistant_token_spans,
    parse_domain_weights,
    parse_text_specs,
    resolve_pad_token_id as _resolve_pad_token_id,
)
from fitq.text.schema import (
    DEFAULT_HC_THRESHOLD,
    hc_threshold_for_sub_domain,
    stratified_row_indices,
)

ACTIVATION_ROUTES = ("a8", "a16")
SCORE_TOKEN_MODES = ("auto", "assistant", "all")
LOW_DOMAIN_TOKENS = 8192
DEFAULT_TEACHER_NOISE_ROWS = 12
DEFAULT_EVAL_ROWS = 48
EVAL_PRESETS: dict[str, int] = {
    "fast": 24,   # 4 docs/domain across the 6 bundled domains
    "full": 180,  # 30 docs/domain across the 6 bundled domains
}
_POSITION_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-2K", 0, 2048),
    ("2K-8K", 2048, 8192),
    ("8K-16K", 8192, 16384),
    ("16K-32K", 16384, 32768),
    ("32K-64K", 32768, 65536),
    ("64K+", 65536, 1 << 60),
)


class EvalError(ValueError):
    """Raised on invalid eval inputs, mismatched checkpoints, or non-finite logits."""


def resolve_eval_rows(rows: int | None, preset: str | None) -> int:
    """Resolve evaluation row count from explicit ``--rows`` or ``--preset`` (mutually exclusive)."""
    if preset is not None:
        p_key = str(preset).strip().lower()
        if p_key not in EVAL_PRESETS:
            raise EvalError(
                f"Unsupported --preset {preset!r}: expected one of {tuple(EVAL_PRESETS.keys())}"
            )
        if rows is not None:
            raise EvalError(
                f"Cannot combine --preset {p_key!r} with explicit --rows {rows}; specify one or the other."
            )
        return int(EVAL_PRESETS[p_key])
    eff_rows = DEFAULT_EVAL_ROWS if rows is None else int(rows)
    if eff_rows < 1:
        raise EvalError(f"--rows must be >= 1, got {eff_rows}")
    return eff_rows


def _kish_eff_n(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum(w^2)`` over positive row token counts."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[w > 0]
    if w.size == 0:
        return 0.0
    s = float(w.sum())
    sq = float(np.dot(w, w))
    return (s * s) / sq if sq > 0.0 else 0.0


def _effective_batch_size(batch_size: int | None, seq_len: int, *, device: torch.device | None = None) -> int:
    """Resolve layer forward batch size: explicit positive int, or VRAM-aware auto cap."""
    if batch_size is not None and int(batch_size) > 0:
        return int(batch_size)
    sl = max(1, int(seq_len))
    free_gib = _free_vram_bytes(device) / float(1 << 30)
    if free_gib >= 48.0:
        return max(1, min(16, 32768 // sl))
    if free_gib >= 24.0:
        return max(1, min(8, 16384 // sl))
    return max(1, min(4, 8192 // sl))


def _maybe_clear_cuda(dev: torch.device, *, min_free_gib: float = 8.0) -> None:
    free_cuda_mem(dev, min_free_gib=min_free_gib)


def _attach_tag_summaries(
    info: dict,
    *,
    row_categories: list[str] | None = None,
    row_sub_domains: list[str | None] | None = None,
    row_sub_langs: list[str | None] | None = None,
    n_rows: int | None = None,
) -> None:
    if row_categories is not None:
        cats = [str(c) for c in (row_categories[:n_rows] if n_rows is not None else row_categories)]
        info["row_categories"] = cats
        info["domains"] = dict(sorted(Counter(cats).items()))
    if row_sub_domains is not None:
        sds = list(row_sub_domains[:n_rows] if n_rows is not None else row_sub_domains)
        if any(sd is not None for sd in sds):
            info["row_sub_domains"] = sds
            info["sub_domains"] = dict(sorted(Counter(sd for sd in sds if sd is not None).items()))
    if row_sub_langs is not None:
        sls = list(row_sub_langs[:n_rows] if n_rows is not None else row_sub_langs)
        if any(sl is not None for sl in sls):
            info["row_sub_langs"] = sls


def _load_eval_tokens(
    text_specs: list[str],
    model_dir: Path,
    *,
    max_rows: int,
    seq_len: int,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    trust_remote_code: bool = False,
    tokenizer: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Load held-out evaluation token IDs ``[rows, seq_len]`` plus ``(valid_mask, score_mask, info)``.

    For JSONL / chat / text / HF dataset inputs, each row contains at most ONE single document
    (never concatenating unrelated documents across boundaries) with right-padding excluded via
    ``valid_mask`` and optional assistant-turn selection via ``score_mask``.
    Bare ``.pt`` tensors and pre-packed directories remain backward-compatible (all tokens scored).
    """
    if not text_specs:
        raise EvalError(
            "No held-out evaluation text specified. Pass --text FILE.jsonl, --text packed_dir/, "
            "or --text hf:Salesforce/wikitext:wikitext-2-raw-v1:test."
        )
    if int(max_rows) < 1:
        raise EvalError(f"--rows must be >= 1, got {max_rows}")
    if int(seq_len) < 2:
        raise EvalError(f"--seq-len must be >= 2 for next-token evaluation, got {seq_len}")
    score_mode = str(score_tokens).strip().lower()
    if score_mode not in SCORE_TOKEN_MODES:
        raise EvalError(f"Unsupported --score-tokens mode {score_tokens!r}: expected one of {SCORE_TOKEN_MODES}")

    if len(text_specs) == 1:
        p = Path(text_specs[0])
        is_pt = p.is_file() and p.suffix == ".pt"
        is_dir = p.is_dir() and (p / "tokens.pt").is_file()
        if is_pt or is_dir:
            if score_mode == "assistant":
                kind_s = "a bare token tensor" if is_pt else "pre-packed directory"
                raise EvalError(f"--score-tokens assistant cannot be used with {kind_s} ({p}) that has no chat turn metadata")
            tok_file = p if is_pt else (p / "tokens.pt")
            ids = torch.load(tok_file, weights_only=True)
            if is_pt and (not isinstance(ids, torch.Tensor) or ids.dim() != 2):
                raise EvalError(f"--text {p}: expected 2D int64 token tensor [rows, seq_len]")
            ids = ids.to(torch.int64).contiguous()
            sha = hashlib.sha256(tok_file.read_bytes()).hexdigest()
            ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            row_cats: list[str] | None = None
            row_sub_doms: list[str | None] | None = None
            row_sub_langs: list[str | None] | None = None
            if is_pt:
                if domain_weights is not None:
                    raise EvalError(f"--domain-weights cannot be used with a bare token tensor ({p}) that has no domain tags")
            else:
                man_path = p / "manifest.json"
                if man_path.is_file():
                    try:
                        man = json.loads(man_path.read_text(encoding="utf-8"))
                        nr = int(ids.shape[0])
                        def _opt_tags(key: str) -> list[str | None] | None:
                            raw_t = man.get(key)
                            if isinstance(raw_t, list) and len(raw_t) >= nr:
                                return [(str(x).strip() if isinstance(x, str) and x.strip() else None) for x in raw_t[:nr]]
                            return None
                        rc = man.get("row_categories")
                        if isinstance(rc, list) and len(rc) >= nr:
                            row_cats = [str(c) for c in rc[:nr]]
                        row_sub_doms, row_sub_langs = _opt_tags("row_sub_domains"), _opt_tags("row_sub_langs")
                    except Exception:
                        row_cats = row_sub_doms = row_sub_langs = None
                if domain_weights is not None:
                    if row_cats is None:
                        raise EvalError(f"--domain-weights requested on packed directory {p}, but manifest.json has no row_categories")
                    try:
                        w_parsed = parse_domain_weights(domain_weights)
                        by_cat_idx: dict[str, list[int]] = {}
                        for idx_r, c_r in enumerate(row_cats):
                            by_cat_idx.setdefault(c_r, []).append(idx_r)
                        take = _allocate_counts({c: len(ix) for c, ix in by_cat_idx.items()}, min(int(max_rows), int(ids.shape[0])), w_parsed)
                    except IngestError as e:
                        raise EvalError(str(e)) from None
                    picked = sorted(i for c_r in sorted(take) for i in by_cat_idx[c_r][: take[c_r]])
                    ids = ids[picked].contiguous()
                    row_cats = [row_cats[i] for i in picked]
                    if row_sub_doms is not None:
                        row_sub_doms = [row_sub_doms[i] for i in picked]
                    if row_sub_langs is not None:
                        row_sub_langs = [row_sub_langs[i] for i in picked]
            trimmed, info = _trim_tokens(
                ids, max_rows=max_rows, seq_len=seq_len, source=str(p), sha256=sha, ids_sha256=ids_sha,
                row_categories=row_cats, row_sub_domains=row_sub_doms, row_sub_langs=row_sub_langs,
                score_tokens_mode=score_mode,
            )
            full_mask = torch.ones((trimmed.shape[0], trimmed.shape[1] - 1), dtype=torch.bool)
            return trimmed, full_mask, full_mask.clone(), info

    # Auto-balance rows evenly across categories when >= 2 explicitly named domains are passed (never dropping unnamed sources!)
    try:
        parsed = parse_text_specs(text_specs)
    except IngestError as e:
        raise EvalError(f"Failed to parse evaluation text specs: {e}") from None

    eff_weights = domain_weights
    if eff_weights is None:
        named = list(dict.fromkeys(cat for cat, _ in parsed if cat is not None))
        if len(named) >= 2:
            all_cats = list(dict.fromkeys((cat or "general") for cat, _ in parsed))
            eff_weights = {c: 1.0 for c in all_cats}

    try:
        weights = parse_domain_weights(eff_weights)
        src_meta, plan_items = _fingerprint_sources(parsed)
        tok = tokenizer if tokenizer is not None else _load_tokenizer(model_dir, trust_remote_code=trust_remote_code)
        max_chars_src = max(64 << 20, int(max_rows) * int(seq_len) * 16)
        docs = _load_plan_structured_documents(plan_items, max_chars_per_source=max_chars_src)
    except IngestError as e:
        raise EvalError(f"Failed to ingest evaluation text: {e}") from None

    pad_id = _resolve_pad_token_id(tok)

    # Group single documents by category; NEVER concatenate unrelated documents into the same eval row.
    by_cat: dict[str, list[StructuredDoc]] = {}
    for doc in docs:
        by_cat.setdefault(doc.category, []).append(doc)

    # Balance rows equally across surviving categories when a single multi-category file (e.g. JSONL
    # with embedded "category" tags) is evaluated without explicit --domain-weights, matching bundled
    # default_eval and multi-file cat=path inputs instead of skewing by raw character length.
    auto_equal_cats = weights is None and len(by_cat) >= 2

    cat_chars: dict[str, int] = {}
    for cat, items in by_cat.items():
        cat_chars[cat] = sum(
            sum(_message_char_len(m) for m in d.messages) if d.messages is not None else len(d.text)
            for d in items
        )
    tot_chars = max(1, sum(cat_chars.values()))
    rng = random.Random(0)

    # Per picked row: (doc_ids, scored_spans, is_chat, asst_masked, sub_domain, sub_lang, was_truncated)
    PickedItem = tuple[list[int], list[tuple[int, int]], bool, bool, str | None, str | None, bool]
    rows_by_cat: dict[str, list[PickedItem]] = {}
    any_capped_unweighted = False
    skipped_no_asst = 0

    for cat in sorted(by_cat):
        cat_docs = by_cat[cat]
        if len(by_cat) == 1 or weights is not None or auto_equal_cats:
            cap_c = int(max_rows)
        else:
            share = float(cat_chars[cat]) / float(tot_chars)
            cap_c = min(int(max_rows), max(1, int(math.ceil(int(max_rows) * share * 1.5)) + 16))
        cat_sub_doms = [d.sub_domain for d in cat_docs]
        order, _ = _stratified_doc_order(len(cat_docs), cat_sub_doms, rng)
        picked_cat: list[PickedItem] = []
        extra_raw_windows: list[tuple[list[list[int]], str | None, str | None]] = []
        for idx in order:
            d = cat_docs[idx]
            msgs, plain, tools = d.messages, d.text, d.tools
            if msgs is not None:
                want_thinking = _has_reasoning_trace(msgs)
                full_str = _render_chat_messages(msgs, tok, enable_thinking=want_thinking, tools=tools)
                full_ids = _encode_tokens(tok, full_str)
                has_asst_role = any(str(m.get("role", "")).strip().lower() == "assistant" for m in msgs)
                asst_tok_spans = (
                    _find_assistant_token_spans(
                        msgs, tok, full_str, full_ids, enable_thinking=want_thinking, tools=tools
                    )
                    if (has_asst_role and score_mode != "all")
                    else []
                )
                is_chat = True
            else:
                full_ids = _encode_tokens(tok, plain)
                has_asst_role = False
                asst_tok_spans = []
                is_chat = False

            was_trunc = len(full_ids) > int(seq_len)
            doc_ids = full_ids[: int(seq_len)]
            doc_len = len(doc_ids)
            if doc_len < 2:
                continue

            asst_pred_spans: list[tuple[int, int]] = []
            for ts, te in asst_tok_spans:
                ps = max(0, ts - 1)
                pe = min(doc_len - 1, te - 1)
                if pe > ps:
                    asst_pred_spans.append((ps, pe))

            if score_mode == "all":
                scored_spans = [(0, doc_len - 1)]
                asst_masked = False
            elif score_mode == "assistant":
                if not asst_pred_spans:
                    skipped_no_asst += 1
                    continue
                scored_spans = asst_pred_spans
                asst_masked = True
            else:  # auto
                if is_chat and has_asst_role:
                    if not asst_pred_spans:
                        skipped_no_asst += 1
                        continue
                    scored_spans = asst_pred_spans
                    asst_masked = True
                else:
                    scored_spans = [(0, doc_len - 1)]
                    asst_masked = False

            picked_cat.append((doc_ids, scored_spans, is_chat, asst_masked, d.sub_domain, d.sub_lang, was_trunc))
            # For long continuous raw text documents (e.g., a single user .txt book/article), collect
            # non-overlapping contiguous seq_len windows (never stitching across documents!) in case
            # the file has fewer distinct docs than requested rows.
            if not is_chat and len(full_ids) >= 2 * int(seq_len):
                n_full_w = len(full_ids) // int(seq_len)
                extra_raw_windows.append((
                    [full_ids[k * int(seq_len) : (k + 1) * int(seq_len)] for k in range(1, n_full_w)],
                    d.sub_domain,
                    d.sub_lang,
                ))
            if len(picked_cat) >= cap_c:
                break

        if len(picked_cat) < cap_c and extra_raw_windows:
            round_idx = 0
            while len(picked_cat) < cap_c:
                progressed = False
                for wins, w_sd, w_sl in extra_raw_windows:
                    if round_idx < len(wins):
                        w_ids = wins[round_idx]
                        picked_cat.append((w_ids, [(0, len(w_ids) - 1)], False, False, w_sd, w_sl, False))
                        progressed = True
                        if len(picked_cat) >= cap_c:
                            break
                if not progressed:
                    break
                round_idx += 1

        if weights is None and len(by_cat) > 1 and len(picked_cat) >= cap_c:
            any_capped_unweighted = True
        if picked_cat:
            rows_by_cat[cat] = picked_cat

    avail = {c: len(rs) for c, rs in rows_by_cat.items()}
    total_avail = sum(avail.values())
    if total_avail == 0:
        if score_mode == "assistant" or skipped_no_asst > 0:
            raise EvalError(
                f"Evaluation text produced 0 scoreable documents under --score-tokens {score_mode} "
                f"within --seq-len {seq_len} ({skipped_no_asst} chat document(s) had no assistant tokens within seq_len); "
                "increase --seq-len or pass --score-tokens all."
            )
        raise EvalError(f"Evaluation text sources produced 0 valid documents with >= 2 tokens")

    eff_alloc_weights = weights
    if eff_alloc_weights is None and auto_equal_cats and len(avail) >= 2:
        eff_alloc_weights = {c: 1.0 / float(len(avail)) for c in sorted(avail)}
    elif eff_alloc_weights is None and any_capped_unweighted:
        c_sum = float(sum(cat_chars[c] for c in avail))
        eff_alloc_weights = {c: float(cat_chars[c]) / max(1.0, c_sum) for c in avail}

    try:
        take = _allocate_counts(avail, min(int(max_rows), total_avail), eff_alloc_weights)
    except IngestError as e:
        raise EvalError(str(e)) from None

    selected: list[tuple[str, list[int], list[tuple[int, int]], bool, bool, str | None, str | None, bool]] = []
    for cat in sorted(take):
        for doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc in rows_by_cat[cat][: take[cat]]:
            selected.append((cat, doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc))
    rng.shuffle(selected)

    r = len(selected)
    s = min(int(seq_len), max(len(item[1]) for item in selected))
    ids = torch.full((r, s), pad_id, dtype=torch.int64)
    valid_mask = torch.zeros((r, s - 1), dtype=torch.bool)
    score_mask = torch.zeros((r, s - 1), dtype=torch.bool)
    row_cats: list[str] = []
    row_sub_domains: list[str | None] = []
    row_sub_langs_out: list[str | None] = []
    row_lengths: list[int] = []
    n_chat_rows = 0
    n_asst_masked_rows = 0
    n_trunc_long_ctx = 0

    for row_i, (cat, doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc) in enumerate(selected):
        dlen = len(doc_ids)
        ids[row_i, :dlen] = torch.tensor(doc_ids, dtype=torch.int64)
        valid_mask[row_i, : dlen - 1] = True
        for ps, pe in scored_spans:
            score_mask[row_i, ps:pe] = True
        row_cats.append(cat)
        row_sub_domains.append(sub_dom)
        row_sub_langs_out.append(sub_lang)
        row_lengths.append(dlen)
        if is_chat:
            n_chat_rows += 1
        if asst_masked:
            n_asst_masked_rows += 1
        if cat == "long_context" and was_trunc:
            n_trunc_long_ctx += 1

    if len(src_meta) == 1 and isinstance(src_meta[0].get("sha256"), str):
        sha = str(src_meta[0]["sha256"])
    else:
        sha = hashlib.sha256(json.dumps(src_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    scored_n = int(score_mask.sum().item())
    valid_n = int(valid_mask.sum().item())

    info: dict = {
        "source": ", ".join(text_specs), "rows": r, "seq_len": s,
        "tokens_evaluated": scored_n, "scored_tokens": scored_n, "total_valid_tokens": valid_n,
        "score_tokens_mode": score_mode, "unpacked_single_doc": True,
        "chat_rows": n_chat_rows, "assistant_masked_rows": n_asst_masked_rows,
        "skipped_no_asst_docs": int(skipped_no_asst), "truncated_long_context_docs": int(n_trunc_long_ctx),
        "sha256": sha, "ids_sha256": ids_sha, "trimmed_ids_sha256": ids_sha, "row_lengths": row_lengths,
    }
    _attach_tag_summaries(info, row_categories=row_cats, row_sub_domains=row_sub_domains, row_sub_langs=row_sub_langs_out)
    return ids, valid_mask, score_mask, info


def _trim_tokens(
    ids: torch.Tensor,
    *,
    max_rows: int,
    seq_len: int,
    source: str,
    sha256: str,
    ids_sha256: str | None = None,
    row_categories: list[str] | None = None,
    row_sub_domains: list[str | None] | None = None,
    row_sub_langs: list[str | None] | None = None,
    score_tokens_mode: str = "auto",
) -> tuple[torch.Tensor, dict]:
    if ids.dim() != 2 or ids.shape[0] < 1 or ids.shape[1] < 2:
        raise EvalError(f"Evaluation tokens from {source!r} must have shape [rows>=1, seq_len>=2], got {tuple(ids.shape)}")
    r, s = min(int(ids.shape[0]), int(max_rows)), min(int(ids.shape[1]), int(seq_len))
    if s < 2:
        raise EvalError(f"--seq-len must be >= 2 for next-token evaluation, got {s}")
    trimmed = ids[:r, :s].contiguous()
    trimmed_ids_sha = hashlib.sha256(trimmed.numpy().tobytes()).hexdigest()
    n_tok = r * (s - 1)
    info: dict = {
        "source": source, "rows": r, "seq_len": s, "tokens_evaluated": n_tok, "scored_tokens": n_tok,
        "total_valid_tokens": n_tok, "score_tokens_mode": score_tokens_mode, "unpacked_single_doc": False,
        "sha256": sha256, "ids_sha256": ids_sha256 or trimmed_ids_sha, "trimmed_ids_sha256": trimmed_ids_sha,
        "row_lengths": [s] * r,
    }
    _attach_tag_summaries(info, row_categories=row_categories, row_sub_domains=row_sub_domains, row_sub_langs=row_sub_langs, n_rows=r)
    return trimmed, info


def _check_calib_overlap(
    quant_path: Path,
    text_sha256: str,
    *,
    ids_sha256: str | None = None,
    trimmed_ids_sha256: str | None = None,
    hx_meta: dict | None = None,
) -> bool:
    """Return True if the eval text hash matches the checkpoint's recorded calibration text hash."""
    eval_hashes = {h for h in (text_sha256, ids_sha256, trimmed_ids_sha256) if isinstance(h, str) and h}
    if isinstance(hx_meta, dict):
        for txt_node in (
            hx_meta.get("text"),
            (hx_meta.get("signature_inputs") or {}).get("text") if isinstance(hx_meta.get("signature_inputs"), dict) else None,
        ):
            if isinstance(txt_node, dict):
                for key in ("ids_sha256", "base_ids_sha256", "file_sha256", "sha256"):
                    val = txt_node.get(key)
                    if isinstance(val, str) and val in eval_hashes:
                        return True
    stats_candidates = [quant_path.parent / "fitq_stats.json"]
    for cand in stats_candidates:
        if cand.is_file():
            try:
                st = json.loads(cand.read_text(encoding="utf-8"))
                sig = st.get("signature_inputs") or {}
                txt = sig.get("text") or {}
                if isinstance(txt, dict):
                    for key in ("ids_sha256", "base_ids_sha256", "file_sha256", "sha256"):
                        val = txt.get(key)
                        if isinstance(val, str) and val in eval_hashes:
                            return True
            except Exception:
                pass
    return False


def _input_rht(hx: HxFile, tname: str, device) -> RHT | None:
    """Return input RHT ``U`` for a packed/plain8 record with ``rot_in > 1``, else None (A16 route)."""
    e = hx.entry(tname)
    if e["kind"] not in MATRIX_KINDS or int(e.get("rot_in", 1)) <= 1:
        return None
    return RHT.from_signs(hx.signs(e["sign_in"]), int(e["rot_in"]), device=device)


def _weight_in_rotated(hx: HxFile, tname: str) -> torch.Tensor:
    """FORMAT.md §9.2 step 1: ``W_c = V^T W~ = W U^T`` (input-rotated basis, fp32 on ``hx.device``)."""
    e = hx.entry(tname)
    N, K = e["shape"]
    U_id = rht_from_signs(K, 1, None, hx.device)
    neg = unpack_signs(hx._raw(tname, "out_signs"), N, tname) if int(e["rot_out"]) > 1 else None
    if N * K <= ROW_CHUNK_ABOVE:
        Wr = hx.rotated(tname, device=hx.device)
        V = rht_from_signs(N, int(e["rot_out"]), neg, hx.device)
        return unrotate_weight(Wr, U_id, V)
    Wr = hx.rotated(tname)
    out = torch.empty(N, K, dtype=torch.float32, device=hx.device)
    step = max(ROW_CHUNK, int(e["rot_out"]))
    for a in range(0, N, step):
        b = min(N, a + step)
        V = rht_from_signs(b - a, int(e["rot_out"]), neg[a:b] if neg is not None else None, hx.device)
        out[a:b] = unrotate_weight(Wr[a:b].to(hx.device), U_id, V)
    return out


def _decode_packed_batch(
    hx: HxFile,
    items: list[tuple[int, str]],
    *,
    device: torch.device,
    chunk: int = 32,
):
    """Yield ``(e, tname, Wr)`` for packed experts sharing ``(code, N, K, V, centre, unit)`` decoded in GPU batches."""
    if not items:
        return
    e0 = hx.entry(items[0][1])
    N, K = int(e0["shape"][0]), int(e0["shape"][1])
    L, kS, V = int(e0["L"]), int(e0["kS"]), int(e0["V"])
    centre, unit = float(e0["centre"]), float(e0["unit"])
    cc = hx._cc(e0["code"], V=V, centre=centre)
    c32 = torch.tensor(centre, dtype=torch.float32, device=device)
    u32 = torch.tensor(unit, dtype=torch.float32, device=device)
    for start in range(0, len(items), chunk):
        sub = items[start : start + chunk]
        M = len(sub)
        raw_all = np.concatenate([hx._raw(tn, "streams").view("<u4") for _, tn in sub])
        s_all = torch.stack([hx._fp16(tn, "s_row") for _, tn in sub], dim=0).to(device).float().unsqueeze(-1)
        if cc.pm.is_split:
            st = split_streams_to_states(raw_all, cc, M * N, K, sub[0][1], device=device)
        else:
            st = streams_to_states(raw_all, L, kS, V, M * N, K, device=device)
        q = untile(cc.qbytes_cpu(st)).reshape(M, N, K)
        Wr = ((q.float() - c32) * u32) * s_all
        del st, q, s_all
        for idx, (e_idx, tn) in enumerate(sub):
            yield e_idx, tn, Wr[idx]
        del Wr


def _apply_hx_layer(
    arch,
    layer,
    layer_idx: int,
    hx: HxFile,
    lin_names: dict,
    *,
    activation: str = "a8",
    skipped_tables: list[str] | None = None,
) -> tuple[int, int]:
    """Overwrite quantized weights in decoder ``layer`` from ``hx``.

    Under ``activation="a8"`` (FORMAT.md §9.2), rotated packed/plain8 matrices (``rot_in > 1``)
    are loaded in their input-rotated basis ``W_c`` (with exact BF16 ``hi/lo`` split when running
    in BF16) and paired with per-token rotated INT8 activation quantization.
    Returns ``(tensors_applied, a8_matrices_bound)``.
    """
    params = dict(layer.named_parameters())
    modules = dict(layer.named_modules())
    inv_local, renames = build_ckpt_local_inv(arch.st if hasattr(arch, "st") else None)
    use_a8 = activation == "a8"
    applied = 0
    a8_bound = 0

    for (li, short_name), tname in sorted(lin_names.items()):
        if li != layer_idx:
            continue
        if hx.entry(tname).get("role") == "table":
            # Host-side n-gram tables (PLE / Engram) are gathered on host via ple_cache, not layer parameters
            if skipped_tables is not None and tname not in skipped_tables:
                skipped_tables.append(tname)
            continue
        candidates = candidate_param_keys(short_name, inv_local, renames)
        target_key = next((c for c in candidates if c in params), None)
        if target_key is None:
            raise EvalError(
                f"Layer {layer_idx}: quantized tensor {tname!r} (short={short_name!r}) "
                f"does not match any parameter on {type(layer).__name__}"
            )
        p = params[target_key]
        mod_path = target_key[: -len(".weight")] if target_key.endswith(".weight") else target_key
        mod = modules.get(mod_path)
        u_in = _input_rht(hx, tname, p.device) if use_a8 else None
        if u_in is not None and type(mod) is nn.Linear:
            w = _weight_in_rotated(hx, tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            w_hi = w.to(device=p.device, dtype=p.dtype)
            w_lo = (w.to(device=p.device, dtype=torch.float32) - w_hi.float()).to(torch.bfloat16) if p.dtype == torch.bfloat16 else None
            p.data.copy_(w_hi)
            _bind_a8_linear(mod, u_in, w_lo=w_lo)
            a8_bound += 1
        else:
            w = hx.weight(tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            p.data.copy_(w.to(device=p.device, dtype=p.dtype))
            if u_in is not None and isinstance(mod, nn.Module):
                _attach_a8_input_hook(mod, u_in)
                a8_bound += 1
        applied += 1

    ex_map = hx._experts.get(layer_idx)
    if ex_map is not None:
        ex_mod = arch.experts(layer)
        if ex_mod is None:
            raise EvalError(f"Layer {layer_idx}: FITQ file contains routed experts but model layer has none")
        E = len(ex_map)
        p_gu = ex_mod.gate_up_proj
        p_dn = ex_mod.down_proj
        # When experts are CPU-offloaded (--offload-experts), p_gu/p_dn live on CPU while hidden_states run on arch.dev.
        # Keep A8 input RHTs (shared_u_gu / u_gu_list / u_dn_list) on the execution device, not p_all.device!
        raw_exec_dev = getattr(arch, "dev", None)
        exec_dev = torch.device(raw_exec_dev) if raw_exec_dev is not None else p_gu.device
        gu_lo = torch.zeros_like(p_gu.data) if (use_a8 and p_gu.dtype == torch.bfloat16) else None
        dn_lo = torch.zeros_like(p_dn.data) if (use_a8 and p_dn.dtype == torch.bfloat16) else None
        u_gu_list: list[RHT | None] = [None] * E
        u_dn_list: list[RHT | None] = [None] * E
        u_cache: dict[tuple[str, int, str], RHT] = {}
        u_id_cache: dict[tuple[int, str], RHT] = {}
        gu_keys: set[tuple[str, int, str] | None] = set()
        any_ex_a8 = False

        def _get_u_id(k_dim: int, dev_: torch.device) -> RHT:
            id_key = (k_dim, str(dev_))
            u0 = u_id_cache.get(id_key)
            if u0 is None:
                u0 = rht_from_signs(k_dim, 1, None, dev_)
                u_id_cache[id_key] = u0
            return u0

        def _get_u_in(ent_: dict, dev_: torch.device) -> tuple[tuple[str, int, str], RHT]:
            rot_in_ = int(ent_["rot_in"])
            ckey_ = (str(ent_["sign_in"]), rot_in_, str(dev_))
            u_obj_ = u_cache.get(ckey_)
            if u_obj_ is None:
                u_obj_ = RHT.from_signs(hx.signs(ent_["sign_in"]), rot_in_, device=dev_)
                u_cache[ckey_] = u_obj_
            return ckey_, u_obj_

        def _store_expert(
            e_idx: int,
            kind_: str,
            w_e: torch.Tensor,
            p_all: torch.nn.Parameter,
            lo_all: torch.Tensor | None,
            is_a8_ex: bool,
        ) -> None:
            nonlocal applied
            if tuple(w_e.shape) != tuple(p_all.shape[1:]):
                raise EvalError(
                    f"Layer {layer_idx}: expert {e_idx} {kind_} shape mismatch: "
                    f"FITQ {tuple(w_e.shape)} != model {tuple(p_all.shape[1:])}"
                )
            w_hi_e = w_e.to(device=p_all.device, dtype=p_all.dtype)
            p_all.data[e_idx].copy_(w_hi_e)
            if lo_all is not None and is_a8_ex:
                lo_all[e_idx].copy_(
                    (w_e.to(device=p_all.device, dtype=torch.float32) - w_hi_e.float()).to(torch.bfloat16)
                )
            applied += 1

        for kind, p_all, lo_all, u_list, is_gu in (
            ("gate_up", p_gu, gu_lo, u_gu_list, True),
            ("down", p_dn, dn_lo, u_dn_list, False),
        ):
            packed_groups: dict[tuple, list[tuple[int, str]]] = {}
            other_items: list[tuple[int, str]] = []
            for e in range(E):
                tn = ex_map[e][kind]
                ent = hx.entry(tn)
                N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                if p_all.device.type == "cuda" and ent["kind"] == "packed" and N_e * K_e <= ROW_CHUNK_ABOVE:
                    gkey = (str(ent["code"]), N_e, K_e, int(ent["V"]), float(ent["centre"]), float(ent["unit"]))
                    packed_groups.setdefault(gkey, []).append((e, tn))
                else:
                    other_items.append((e, tn))

            def _finish_expert(e_i: int, ent_i: dict, w_e: torch.Tensor, is_a8_ex: bool, ckey=None, u_obj=None) -> None:
                nonlocal any_ex_a8, a8_bound
                if is_a8_ex:
                    u_list[e_i] = u_obj
                    if is_gu:
                        gu_keys.add(ckey)
                    any_ex_a8 = True
                    a8_bound += 1
                elif is_gu:
                    gu_keys.add(None)
                _store_expert(e_i, kind, w_e, p_all, lo_all, is_a8_ex)

            for items in packed_groups.values():
                for e, tn, Wr in _decode_packed_batch(hx, items, device=p_all.device):
                    ent = hx.entry(tn)
                    N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                    rot_in, rot_out = int(ent.get("rot_in", 1)), int(ent.get("rot_out", 1))
                    neg = unpack_signs(hx._raw(tn, "out_signs"), N_e, tn) if rot_out > 1 else None
                    V = rht_from_signs(N_e, rot_out, neg, p_all.device)
                    if use_a8 and rot_in > 1:
                        ckey, u_obj = _get_u_in(ent, exec_dev)
                        w_e = unrotate_weight(Wr, _get_u_id(K_e, p_all.device), V)
                        _finish_expert(e, ent, w_e, True, ckey, u_obj)
                    else:
                        U = _get_u_in(ent, p_all.device)[1] if rot_in > 1 else _get_u_id(K_e, p_all.device)
                        _finish_expert(e, ent, unrotate_weight(Wr, U, V), False)

            for e, tn in other_items:
                ent = hx.entry(tn)
                if use_a8 and ent["kind"] in MATRIX_KINDS and int(ent.get("rot_in", 1)) > 1:
                    ckey, u_obj = _get_u_in(ent, exec_dev)
                    _finish_expert(e, ent, _weight_in_rotated(hx, tn), True, ckey, u_obj)
                else:
                    _finish_expert(e, ent, hx.weight(tn), False)

        if use_a8 and any_ex_a8:
            only_key = next(iter(gu_keys)) if len(gu_keys) == 1 else None
            shared_u_gu = u_cache[only_key] if only_key is not None else None
            _bind_a8_experts(ex_mod, u_gu_list, u_dn_list, shared_u_gu, gu_lo=gu_lo, dn_lo=dn_lo)

    return applied, a8_bound


def _run_batched_embed(
    arch,
    ids: torch.Tensor,
    batch_size: int,
    *,
    row_lens: list[int] | None = None,
) -> torch.Tensor:
    out: torch.Tensor | None = None
    n, s_max = int(ids.shape[0]), int(ids.shape[1])
    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        b_len = min(s_max, max(row_lens[i:j])) if row_lens is not None else s_max
        yb = arch.embed(ids[i:j, :b_len]).cpu()
        if out is None:
            out = torch.zeros((n, s_max, *yb.shape[2:]), dtype=yb.dtype, device="cpu")
        out[i:j, :b_len].copy_(yb)
    assert out is not None
    return out


def _run_batched_layer(
    arch,
    layer,
    layer_idx: int,
    h_buf: torch.Tensor,
    ids: torch.Tensor,
    batch_size: int,
    *,
    app: int | None,
    takes_app: bool,
    row_lens: list[int] | None = None,
) -> torch.Tensor:
    """Run ``layer`` over hidden states (GPU-resident when VRAM allows, else CPU) in batches, trimming
    each batch to its max valid row length, updating in-place when shape/dtype match, and automatically
    halving batch size or spilling storage to CPU on CUDA OOM."""
    n, s_max = int(h_buf.shape[0]), int(h_buf.shape[1])
    store_dev = h_buf.device
    out: torch.Tensor | None = None
    cur_bs = max(1, int(batch_size))
    i = 0
    while i < n:
        j = min(n, i + cur_bs)
        b_len = min(s_max, max(row_lens[i:j])) if row_lens is not None else s_max
        xb = h_buf[i:j, :b_len] if store_dev == arch.dev else h_buf[i:j, :b_len].to(arch.dev)
        ib = ids[i:j, :b_len]
        try:
            if takes_app:
                yb = arch.run_layer(layer, layer_idx, xb, ib, app=app)
            else:
                yb = arch.run_layer(layer, layer_idx, xb, ib)
        except torch.cuda.OutOfMemoryError:
            del xb
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            torch.cuda.empty_cache()
            continue
        del xb
        if out is None:
            if yb.shape[2:] == h_buf.shape[2:] and yb.dtype == h_buf.dtype:
                out = h_buf
            else:
                try:
                    out = torch.zeros((n, s_max, *yb.shape[2:]), dtype=yb.dtype, device=store_dev)
                except torch.cuda.OutOfMemoryError:
                    store_dev = torch.device("cpu")
                    torch.cuda.empty_cache()
                    out = torch.zeros((n, s_max, *yb.shape[2:]), dtype=yb.dtype, device=store_dev)
        if store_dev != yb.device:
            yb = yb.to(store_dev)
        out[i:j, :b_len].copy_(yb)
        del yb
        i = j
    assert out is not None
    return out


def _compute_logit_tensors(
    orig_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    hc_threshold: float = DEFAULT_HC_THRESHOLD,
    return_top1_prob: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute per-token metric tensors on-device (zero per-chunk GPU->CPU syncs).

    Computes both forward KL ``D_KL(P || Q)`` and exact full-vocab reverse KL
    ``D_KL(Q || P)`` from the same ``log_p`` / ``log_q`` tensors with zero extra forward passes.
    When ``mask`` (1D bool ``[T]``) is provided, masked-out positions (``False``) are zeroed and
    excluded from finiteness/non-negativity checks so padded or non-scored tokens cannot corrupt metrics.
    When ``return_top1_prob=True``, appends the original top-1 probability tensor as a 10th element.
    """
    if orig_logits.shape != quant_logits.shape:
        raise EvalError(f"Logit shape mismatch: orig {tuple(orig_logits.shape)} != quant {tuple(quant_logits.shape)}")
    if orig_logits.dim() != 2 or orig_logits.shape[0] == 0:
        raise EvalError(f"Expected non-empty 2D logits [T, V], got {tuple(orig_logits.shape)}")

    m_dev: torch.Tensor | None = None
    if mask is not None:
        m_dev = mask.to(device=orig_logits.device, dtype=torch.bool).reshape(-1)
        if m_dev.shape[0] != orig_logits.shape[0]:
            raise EvalError(f"Mask length {m_dev.shape[0]} != logit rows {orig_logits.shape[0]}")

    if m_dev is not None:
        fin_row = torch.isfinite(orig_logits).all(dim=-1) & torch.isfinite(quant_logits).all(dim=-1)
        fin_ok = torch.where(m_dev, fin_row, torch.ones_like(fin_row)).all()
    else:
        fin_ok = torch.isfinite(orig_logits).all() & torch.isfinite(quant_logits).all()
    log_p = F.log_softmax(orig_logits.float(), dim=-1)
    log_q = F.log_softmax(quant_logits.float(), dim=-1)
    p = log_p.exp()
    q = log_q.exp()

    kl_raw = (p * (log_p - log_q)).sum(dim=-1)
    rev_kl_raw = (q * (log_q - log_p)).sum(dim=-1)
    if m_dev is not None:
        val_ok = (
            torch.isfinite(kl_raw)
            & torch.isfinite(rev_kl_raw)
            & (kl_raw >= -1e-3)
            & (rev_kl_raw >= -1e-3)
        )
        neg_ok = torch.where(m_dev, val_ok, torch.ones_like(m_dev)).all()
    else:
        neg_ok = (
            torch.isfinite(kl_raw).all()
            & torch.isfinite(rev_kl_raw).all()
            & (kl_raw.min() >= -1e-3)
            & (rev_kl_raw.min() >= -1e-3)
        )
    kl_tok = kl_raw.clamp_min(0.0)
    rev_kl_tok = rev_kl_raw.clamp_min(0.0)

    orig_top1_val, orig_top1_idx = p.max(dim=-1)
    quant_top1_idx = log_q.argmax(dim=-1)
    top1_hit_tok = orig_top1_idx == quant_top1_idx

    k5 = min(5, log_q.shape[-1])
    quant_top5_idx = log_q.topk(k5, dim=-1).indices
    top5_hit_tok = (quant_top5_idx == orig_top1_idx.unsqueeze(-1)).any(dim=-1)

    hc_mask = orig_top1_val >= hc_threshold
    hc_flip_tok = hc_mask & (~top1_hit_tok)

    targets = target_ids.to(device=log_p.device, dtype=torch.long)
    nll_orig_tok = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll_quant_tok = -log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    if m_dev is not None:
        z_f = torch.zeros_like(kl_tok)
        kl_tok = torch.where(m_dev, kl_tok, z_f)
        rev_kl_tok = torch.where(m_dev, rev_kl_tok, z_f)
        top1_hit_tok = top1_hit_tok & m_dev
        top5_hit_tok = top5_hit_tok & m_dev
        hc_mask = hc_mask & m_dev
        hc_flip_tok = hc_flip_tok & m_dev
        nll_orig_tok = torch.where(m_dev, nll_orig_tok, z_f)
        nll_quant_tok = torch.where(m_dev, nll_quant_tok, z_f)
        orig_top1_val = torch.where(m_dev, orig_top1_val, z_f)

    ok = fin_ok & neg_ok
    if return_top1_prob:
        return (
            kl_tok, rev_kl_tok, top1_hit_tok, top5_hit_tok,
            hc_mask, hc_flip_tok, nll_orig_tok, nll_quant_tok, ok, orig_top1_val,
        )
    return kl_tok, rev_kl_tok, top1_hit_tok, top5_hit_tok, hc_mask, hc_flip_tok, nll_orig_tok, nll_quant_tok, ok


def compute_logit_metrics(
    orig_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    hc_threshold: float = 0.90,
) -> dict:
    """Compute exact fp32 next-token forward/reverse KL, top-1/top-5 match, high-confidence flips, and NLL sums."""
    if orig_logits.shape != quant_logits.shape:
        raise EvalError(f"Logit shape mismatch: orig {tuple(orig_logits.shape)} != quant {tuple(quant_logits.shape)}")
    if orig_logits.dim() != 2 or orig_logits.shape[0] == 0:
        raise EvalError(f"Expected non-empty 2D logits [T, V], got {tuple(orig_logits.shape)}")
    if not bool(torch.isfinite(orig_logits).all()):
        raise EvalError("Non-finite (NaN/Inf) logits produced by original model")
    if not bool(torch.isfinite(quant_logits).all()):
        raise EvalError("Non-finite (NaN/Inf) logits produced by quantized model")

    kl_t, rkl_t, t1_t, t5_t, hcm_t, hcf_t, no_t, nq_t, ok = _compute_logit_tensors(
        orig_logits, quant_logits, target_ids, hc_threshold=hc_threshold
    )
    if not bool(ok.item()):
        raise EvalError("Unexpected negative or non-finite KL divergence")

    kl_np, rev_kl_np = kl_t.detach().cpu().numpy().astype(np.float64), rkl_t.detach().cpu().numpy().astype(np.float64)
    top1_np, top5_np = t1_t.detach().cpu().numpy().astype(np.bool_), t5_t.detach().cpu().numpy().astype(np.bool_)
    hc_mask_np, hc_flip_np = hcm_t.detach().cpu().numpy().astype(np.bool_), hcf_t.detach().cpu().numpy().astype(np.bool_)
    nll_o_np, nll_q_np = no_t.detach().cpu().numpy().astype(np.float64), nq_t.detach().cpu().numpy().astype(np.float64)
    return {
        "kl_per_token": kl_np, "rev_kl_per_token": rev_kl_np,
        "top1_per_token": top1_np, "top5_per_token": top5_np,
        "hc_mask_per_token": hc_mask_np, "hc_flip_per_token": hc_flip_np,
        "nll_orig_per_token": nll_o_np, "nll_quant_per_token": nll_q_np,
        "n_tokens": int(orig_logits.shape[0]),
        "top1_hits": int(top1_np.sum()), "top5_hits": int(top5_np.sum()),
        "hc_total": int(hc_mask_np.sum()), "hc_flips": int(hc_flip_np.sum()),
        "nll_orig_sum": float(nll_o_np.sum()), "nll_quant_sum": float(nll_q_np.sum()),
    }


def _summarize_token_slice(
    kl: np.ndarray,
    top1: np.ndarray,
    top5: np.ndarray,
    hc_mask: np.ndarray,
    hc_flip: np.ndarray,
    nll_orig: np.ndarray,
    nll_quant: np.ndarray,
    *,
    rev_kl: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    hc_threshold: float = 0.90,
) -> dict:
    """Summarize exact distribution metrics over any 1D or 2D slice of per-token arrays."""
    def _flat(arr: np.ndarray) -> np.ndarray:
        f = arr.reshape(-1)
        return f[m_flat] if m_flat is not None else f

    m_flat = mask.reshape(-1).astype(np.bool_, copy=False) if mask is not None else None
    kl_flat = _flat(kl)
    rev_kl_flat = _flat(rev_kl) if rev_kl is not None else None
    top1_flat, top5_flat = _flat(top1), _flat(top5)
    hc_mask_flat, hc_flip_flat = _flat(hc_mask), _flat(hc_flip)
    nll_o_flat, nll_q_flat = _flat(nll_orig), _flat(nll_quant)
    n_tokens = int(kl_flat.size)
    if n_tokens <= 0:
        raise EvalError("Zero tokens evaluated in metric slice")
    kl_mean, kl_p95, kl_p99, kl_max = float(kl_flat.mean()), float(np.percentile(kl_flat, 95)), float(np.percentile(kl_flat, 99)), float(kl_flat.max())
    top1_hits, top5_hits = int(top1_flat.sum()), int(top5_flat.sum())
    hc_total, hc_flips = int(hc_mask_flat.sum()), int(hc_flip_flat.sum())
    ppl_orig = float(math.exp(min(float(nll_o_flat.sum()) / n_tokens, 80.0)))
    ppl_quant = float(math.exp(min(float(nll_q_flat.sum()) / n_tokens, 80.0)))
    checks: list[tuple[str, float]] = [
        ("kl_mean", kl_mean), ("kl_p95", kl_p95), ("kl_p99", kl_p99), ("kl_max", kl_max),
        ("ppl_orig", ppl_orig), ("ppl_quant", ppl_quant),
    ]
    rev_extra: dict[str, float] = {}
    if rev_kl_flat is not None:
        rev_extra = {
            "rev_kl_mean": float(rev_kl_flat.mean()),
            "rev_kl_p95": float(np.percentile(rev_kl_flat, 95)),
            "rev_kl_p99": float(np.percentile(rev_kl_flat, 99)),
            "rev_kl_max": float(rev_kl_flat.max()),
        }
        checks.extend(rev_extra.items())
    for name, val in checks:
        if not math.isfinite(val):
            raise EvalError(f"Non-finite evaluation metric {name}={val!r}")
    return {
        "tokens_evaluated": n_tokens, "kl_mean": kl_mean, "kl_p95": kl_p95, "kl_p99": kl_p99, "kl_max": kl_max,
        **rev_extra,
        "top1_match": top1_hits / n_tokens, "top5_match": top5_hits / n_tokens,
        "hc_threshold": hc_threshold, "hc_total": hc_total, "hc_flips": hc_flips,
        "hc_flip_rate": (hc_flips / hc_total) if hc_total > 0 else 0.0,
        "ppl_orig": ppl_orig, "ppl_quant": ppl_quant, "delta_ppl": ppl_quant - ppl_orig,
        "rel_delta_ppl_pct": (100.0 * (ppl_quant - ppl_orig) / ppl_orig) if ppl_orig > 0 else 0.0,
    }


def _position_buckets(pred_len: int) -> list[tuple[str, int, int]]:
    """Return active long-context position buckets when pred_len exceeds 2,048 tokens."""
    if pred_len <= 2048:
        return []
    out: list[tuple[str, int, int]] = []
    for label, lo, hi in _POSITION_BUCKETS:
        if lo >= pred_len:
            break
        out.append((label, lo, min(hi, pred_len)))
    return out


def _select_teacher_noise_indices(
    n_rows: int,
    row_categories: list[str] | None,
    max_rows: int = DEFAULT_TEACHER_NOISE_ROWS,
) -> list[int]:
    """Deterministically pick up to ``max_rows`` row indices balanced round-robin across domains."""
    cap = min(max(0, int(max_rows)), int(n_rows))
    if cap <= 0:
        return []
    if not isinstance(row_categories, list) or len(row_categories) < n_rows:
        return list(range(cap))
    return sorted(stratified_row_indices([str(row_categories[i]) for i in range(n_rows)], cap))


def _safe_kl_ratio(kl_quant: float, kl_floor: float) -> float | None:
    if not (math.isfinite(kl_quant) and math.isfinite(kl_floor)) or kl_floor < 1e-6:
        return None
    return round(float(kl_quant) / float(kl_floor), 3)


def _summarize_domain_macro(dom_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Equal-weight macro average across domains in ``dom_map``."""
    keys = sorted(dom_map.keys())
    vals = [dom_map[k] for k in keys]
    n = float(len(vals))
    out: dict[str, Any] = {
        "domains": keys,
        "domain_count": len(keys),
        "kl_mean": float(sum(float(v["kl_mean"]) for v in vals) / n),
        "kl_macro_mean": float(sum(float(v["kl_macro_mean"]) for v in vals) / n),
        "top1_match": float(sum(float(v["top1_match"]) for v in vals) / n),
    }
    if all(isinstance(v.get("rev_kl_mean"), (int, float)) for v in vals):
        out["rev_kl_mean"] = float(sum(float(v["rev_kl_mean"]) for v in vals) / n)
    if all(isinstance(v.get("rev_kl_macro_mean"), (int, float)) for v in vals):
        out["rev_kl_macro_mean"] = float(sum(float(v["rev_kl_macro_mean"]) for v in vals) / n)
    return out


def _score_logit_pair(
    arch,
    h_ref: torch.Tensor,
    h_cmp: torch.Tensor,
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    score_mask_np: np.ndarray,
    ref_head: torch.Tensor,
    cmp_head: torch.Tensor,
    *,
    eff_bs: int,
    logit_chunk: int,
    dev: torch.device,
    row_lens: list[int] | None = None,
    cmp_head_u: RHT | None = None,
    return_top1_prob: bool = False,
    err_label: str = "logit evaluation",
) -> dict[str, np.ndarray]:
    """Stream final-norm + head logits and return 2D per-token metric arrays for a ``(ref, cmp)`` hidden pair."""
    n_rows, s_len = int(ids.shape[0]), int(ids.shape[1])
    pred_len = s_len - 1
    out: dict[str, np.ndarray] = {
        "kl": np.zeros((n_rows, pred_len), dtype=np.float64),
        "rev_kl": np.zeros((n_rows, pred_len), dtype=np.float64),
        "top1": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "top5": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "hc_mask": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "hc_flip": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "nll_o": np.zeros((n_rows, pred_len), dtype=np.float64),
        "nll_q": np.zeros((n_rows, pred_len), dtype=np.float64),
    }
    if return_top1_prob:
        out["top1_prob"] = np.zeros((n_rows, pred_len), dtype=np.float32)

    for r0 in range(0, n_rows, eff_bs):
        r1 = min(n_rows, r0 + eff_bs)
        b_len = min(s_len, max(row_lens[r0:r1])) if row_lens is not None else s_len
        b_pred = b_len - 1
        active_idx = torch.nonzero(score_mask[r0:r1, :b_pred].reshape(-1), as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            continue
        ref_f = arch.final(h_ref[r0:r1, :b_len])[:, :b_pred, :]
        cmp_f = arch.final(h_cmp[r0:r1, :b_len])[:, :b_pred, :]
        ref_flat = ref_f.reshape(-1, ref_f.shape[-1])
        cmp_flat = cmp_f.reshape(-1, cmp_f.shape[-1])
        tgt_flat = ids[r0:r1, 1:b_len].reshape(-1)
        ref_act = ref_flat.index_select(0, active_idx.to(device=ref_flat.device))
        cmp_act = cmp_flat.index_select(0, active_idx.to(device=cmp_flat.device))
        tgt_act = tgt_flat.index_select(0, active_idx.to(device=tgt_flat.device))
        total_b = int(ref_act.shape[0])
        cols: dict[str, list[torch.Tensor]] = {k: [] for k in out}
        b_ok = torch.tensor(True, device=dev)
        for c0 in range(0, total_b, logit_chunk):
            c1 = min(total_b, c0 + logit_chunk)
            ol = arch.logits(ref_act[c0:c1], ref_head).float()
            if cmp_head_u is not None:
                a_h, sc_h = quantize_activation_a8(cmp_act[c0:c1], cmp_head_u)
                ql = arch.logits(a_h * sc_h, cmp_head).float()
            else:
                ql = arch.logits(cmp_act[c0:c1], cmp_head).float()
            res = _compute_logit_tensors(ol, ql, tgt_act[c0:c1], return_top1_prob=return_top1_prob)
            kt, rkt, t1, t5, hm, hf, no, nq, cok = res[:9]
            for k_arr, ten in (
                ("kl", kt), ("rev_kl", rkt), ("top1", t1), ("top5", t5),
                ("hc_mask", hm), ("hc_flip", hf), ("nll_o", no), ("nll_q", nq),
            ):
                cols[k_arr].append(ten)
            if return_top1_prob:
                cols["top1_prob"].append(res[9])
            b_ok = b_ok & cok
        if not bool(b_ok.item()):
            raise EvalError(f"Non-finite or invalid negative KL divergence encountered in {err_label}")
        bm_2d = score_mask_np[r0:r1, :b_pred]
        for k_arr, buf in out.items():
            buf[r0:r1, :b_pred][bm_2d] = torch.cat(cols[k_arr]).detach().cpu().numpy().astype(buf.dtype)
    return out


def _summarize_row_group(
    idx: np.ndarray,
    scored: dict[str, np.ndarray],
    score_mask_np: np.ndarray,
    row_counts: np.ndarray,
    *,
    hc_thr: float = DEFAULT_HC_THRESHOLD,
) -> dict[str, Any]:
    if abs(hc_thr - DEFAULT_HC_THRESHOLD) < 1e-9:
        hcm, hcf = scored["hc_mask"][idx], scored["hc_flip"][idx]
    else:
        hcm = (scored["top1_prob"][idx] >= hc_thr) & score_mask_np[idx]
        hcf = hcm & (~scored["top1"][idx])
    res = _summarize_token_slice(
        scored["kl"][idx], scored["top1"][idx], scored["top5"][idx], hcm, hcf,
        scored["nll_o"][idx], scored["nll_q"][idx],
        rev_kl=scored["rev_kl"][idx], mask=score_mask_np[idx], hc_threshold=hc_thr,
    )
    act = idx[row_counts[idx] > 0]
    row_kl = (scored["kl"][act] * score_mask_np[act]).sum(axis=1) / row_counts[act]
    row_rkl = (scored["rev_kl"][act] * score_mask_np[act]).sum(axis=1) / row_counts[act]
    res["kl_macro_mean"] = float(row_kl.mean())
    res["rev_kl_macro_mean"] = float(row_rkl.mean())
    res["rows"] = int(idx.size)
    res["doc_count"] = int(act.size)
    res["eff_n"] = float(_kish_eff_n(row_counts[act]))
    res["low_sample_warning"] = bool(res["tokens_evaluated"] < LOW_DOMAIN_TOKENS)
    return res


@torch.no_grad()
def evaluate_checkpoint(
    orig_model: str | Path,
    quant_model: str | Path,
    text_specs: list[str],
    *,
    rows: int | None = None,
    preset: str | None = None,
    seq_len: int = 2048,
    batch_size: int | None = None,
    logit_chunk: int = 256,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    activation: str = "a8",
    device: str = "auto",
    dtype: str = "bf16",
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
    tokenizer: Any = None,
    teacher_noise: bool = True,
    teacher_noise_rows: int = DEFAULT_TEACHER_NOISE_ROWS,
    quiet: bool = False,
) -> dict:
    """Run layer-by-layer streaming evaluation of ``quant_model`` vs. ``orig_model``."""
    t0 = time.time()
    eff_rows = resolve_eval_rows(rows, preset)
    activation = str(activation).strip().lower()
    if activation not in ACTIVATION_ROUTES:
        raise EvalError(f"Unsupported activation route {activation!r}: expected one of {ACTIVATION_ROUTES}")
    score_mode = str(score_tokens).strip().lower()
    if score_mode not in SCORE_TOKEN_MODES:
        raise EvalError(f"Unsupported --score-tokens mode {score_tokens!r}: expected one of {SCORE_TOKEN_MODES}")
    if trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"

    try:
        orig_dir = resolve_model_dir(orig_model)
    except PlanError as e:
        raise EvalError(str(e)) from None

    quant_path = resolve_weights_path(quant_model)
    if not quant_path.is_file():
        raise EvalError(f"FITQ weights file not found: {quant_path}")

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(dev_str)
    dt = torch.bfloat16 if dtype == "bf16" else torch.float32

    ids, valid_mask, score_mask, text_info = _load_eval_tokens(
        text_specs,
        orig_dir,
        max_rows=eff_rows,
        seq_len=seq_len,
        domain_weights=domain_weights,
        score_tokens=score_mode,
        trust_remote_code=trust_remote_code,
        tokenizer=tokenizer,
    )
    eff_bs = _effective_batch_size(batch_size, int(ids.shape[1]), device=dev)

    from fitq.convert.arch import load_arch

    arch = load_arch(orig_dir, device=dev, dtype=dt, settings=model_settings)
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    schedule = list(getattr(arch, "schedule", [(l, 0) for l in range(arch.n_layers)]))

    if not quiet:
        doc_tag = "unpacked-single-doc" if text_info.get("unpacked_single_doc") else "prepacked"
        print(
            f"[fitq eval] orig={orig_dir.name} quant={quant_path.name} "
            f"rows={text_info['rows']} seq_len={text_info['seq_len']} batch_size={eff_bs} "
            f"scored={text_info['scored_tokens']:,}/{text_info['total_valid_tokens']:,} "
            f"score_tokens={text_info['score_tokens_mode']} ({doc_tag}) "
            f"activation={activation} device={dev_str} dtype={dtype}",
            flush=True,
        )

    tensors_applied = 0
    a8_matrices = 0
    skipped_tables: list[str] = []
    eval_warnings: list[str] = []
    if not text_info.get("unpacked_single_doc", False):
        msg = (
            "Evaluating pre-packed token tensor (not raw documents): cross-document stitching and "
            "system/user prompt tokens are not masked, which can inflate KL on chat or hybrid linear-attention/SSM "
            "models. Pass raw .jsonl/.txt for clean single-document assistant-token evaluation."
        )
        eval_warnings.append(msg)
        if not quiet:
            print(f"WARNING: {msg}", file=sys.stderr)
    skipped_na = int(text_info.get("skipped_no_asst_docs") or 0)
    if skipped_na > 0:
        msg = (
            f"Skipped {skipped_na} chat document(s) whose prompt exceeded --seq-len {seq_len} "
            "(leaving 0 assistant tokens inside the window; increase --seq-len to include them)."
        )
        eval_warnings.append(msg)
        if not quiet:
            print(f"WARNING: {msg}", file=sys.stderr)
    trunc_lc = int(text_info.get("truncated_long_context_docs") or 0)
    if trunc_lc > 0:
        msg = (
            f"Truncated {trunc_lc} long_context document(s) to --seq-len {seq_len} "
            "(pass --seq-len 8192 or 16384 to evaluate full long-context spans)."
        )
        eval_warnings.append(msg)
        if not quiet:
            print(f"WARNING: {msg}", file=sys.stderr)

    raw_row_lens = text_info.get("row_lengths")
    row_lens: list[int] = (
        [int(x) for x in raw_row_lens]
        if isinstance(raw_row_lens, list) and len(raw_row_lens) == int(ids.shape[0])
        else [int(ids.shape[1])] * int(ids.shape[0])
    )
    with HxFile(quant_path, device=dev) as hx:
        in_sample_warning = _check_calib_overlap(
            quant_path,
            text_info["sha256"],
            ids_sha256=text_info.get("ids_sha256"),
            trimmed_ids_sha256=text_info.get("trimmed_ids_sha256"),
            hx_meta=hx.header.get("meta"),
        )
        if in_sample_warning and not quiet:
            print(
                "WARNING: evaluation text hash matches the checkpoint's calibration text "
                "(results are in-sample, not held-out).",
                file=sys.stderr,
            )
        lin_names = hx.linear_names()

        # 1. Embeddings (original vs. quantized)
        orig_h = _run_batched_embed(arch, ids, eff_bs, row_lens=row_lens)
        embed_tname = lin_names.get((-1, "embed_tokens"))
        if embed_tname is None and arch.st.embedding_name in hx.tensors:
            if hx.entry(arch.st.embedding_name)["kind"] != "exact":
                embed_tname = arch.st.embedding_name
        q_embed_w = None
        if embed_tname is not None:
            q_embed_w = hx.weight(embed_tname).to(device=arch.dev, dtype=arch.dtype)
            orig_embed_w = arch.embed_w
            try:
                arch.embed_w = q_embed_w
                quant_h = _run_batched_embed(arch, ids, eff_bs, row_lens=row_lens)
            finally:
                arch.embed_w = orig_embed_w
            tensors_applied += 1
        else:
            quant_h = orig_h.clone()

        # Keep hidden states resident on GPU when VRAM headroom is ample (eliminating 2*L CPU<->GPU copies).
        # Account for looped-architecture state expansion (e.g. packed block history) so long-context runs never OOM.
        if dev.type == "cuda":
            state_mult = max(1, int(getattr(arch, "final_blocks", 1)) + 4) if hasattr(arch, "final_blocks") else 1
            h_bytes = int(orig_h.numel()) * int(orig_h.element_size()) * state_mult
            if 2 * h_bytes <= int(_free_vram_bytes(dev) * 0.15):
                orig_h = orig_h.to(dev)
                quant_h = quant_h.to(dev)

        # Optional (opt-out) teacher BF16 self-noise floor: runs unquantized orig at bs=1 on a stratified
        # subset while each orig layer is already resident (zero extra disk reads), measuring orig(bs=1) vs orig(eff_bs).
        noise_idx: list[int] = []
        noise_h: torch.Tensor | None = None
        noise_ids: torch.Tensor | None = None
        noise_row_lens: list[int] | None = None
        if bool(teacher_noise) and dtype == "bf16" and int(ids.shape[0]) >= 2 and eff_bs >= 2 and int(teacher_noise_rows) > 0:
            noise_idx = _select_teacher_noise_indices(
                int(ids.shape[0]), text_info.get("row_categories"), max_rows=int(teacher_noise_rows)
            )
            if noise_idx:
                noise_idx_t = torch.tensor(noise_idx, dtype=torch.long, device=orig_h.device)
                noise_h = orig_h.index_select(0, noise_idx_t).clone()
                noise_ids = ids[noise_idx].contiguous()
                noise_row_lens = [row_lens[i] for i in noise_idx]

        # 2. Decoder trunk (layer-by-layer; prefetches next uncached layer & caches repeated physical layers on looped models)
        seen_phys: set[int] = set()
        rem_uses = Counter(phys_l for phys_l, _ in schedule)
        max_cache_bytes = _loop_cache_budget_bytes() if any(v > 1 for v in rem_uses.values()) else 0
        orig_cache: dict[int, nn.Module] = {}
        quant_cache: dict[int, nn.Module] = {}
        cached_bytes = 0
        can_prefetch = (
            hasattr(arch, "read_layer")
            and "raw" in inspect.signature(arch.build_layer).parameters
        )
        prefetcher = (
            LayerPrefetcher(arch, read_threads=4, thread_prefix="eval-prefetch")
            if can_prefetch
            else None
        )

        def _next_uncached(after_step: int, *, skip_phys: int | None = None) -> int | None:
            for nxt_idx in range(after_step + 1, len(schedule)):
                nxt_l = schedule[nxt_idx][0]
                if (nxt_l in orig_cache and nxt_l in quant_cache) or nxt_l == skip_phys:
                    continue
                return nxt_l
            return None

        try:
            if prefetcher is not None:
                prefetcher.prefetch(_next_uncached(-1))
            for step_idx, (phys_l, _pass_idx) in enumerate(schedule):
                rem_uses[phys_l] -= 1
                keep_after = rem_uses[phys_l] > 0
                with _ple_ctx(arch, [phys_l], ids):
                    if phys_l in orig_cache and phys_l in quant_cache:
                        orig_layer = orig_cache[phys_l].to(dev)
                        orig_h = _run_batched_layer(
                            arch, orig_layer, phys_l, orig_h, ids, eff_bs,
                            app=step_idx, takes_app=takes_app, row_lens=row_lens,
                        )
                        if noise_h is not None and noise_ids is not None:
                            noise_h = _run_batched_layer(
                                arch, orig_layer, phys_l, noise_h, noise_ids, 1,
                                app=step_idx, takes_app=takes_app, row_lens=noise_row_lens,
                            )
                        if keep_after:
                            orig_layer.to("cpu")
                        else:
                            cached_bytes -= _module_bytes(orig_layer)
                            del orig_cache[phys_l], orig_layer
                        quant_layer = quant_cache[phys_l].to(dev)
                        quant_h = _run_batched_layer(
                            arch, quant_layer, phys_l, quant_h, ids, eff_bs,
                            app=step_idx, takes_app=takes_app, row_lens=row_lens,
                        )
                        if keep_after:
                            quant_layer.to("cpu")
                        else:
                            cached_bytes -= _module_bytes(quant_layer)
                            del quant_cache[phys_l], quant_layer
                        if not keep_after:
                            _maybe_clear_cuda(dev)
                        continue

                    skip_p = phys_l if (keep_after and max_cache_bytes > 0) else None
                    nxt_l = _next_uncached(step_idx, skip_phys=skip_p)
                    layer = prefetcher.build(phys_l, nxt_l) if prefetcher is not None else arch.build_layer(phys_l)
                    orig_h = _run_batched_layer(
                        arch, layer, phys_l, orig_h, ids, eff_bs,
                        app=step_idx, takes_app=takes_app, row_lens=row_lens,
                    )
                    if noise_h is not None and noise_ids is not None:
                        noise_h = _run_batched_layer(
                            arch, layer, phys_l, noise_h, noise_ids, 1,
                            app=step_idx, takes_app=takes_app, row_lens=noise_row_lens,
                        )
                    ex_mod_l = arch.experts(layer) if hasattr(arch, "experts") else None
                    has_offload = bool(ex_mod_l is not None and getattr(ex_mod_l, "_offload_experts", False))
                    lbytes = _module_bytes(layer) if (keep_after and max_cache_bytes > 0 and not has_offload) else 0
                    will_cache = (
                        keep_after
                        and not has_offload
                        and max_cache_bytes > 0
                        and (cached_bytes + 2 * lbytes <= max_cache_bytes)
                    )
                    if will_cache:
                        orig_cpu = copy.deepcopy(layer).to("cpu")
                        orig_cache[phys_l] = orig_cpu
                        cached_bytes += _module_bytes(orig_cpu)
                    n_swapped, n_a8 = _apply_hx_layer(
                        arch, layer, phys_l, hx, lin_names, activation=activation, skipped_tables=skipped_tables
                    )
                    if phys_l not in seen_phys:
                        tensors_applied += n_swapped
                        a8_matrices += n_a8
                        seen_phys.add(phys_l)
                    quant_h = _run_batched_layer(
                        arch, layer, phys_l, quant_h, ids, eff_bs,
                        app=step_idx, takes_app=takes_app, row_lens=row_lens,
                    )
                    if will_cache:
                        layer.to("cpu")
                        quant_cache[phys_l] = layer
                        cached_bytes += _module_bytes(layer)
                    else:
                        del layer
                    _maybe_clear_cuda(dev)
        finally:
            if prefetcher is not None:
                prefetcher.close()
        orig_cache.clear()
        quant_cache.clear()

        # Warn explicitly when quantized host-side n-gram tables (PLE / Engram) exist outside layer parameters
        if skipped_tables:
            msg = (
                f"{len(skipped_tables)} quantized host-side table tensor(s) ({skipped_tables[0]}"
                + (f", ..." if len(skipped_tables) > 1 else "")
                + ") are evaluated via original host lookup; table quantization error is not included in these logits."
            )
            eval_warnings.append(msg)
            if not quiet:
                print(f"WARNING: {msg}", file=sys.stderr)

        # 3. Final norm + output head + chunked fp32 logit metrics
        orig_head = arch.head_weight().to(device=dev, dtype=dt)
        head_tname = lin_names.get((-1, "lm_head"))
        if head_tname is None and hasattr(arch, "st") and arch.st.head_name in hx.tensors:
            head_tname = arch.st.head_name
        if head_tname is None and arch.head_name in hx.tensors:
            head_tname = arch.head_name
        head_u: RHT | None = None
        if head_tname is not None:
            head_u = _input_rht(hx, head_tname, dev) if activation == "a8" else None
            if head_u is not None:
                quant_head = _weight_in_rotated(hx, head_tname).to(device=dev, dtype=torch.float32)
                a8_matrices += 1
            else:
                quant_head = hx.weight(head_tname).to(device=dev, dtype=dt)
            if hx.entry(head_tname)["kind"] != "exact":
                tensors_applied += 1
        elif getattr(arch, "tied", False) and q_embed_w is not None:
            quant_head = q_embed_w.to(device=dev, dtype=dt)
        else:
            quant_head = orig_head

        if tensors_applied == 0 and any(
            e["kind"] not in ("exact", "signs") for e in hx.tensors.values()
        ):
            raise EvalError(
                "Zero quantized tensors were applied from the FITQ file despite non-exact tensors being present "
                "(likely checkpoint / architecture mismatch)."
            )

        n_rows, s_len = int(ids.shape[0]), int(ids.shape[1])
        pred_len = s_len - 1
        score_mask_np = score_mask.cpu().numpy().astype(np.bool_)
        if not bool(score_mask_np.any()):
            raise EvalError("Zero scored tokens evaluated")

        scored = _score_logit_pair(
            arch, orig_h, quant_h, ids, score_mask, score_mask_np, orig_head, quant_head,
            eff_bs=eff_bs, logit_chunk=logit_chunk, dev=dev, row_lens=row_lens,
            cmp_head_u=head_u, return_top1_prob=True, err_label="logit evaluation",
        )
        tn_scored: dict[str, np.ndarray] | None = None
        tn_mask_np: np.ndarray | None = None
        if noise_h is not None and noise_idx:
            tn_mask = score_mask[noise_idx]
            tn_mask_np = tn_mask.cpu().numpy().astype(np.bool_)
            if bool(tn_mask_np.any()):
                orig_idx_t = torch.tensor(noise_idx, dtype=torch.long, device=orig_h.device)
                tn_scored = _score_logit_pair(
                    arch, noise_h, orig_h.index_select(0, orig_idx_t), ids[noise_idx],
                    tn_mask, tn_mask_np, orig_head, orig_head,
                    eff_bs=eff_bs, logit_chunk=logit_chunk, dev=dev, row_lens=noise_row_lens,
                    err_label="teacher noise-floor evaluation",
                )

    kl_2d, rev_kl_2d = scored["kl"], scored["rev_kl"]
    overall = _summarize_token_slice(
        kl_2d, scored["top1"], scored["top5"], scored["hc_mask"], scored["hc_flip"],
        scored["nll_o"], scored["nll_q"], rev_kl=rev_kl_2d, mask=score_mask_np,
    )
    n_tokens = overall.pop("tokens_evaluated")
    row_counts = score_mask_np.sum(axis=1)
    active_rows = row_counts > 0
    row_means = (kl_2d * score_mask_np).sum(axis=1)[active_rows] / row_counts[active_rows]
    row_rev_means = (rev_kl_2d * score_mask_np).sum(axis=1)[active_rows] / row_counts[active_rows]
    overall.update({
        "kl_macro_mean": float(row_means.mean()),
        "rev_kl_macro_mean": float(row_rev_means.mean()),
        "doc_count": int(active_rows.sum()),
        "eff_n": float(_kish_eff_n(row_counts[active_rows])),
        "row_kl_min": float(row_means.min()),
        "row_kl_median": float(np.median(row_means)),
        "row_kl_p90": float(np.percentile(row_means, 90)),
        "row_kl_max": float(row_means.max()),
    })

    by_domain: dict[str, dict] | None = None
    domain_macro: dict[str, dict] | None = None
    by_sub_domain: dict[str, dict] | None = None
    row_cats = text_info.get("row_categories")
    has_row_cats = isinstance(row_cats, list) and len(row_cats) == n_rows
    row_sub_doms = text_info.get("row_sub_domains")
    has_row_sub_doms = isinstance(row_sub_doms, list) and len(row_sub_doms) == n_rows and any(isinstance(sd, str) and sd for sd in row_sub_doms)
    row_sub_langs = text_info.get("row_sub_langs")
    has_row_sub_langs = isinstance(row_sub_langs, list) and len(row_sub_langs) == n_rows and any(isinstance(sl, str) and sl for sl in row_sub_langs)
    per_row: list[dict] = []
    for r_pos, r_idx in enumerate(np.flatnonzero(active_rows).tolist()):
        entry: dict[str, Any] = {
            "row": int(r_idx), "tokens": int(row_counts[r_idx]),
            "kl_mean": float(row_means[r_pos]), "rev_kl": float(row_rev_means[r_pos]),
        }
        if has_row_cats:
            entry["domain"] = str(row_cats[r_idx])
        if has_row_sub_doms and row_sub_doms[r_idx] is not None:
            entry["sub_domain"] = str(row_sub_doms[r_idx])
        if has_row_sub_langs and row_sub_langs[r_idx] is not None:
            entry["sub_lang"] = str(row_sub_langs[r_idx])
        per_row.append(entry)
    if has_row_cats:
        unique_cats = sorted(set(row_cats))
        if len(unique_cats) >= 2:
            by_domain = {}
            for cat in unique_cats:
                idx = np.array([i for i, c in enumerate(row_cats) if c == cat], dtype=np.int64)
                if bool(score_mask_np[idx].any()):
                    by_domain[cat] = _summarize_row_group(idx, scored, score_mask_np, row_counts)
            if len(by_domain) >= 2:
                all_dm = _summarize_domain_macro(by_domain)
                domain_macro = {"all_domains": all_dm}
                overall["domain_macro_kl_mean"] = all_dm["kl_mean"]
                overall["domain_macro_count"] = all_dm["domain_count"]
                if "long_context" in by_domain:
                    doms_2k = {k: v for k, v in by_domain.items() if k != "long_context"}
                    if doms_2k:
                        dm_2k = _summarize_domain_macro(doms_2k)
                        domain_macro["domains_2k"] = dm_2k
                        overall["domain_macro_2k_kl_mean"] = dm_2k["kl_mean"]
                        overall["domain_macro_2k_count"] = dm_2k["domain_count"]

    if has_row_sub_doms:
        unique_sds = sorted({str(sd) for sd in row_sub_doms if isinstance(sd, str) and sd})
        if unique_sds:
            by_sub_domain = {}
            for sd in unique_sds:
                idx = np.array([i for i, s in enumerate(row_sub_doms) if s == sd], dtype=np.int64)
                if not bool(score_mask_np[idx].any()):
                    continue
                sdm = _summarize_row_group(idx, scored, score_mask_np, row_counts, hc_thr=hc_threshold_for_sub_domain(sd))
                if has_row_cats:
                    parent_doms = sorted({str(row_cats[i]) for i in idx.tolist()})
                    sdm["domain"] = parent_doms[0] if len(parent_doms) == 1 else ",".join(parent_doms)
                sdm["scored_tokens"] = int(sdm["tokens_evaluated"])
                by_sub_domain[sd] = sdm

    def _sum_dict(d: dict[str, np.ndarray], mask_a: np.ndarray, *, sel=None, slc=None) -> dict:
        def _g(k: str) -> np.ndarray:
            arr = d[k]
            if sel is not None:
                return arr[sel]
            if slc is not None:
                return arr[:, slc[0]:slc[1]]
            return arr
        return _summarize_token_slice(
            _g("kl"), _g("top1"), _g("top5"), _g("hc_mask"), _g("hc_flip"), _g("nll_o"), _g("nll_q"),
            rev_kl=_g("rev_kl"), mask=mask_a,
        )

    teacher_noise_report: dict | None = None
    if tn_scored is not None and tn_mask_np is not None and bool(tn_mask_np.any()):
        tn_sum = _sum_dict(tn_scored, tn_mask_np)
        q_sub_mask = score_mask_np[noise_idx]
        q_sub_kl = float((kl_2d[noise_idx] * q_sub_mask).sum() / max(1, int(q_sub_mask.sum())))
        teacher_noise_report = {
            "method": "orig_bf16_bs1_vs_batch", "ref_batch_size": 1, "cmp_batch_size": int(eff_bs),
            "rows": len(noise_idx), **tn_sum, "quant_kl_on_subset": q_sub_kl,
            "quant_to_floor_kl_ratio": _safe_kl_ratio(overall["kl_mean"], tn_sum["kl_mean"]),
            "subset_quant_to_floor_kl_ratio": _safe_kl_ratio(q_sub_kl, tn_sum["kl_mean"]),
        }
        if by_domain is not None and isinstance(row_cats, list):
            tn_cats = [row_cats[i] for i in noise_idx]
            tn_by_dom: dict[str, dict] = {}
            for cat in sorted(by_domain):
                sub_i = np.array([j for j, c in enumerate(tn_cats) if c == cat], dtype=np.int64)
                if sub_i.size == 0 or not bool(tn_mask_np[sub_i].any()):
                    continue
                tdm = _sum_dict(tn_scored, tn_mask_np[sub_i], sel=sub_i)
                tdm["rows"] = int(sub_i.size)
                tdm["quant_to_floor_kl_ratio"] = _safe_kl_ratio(by_domain[cat]["kl_mean"], tdm["kl_mean"])
                tn_by_dom[cat] = tdm
            if tn_by_dom:
                teacher_noise_report["by_domain"] = tn_by_dom

    by_position: dict[str, dict] | None = None
    buckets = _position_buckets(pred_len)
    if buckets:
        by_position = {}
        for label, lo, hi in buckets:
            sub_mask = score_mask_np[:, lo:hi]
            if not bool(sub_mask.any()):
                continue
            pm = _sum_dict(scored, sub_mask, slc=(lo, hi))
            pm["pos_start"], pm["pos_end"] = lo, hi
            by_position[label] = pm

    _STRIP_TEXT_KEYS = frozenset({"row_categories", "row_sub_domains", "row_sub_langs", "row_lengths"})
    report: dict = {
        "format": "fitq-eval/1", "orig_model": str(orig_dir), "quant_model": str(quant_path),
        "device": dev_str, "dtype": dtype, "activation_route": activation, "a8_matrices": a8_matrices,
        "batch_size": eff_bs, "score_tokens_mode": str(text_info["score_tokens_mode"]),
        "unpacked_single_doc": bool(text_info["unpacked_single_doc"]),
        "scored_tokens": int(n_tokens), "total_valid_tokens": int(text_info["total_valid_tokens"]),
        "text": {k: v for k, v in text_info.items() if k not in _STRIP_TEXT_KEYS},
        "in_sample_warning": in_sample_warning, "layers_evaluated": len(schedule),
        "tensors_applied": tensors_applied, "tokens_evaluated": n_tokens,
        "metrics": overall, "elapsed_s": round(time.time() - t0, 2),
    }
    for rk, rv in (
        ("preset", str(preset).strip().lower() if preset is not None else None),
        ("teacher_noise_floor", teacher_noise_report),
        ("warnings", eval_warnings or None),
        ("by_domain", by_domain), ("domain_macro", domain_macro),
        ("by_sub_domain", by_sub_domain), ("by_position", by_position),
        ("per_row", per_row or None),
    ):
        if rv is not None:
            report[rk] = rv
    return report


def format_eval_report(r: dict) -> str:
    m = r["metrics"]
    act = str(r.get("activation_route", "a16")).upper()
    a8_n = int(r.get("a8_matrices", 0))
    act_str = f"{act} (FORMAT.md §9.2, {a8_n:,} rotated matrices)" if act == "A8" else f"{act} ({r.get('dtype', 'bf16')})"
    score_mode = str(r.get("score_tokens_mode", r.get("text", {}).get("score_tokens_mode", "all")))
    unpacked = bool(r.get("unpacked_single_doc", r.get("text", {}).get("unpacked_single_doc", False)))
    scored_n = int(r.get("scored_tokens", r.get("tokens_evaluated", 0)))
    valid_n = int(r.get("total_valid_tokens", scored_n))
    doc_mode = "unpacked single-doc" if unpacked else "pre-packed"
    lines = [
        "FITQ Held-Out Evaluation Report",
        "=" * 72,
        f"  Original model:     {r['orig_model']}",
        f"  Quantized model:    {r['quant_model']}",
        f"  Evaluation text:    {r['text']['source']} ({r['text']['rows']} rows x {r['text']['seq_len']} tok, {doc_mode})",
        f"  Token scoring:      mode={score_mode}, scored={scored_n:,} / {valid_n:,} valid predictions",
        f"  Activation route:   {act_str}",
        f"  Tensors applied:    {r['tensors_applied']:,} across {r['layers_evaluated']} layer pass(es) ({r['elapsed_s']:.1f}s)",
        "-" * 72,
        f"  Forward KL (mean):  {m['kl_mean']:.6f} nats/tok  (p95={m['kl_p95']:.4f}, p99={m['kl_p99']:.4f}, max={m['kl_max']:.4f})",
    ]
    if "kl_macro_mean" in m:
        doc_n = m.get("doc_count", r.get("text", {}).get("rows"))
        eff_n = m.get("eff_n")
        if isinstance(doc_n, (int, float)) and isinstance(eff_n, (int, float)):
            doc_s = f"  (docs={int(doc_n)}, eff_n={eff_n:.1f})"
        elif isinstance(doc_n, (int, float)):
            doc_s = f"  (docs={int(doc_n)})"
        else:
            doc_s = ""
        lines.append(f"  Forward KL (macro): {m['kl_macro_mean']:.6f} nats/doc{doc_s}")
    if "rev_kl_mean" in m:
        rmac = m.get("rev_kl_macro_mean")
        parts: list[str] = []
        if isinstance(rmac, (int, float)):
            parts.append(f"macro={rmac:.6f}")
        if isinstance(m.get("rev_kl_p95"), (int, float)):
            parts.append(f"p95={m['rev_kl_p95']:.4f}")
        if isinstance(m.get("rev_kl_max"), (int, float)):
            parts.append(f"max={m['rev_kl_max']:.4f}")
        suffix = f"  ({', '.join(parts)})" if parts else ""
        lines.append(f"  Reverse KL (mean):  {m['rev_kl_mean']:.6f} nats/tok{suffix}")
    tn = r.get("teacher_noise_floor")
    if isinstance(tn, dict):
        ratio_val = tn.get("quant_to_floor_kl_ratio")
        ratio_s = f", quant/floor={ratio_val:.2f}x" if isinstance(ratio_val, (int, float)) else ""
        lines.append(
            f"  Teacher BF16 floor: {tn['kl_mean']:.6f} nats/tok  "
            f"(orig bs={tn.get('ref_batch_size', 1)} vs bs={tn.get('cmp_batch_size', '?')} on {tn.get('rows', '?')} rows"
            f"{ratio_s}, top-1={tn['top1_match'] * 100:.2f}%, dPPL={tn['rel_delta_ppl_pct']:+.2f}%)"
        )
    if "row_kl_median" in m and "row_kl_max" in m:
        lines.append(
            f"  Row KL spread:      median={m['row_kl_median']:.6f}  worst_row={m['row_kl_max']:.6f} nats/tok"
        )
    lines.extend([
        f"  Top-1 agreement:    {m['top1_match'] * 100:.2f}%  (top-5: {m['top5_match'] * 100:.2f}%)",
        f"  HC flips (p>=0.90): {m['hc_flip_rate'] * 100:.4f}%  ({m['hc_flips']:,} / {m['hc_total']:,})",
        f"  Perplexity:         {m['ppl_quant']:.3f} vs. {m['ppl_orig']:.3f} orig  ({m['delta_ppl']:+.3f} / {m['rel_delta_ppl_pct']:+.2f}%)",
    ])
    by_domain = r.get("by_domain")
    if by_domain:
        tn_dom = tn.get("by_domain") if isinstance(tn, dict) else None
        has_tn_dom = isinstance(tn_dom, dict) and bool(tn_dom)
        lines.append("-" * 72)
        lines.append("  By Domain:")
        fl_hdr = f" {'BF16 floor':>14s}" if has_tn_dom else ""
        lines.append(
            f"  {'Domain':<13s} {'Docs':>4s} {'Tokens':>8s} {'KL mean':>9s} {'KL macro':>9s} {'RevKL':>9s}"
            f"{fl_hdr} {'Top-1':>7s} {'HC flips':>13s} {'dPPL':>7s}"
        )
        low_domains: list[str] = []
        for cat, dm in by_domain.items():
            hc_s = f"{dm['hc_flip_rate'] * 100:.3f}% ({dm['hc_flips']})"
            docs_n = int(dm.get("doc_count", dm.get("rows", 0)))
            kmac_s = f"{dm['kl_macro_mean']:.5f}" if isinstance(dm.get("kl_macro_mean"), (int, float)) else "-"
            rkl_s = f"{dm['rev_kl_mean']:.5f}" if isinstance(dm.get("rev_kl_mean"), (int, float)) else "-"
            fl_col = ""
            if has_tn_dom:
                td = tn_dom.get(cat)  # type: ignore[union-attr]
                if isinstance(td, dict):
                    rv = td.get("quant_to_floor_kl_ratio")
                    fl_s = f"{td['kl_mean']:.4f} ({rv:.1f}x)" if isinstance(rv, (int, float)) else f"{td['kl_mean']:.4f}"
                else:
                    fl_s = "-"
                fl_col = f" {fl_s:>14s}"
            lines.append(
                f"  {cat:<13s} {docs_n:>4d} {dm['tokens_evaluated']:>8,d} {dm['kl_mean']:>9.5f} {kmac_s:>9s} {rkl_s:>9s}"
                f"{fl_col} {dm['top1_match'] * 100:>6.2f}% {hc_s:>13s} {dm['rel_delta_ppl_pct']:>+6.2f}%"
            )
            if dm.get("low_sample_warning"):
                low_domains.append(cat)
        if low_domains:
            lines.append(
                f"  Note: low token count (<{LOW_DOMAIN_TOKENS:,} tok) in domain(s): {', '.join(low_domains)} "
                f"(increase --rows for tighter per-domain confidence)."
            )
        dom_mac = r.get("domain_macro")
        if isinstance(dom_mac, dict):
            for m_key, m_lbl in (("all_domains", "domains"), ("domains_2k", "2K domains, excl. long_context")):
                dm_i = dom_mac.get(m_key)
                if isinstance(dm_i, dict):
                    rkl_s = f", RevKL={dm_i['rev_kl_mean']:.5f}" if isinstance(dm_i.get("rev_kl_mean"), (int, float)) else ""
                    lines.append(
                        f"  Equal-domain macro ({dm_i['domain_count']} {m_lbl}): "
                        f"KL={dm_i['kl_mean']:.5f} (item={dm_i['kl_macro_mean']:.5f}){rkl_s}, "
                        f"Top-1={dm_i['top1_match'] * 100:.2f}%"
                    )
    by_sub_domain = r.get("by_sub_domain")
    if by_sub_domain:
        lines.append("-" * 72)
        lines.append("  By Sub-Domain:")
        lines.append(
            f"  {'Sub-Domain':<22s} {'Domain':<12s} {'Docs':>4s} {'EffN':>5s} {'Tokens':>8s} "
            f"{'KL mean':>9s} {'KL macro':>9s} {'KL p99':>8s} {'Top-1':>7s} {'HC flips':>19s}"
        )
        for sd, sm in by_sub_domain.items():
            dom_s = str(sm.get("domain", "-"))
            docs_n = int(sm.get("doc_count", sm.get("rows", 0)))
            eff_n = float(sm.get("eff_n", 0.0))
            tok_n = int(sm.get("scored_tokens", sm.get("tokens_evaluated", 0)))
            thr = float(sm.get("hc_threshold", DEFAULT_HC_THRESHOLD))
            hc_s = f"{sm['hc_flip_rate'] * 100:.3f}% ({sm['hc_flips']}, >={thr:.1f})"
            lines.append(
                f"  {sd:<22s} {dom_s:<12s} {docs_n:>4d} {eff_n:>5.1f} {tok_n:>8,d} "
                f"{sm['kl_mean']:>9.5f} {sm['kl_macro_mean']:>9.5f} {sm['kl_p99']:>8.4f} "
                f"{sm['top1_match'] * 100:>6.2f}% {hc_s:>19s}"
            )
    by_pos = r.get("by_position")
    if by_pos:
        lines.append("-" * 72)
        lines.append("  By Position Bucket:")
        lines.append(f"  {'Positions':<16s} {'Tokens':>9s} {'KL mean':>10s} {'Top-1':>8s} {'HC flips':>14s} {'dPPL':>8s}")
        for label, pm in by_pos.items():
            hc_s = f"{pm['hc_flip_rate'] * 100:.3f}% ({pm['hc_flips']})"
            lines.append(
                f"  {label:<16s} {pm['tokens_evaluated']:>9,d} {pm['kl_mean']:>10.6f} "
                f"{pm['top1_match'] * 100:>7.2f}% {hc_s:>14s} {pm['rel_delta_ppl_pct']:>+7.2f}%"
            )
    lines.append("=" * 72)
    if r.get("in_sample_warning"):
        lines.append("  WARNING: evaluation text SHA-256 matches calibration text (in-sample, not held-out).")
    for w in r.get("warnings") or ():
        lines.append(f"  WARNING: {w}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq eval",
        description="Measure held-out forward KL divergence, top-1 agreement, and perplexity of a FITQ model vs. its original checkpoint.",
    )
    p.add_argument("--orig", required=True, help="Original Hugging Face model directory or Hub repo ID")
    p.add_argument("--quant", required=True, help="Quantized FITQ model folder or standalone .fitq file")
    p.add_argument("--text", action="append", required=False, default=None, metavar="SRC",
                   help="Held-out evaluation text: .jsonl/.jsonl.gz, .txt, dir, domain=file.jsonl, packed dir, .pt tensor, or hf:dataset[:config[:split]] (default: bundled 6-domain held-out set)")
    p.add_argument("--domain-weights", default=None, metavar="SPEC",
                   help="Optional per-domain row weights (e.g. code=0.5,chat=0.5); named domains default to equal balance")
    p.add_argument("--preset", choices=list(EVAL_PRESETS.keys()), default=None,
                   help="Evaluation row preset (mutually exclusive with --rows): fast (24 rows / 4 per bundled domain) or full (180 rows / 30 per bundled domain)")
    p.add_argument("--rows", type=int, default=None,
                   help=f"Number of evaluation rows / documents (default: {DEFAULT_EVAL_ROWS} / 8 per bundled domain when --preset is not set)")
    p.add_argument("--seq-len", type=int, default=2048, help="Maximum sequence length per row (default: 2048)")
    p.add_argument("--score-tokens", choices=list(SCORE_TOKEN_MODES), default="auto",
                   help="Which tokens to score: auto (default: assistant response tokens on chat/messages records, all valid tokens on raw text records), assistant (assistant response tokens only), or all (all valid non-padding tokens)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Rows per layer forward batch (default: auto, VRAM-aware up to 32K tokens/step with OOM backoff)")
    p.add_argument("--logit-chunk", type=int, default=256, help="Tokens per fp32 logit scoring chunk (default: 256)")
    p.add_argument("--activation", choices=list(ACTIVATION_ROUTES), default="a8",
                   help="Activation route: a8 (default, FORMAT.md §9.2 rotated INT8 activations) or a16 (16-bit activations)")
    p.add_argument("--no-teacher-noise", action="store_true",
                   help="Skip measuring the unquantized teacher BF16 noise floor (orig bs=1 vs batched orig on a stratified subset).")
    p.add_argument("--teacher-noise-rows", type=int, default=DEFAULT_TEACHER_NOISE_ROWS,
                   help=f"Stratified rows used for the teacher BF16 noise-floor reference (default: {DEFAULT_TEACHER_NOISE_ROWS})")
    p.add_argument("--device", default="auto", help="Execution device: auto (default), cuda, cuda:0, or cpu")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="Layer execution dtype (default: bf16)")
    p.add_argument("--model-settings", default=None, metavar="FILE", help="Optional explicit model settings JSON path")
    p.add_argument("--trust-remote-code", action="store_true", help="Allow custom HF model/tokenizer code")
    p.add_argument("--out", default=None, metavar="REPORT.json", help="Optional path to write fitq-eval/1 JSON report")
    p.add_argument("--json", action="store_true", help="Print JSON report to stdout instead of formatted table")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    text_specs = a.text
    eff_domain_weights = a.domain_weights
    if not text_specs:
        def_ev = default_eval_source()
        if def_ev is not None:
            text_specs = [def_ev]
            if not a.json:
                print(
                    "[fitq eval] no --text supplied; using bundled held-out default eval set "
                    "(pass --text for your own benchmark)",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            text_specs = []
    try:
        report = evaluate_checkpoint(
            a.orig, a.quant, text_specs, rows=a.rows, preset=a.preset, seq_len=a.seq_len,
            batch_size=a.batch_size, logit_chunk=a.logit_chunk, domain_weights=eff_domain_weights,
            score_tokens=a.score_tokens, activation=a.activation, device=a.device, dtype=a.dtype,
            model_settings=a.model_settings, trust_remote_code=a.trust_remote_code,
            teacher_noise=not bool(a.no_teacher_noise), teacher_noise_rows=a.teacher_noise_rows, quiet=a.json,
        )
    except (EvalError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"fitq eval: error: {e}", file=sys.stderr)
        return 2

    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if a.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_eval_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
