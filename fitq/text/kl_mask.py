# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Token-level assistant KL masking, smart chat windowing, and fallback template inference."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch

MIN_WINDOW_MASK_TOKENS = 64
MIN_DOC_MASK_TOKENS = 32
_TOK_PROBE_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")

# (detect_markers, asst_open_markers, stop_close_markers, next_turn_close_markers)
# stop_close_markers (e.g. <|im_end|>) are predicted by the assistant turn so they are marked True;
# next_turn_close_markers (e.g. <|user|>) belong to the following turn so they are marked False.
_CHAT_MARKER_FAMILIES: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("<|im_start|>", "<|im_end|>"),
        ("<|im_start|>assistant\n", "<|im_start|>assistant"),
        ("<|im_end|>",),
        ("<|im_start|>",),
    ),
    (
        ("<|start_header_id|>", "<|eot_id|>"),
        (
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
            "<|start_header_id|>assistant<|end_header_id|>\n",
            "<|start_header_id|>assistant<|end_header_id|>",
        ),
        ("<|eot_id|>", "<|eom_id|>"),
        ("<|start_header_id|>",),
    ),
    (
        ("<|assistant|>", "<|user|>", "<|system|>"),
        ("<|assistant|>\n", "<|assistant|>"),
        ("<|end|>", "<|endoftext|>"),
        ("<|user|>", "<|system|>"),
    ),
    (
        ("<start_of_turn>", "<end_of_turn>"),
        ("<start_of_turn>model\n", "<start_of_turn>model"),
        ("<end_of_turn>",),
        ("<start_of_turn>",),
    ),
    (
        ("<|start|>", "<|message|>"),
        ("<|start|>assistant<|message|>", "<|start|>assistant"),
        ("<|end|>", "<|return|>", "<|call|>"),
        ("<|start|>",),
    ),
    (
        ("<｜User｜>", "<｜Assistant｜>"),
        ("<｜Assistant｜>",),
        ("<｜end▁of▁sentence｜>",),
        ("<｜User｜>",),
    ),
)


def effective_window_thresholds(
    seq_len: int,
    *,
    min_prefix_tokens: int = MIN_WINDOW_MASK_TOKENS,
    min_doc_tokens: int = MIN_DOC_MASK_TOKENS,
) -> tuple[int, int]:
    """Scale windowing thresholds gracefully for tiny synthetic seq_len while keeping exact 64/32 for seq_len >= 256."""
    s = max(1, int(seq_len))
    return min(int(min_prefix_tokens), max(4, s // 4)), min(int(min_doc_tokens), max(2, s // 8))


def build_token_kl_mask_from_spans(n_tokens: int, spans: list[tuple[int, int]]) -> list[bool]:
    """Build a token-aligned boolean KL mask of length ``n_tokens`` marking ``[ts, te)`` spans True."""
    n = max(0, int(n_tokens))
    mask = [False] * n
    for ts, te in spans:
        a = max(0, int(ts))
        b = min(n, int(te))
        for i in range(a, b):
            mask[i] = True
    return mask


def select_chat_window_start(
    doc_mask: Any,
    seq_len: int,
    *,
    min_prefix_tokens: int = MIN_WINDOW_MASK_TOKENS,
    min_doc_tokens: int = MIN_DOC_MASK_TOKENS,
) -> int:
    """Choose a contiguous ``seq_len`` window start so long system prompts shift into real assistant turns.

    If ``doc_mask[:seq_len]`` already has ``>= min_prefix_tokens`` True entries (exact 64 for ``seq_len >= 256``),
    returns ``0``. Otherwise, if the full document has ``>= min_doc_tokens`` True entries (exact 32 for
    ``seq_len >= 256``), centers the window around the first assistant token ``a0`` via
    ``max(0, min(a0 - seq_len // 2, n_tok - seq_len))`` so both preceding prompt context and assistant tokens fit.
    """
    s = int(seq_len)
    if s <= 0:
        return 0
    if isinstance(doc_mask, torch.Tensor):
        m = doc_mask.bool().reshape(-1)
        n_tok = int(m.numel())
        if n_tok <= s:
            return 0
        eff_pref, eff_doc = effective_window_thresholds(
            s, min_prefix_tokens=min_prefix_tokens, min_doc_tokens=min_doc_tokens
        )
        if int(m[:s].sum().item()) >= eff_pref:
            return 0
        if int(m.sum().item()) < eff_doc:
            return 0
        nz = torch.nonzero(m, as_tuple=False)
        if nz.numel() == 0:
            return 0
        a0 = int(nz[0].item())
        return max(0, min(a0 - s // 2, n_tok - s))

    n_tok = len(doc_mask)
    if n_tok <= s:
        return 0
    eff_pref, eff_doc = effective_window_thresholds(
        s, min_prefix_tokens=min_prefix_tokens, min_doc_tokens=min_doc_tokens
    )
    if sum(1 for v in doc_mask[:s] if v) >= eff_pref:
        return 0
    total = sum(1 for v in doc_mask if v)
    if total < eff_doc:
        return 0
    a0 = next((i for i, v in enumerate(doc_mask) if v), 0)
    return max(0, min(a0 - s // 2, n_tok - s))


def _encode_marker(tok: Any, text: str) -> tuple[int, ...] | None:
    try:
        raw = tok.encode(text, add_special_tokens=False)
    except Exception:
        return None
    if hasattr(raw, "flatten") and hasattr(raw, "tolist"):
        ids = tuple(int(x) for x in raw.flatten().tolist())
    elif isinstance(raw, (list, tuple)):
        ids = tuple(int(x) for x in raw)
    else:
        return None
    return ids if ids else None


def _find_subseq(seq: list[int], needle: tuple[int, ...], start: int = 0) -> int:
    k = len(needle)
    if k == 0 or k > len(seq) - start:
        return -1
    first = needle[0]
    limit = len(seq) - k + 1
    i = start
    while i < limit:
        try:
            pos = seq.index(first, i, limit)
        except ValueError:
            return -1
        if k == 1 or tuple(seq[pos : pos + k]) == needle:
            return pos
        i = pos + 1
    return -1


def _match_any_at(seq: list[int], pos: int, needles: list[tuple[int, ...]]) -> tuple[int, ...] | None:
    n = len(seq)
    for nd in needles:
        k = len(nd)
        if pos + k <= n and tuple(seq[pos : pos + k]) == nd:
            return nd
    return None


def infer_kl_mask_from_tokens(ids: torch.Tensor, tok: Any) -> torch.Tensor | None:
    """Infer a token-aligned ``bool[B, S]`` KL mask for prebuilt ``tokens.pt`` directories without ``kl_mask.pt``.

    Detects common chat-template markers per row:
      - Rows containing chat-template markers score ONLY assistant turn spans (and 0 tokens if a chat row
        contains only system/user prompt tokens).
      - Rows with no chat-template markers (raw prose/code/papers) score all tokens.
    """
    if tok is None or not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.numel() == 0:
        return None
    compiled: list[tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]]]] = []
    for det_s, open_s, stop_s, next_s in _CHAT_MARKER_FAMILIES:
        det = [e for s in det_s if (e := _encode_marker(tok, s)) is not None]
        opens = sorted(
            {e for s in open_s if (e := _encode_marker(tok, s)) is not None},
            key=len,
            reverse=True,
        )
        stops = sorted(
            {e for s in stop_s if (e := _encode_marker(tok, s)) is not None},
            key=len,
            reverse=True,
        )
        nexts = sorted(
            {e for s in next_s if (e := _encode_marker(tok, s)) is not None},
            key=len,
            reverse=True,
        )
        if det and opens:
            compiled.append((det, opens, stops, nexts))
    if not compiled:
        return None

    B, S = int(ids.shape[0]), int(ids.shape[1])
    out = torch.ones((B, S), dtype=torch.bool)
    for r in range(B):
        row = [int(x) for x in ids[r].tolist()]
        matched_fam = None
        for fam in compiled:
            if any(_find_subseq(row, d_seq) >= 0 for d_seq in fam[0]):
                matched_fam = fam
                break
        if matched_fam is None:
            continue
        _det, opens, stops, nexts = matched_fam
        row_mask = [False] * S
        pos = 0
        in_asst = False
        while pos < S:
            if not in_asst:
                m_open = _match_any_at(row, pos, opens)
                if m_open is not None:
                    pos += len(m_open)
                    in_asst = True
                    continue
                pos += 1
            else:
                m_stop = _match_any_at(row, pos, stops)
                if m_stop is not None:
                    for k in range(len(m_stop)):
                        row_mask[pos + k] = True
                    pos += len(m_stop)
                    in_asst = False
                    continue
                m_next = _match_any_at(row, pos, nexts)
                if m_next is not None:
                    in_asst = False
                    continue
                row_mask[pos] = True
                pos += 1
        out[r] = torch.tensor(row_mask, dtype=torch.bool)
    return out


def summarize_kl_mask(
    kl_mask: torch.Tensor | None,
    row_domains: list[str],
    seq_len: int,
    *,
    source: str = "none",
) -> dict[str, Any]:
    """Compute per-run and per-domain next-token KL mask coverage diagnostics for ``sensitivity.json``.

    Matches ``fitq/eval.py`` next-token alignment: hidden position ``t`` predicts ``ids[t + 1]``,
    so prediction positions are ``kl_mask[:, 1:]`` when ``kl_mask`` is present (and ``seq_len > 1``).
    """
    n_rows = len(row_domains)
    s = max(1, int(seq_len))
    by_dom_idx: dict[str, list[int]] = {}
    for idx, d in enumerate(row_domains):
        by_dom_idx.setdefault(d, []).append(idx)

    if kl_mask is None:
        tot = n_rows * s
        by_dom = {
            d: {
                "rows": len(idxs),
                "total_tokens": len(idxs) * s,
                "scored_tokens": len(idxs) * s,
                "scored_fraction": 1.0,
                "fallback_unmasked_rows": 0,
            }
            for d, idxs in sorted(by_dom_idx.items())
        }
        return {
            "source": str(source),
            "alignment": "all_positions",
            "total_tokens": tot,
            "scored_tokens": tot,
            "scored_fraction": 1.0 if tot > 0 else 0.0,
            "fallback_unmasked_rows": 0,
            "by_domain": by_dom,
        }

    pred_mask = kl_mask[:, 1:].bool() if (kl_mask.shape[1] > 1) else kl_mask.bool()
    pred_len = int(pred_mask.shape[1])
    row_scored = [int(pred_mask[r].sum().item()) for r in range(n_rows)]
    tot = n_rows * pred_len
    scored = sum(row_scored)
    fb_rows = sum(1 for c in row_scored if c == 0)
    by_dom = {}
    for d, idxs in sorted(by_dom_idx.items()):
        d_tot = len(idxs) * pred_len
        d_scored = sum(row_scored[i] for i in idxs)
        d_fb = sum(1 for i in idxs if row_scored[i] == 0)
        by_dom[d] = {
            "rows": len(idxs),
            "total_tokens": d_tot,
            "scored_tokens": d_scored,
            "scored_fraction": round(float(d_scored) / float(max(1, d_tot)), 6),
            "fallback_unmasked_rows": d_fb,
        }
    return {
        "source": str(source),
        "alignment": "next_token_shifted",
        "total_tokens": tot,
        "scored_tokens": scored,
        "scored_fraction": round(float(scored) / float(max(1, tot)), 6),
        "fallback_unmasked_rows": fb_rows,
        "by_domain": by_dom,
    }


def try_load_model_tokenizer(model_dir: Path | str | None) -> Any:
    """Load local HF tokenizer from ``model_dir`` when tokenizer files exist; else return ``None`` cleanly."""
    if model_dir is None:
        return None
    mp = Path(model_dir)
    if not mp.is_dir() or not any((mp / f).is_file() for f in _TOK_PROBE_FILES):
        return None
    try:
        from transformers import AutoTokenizer
        trc = os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
        return AutoTokenizer.from_pretrained(str(mp), trust_remote_code=trc, local_files_only=True)
    except Exception:
        return None


def load_or_infer_kl_mask(
    text_dir: Path | str | None,
    ids: torch.Tensor,
    *,
    model_dir: Path | str | None = None,
    tokenizer: Any = None,
) -> tuple[torch.Tensor | None, str]:
    """Load ``kl_mask.pt`` alongside ``tokens.pt`` when present, else infer from chat template markers."""
    if text_dir is not None:
        p = Path(text_dir)
        mp = (p / "kl_mask.pt") if p.is_dir() else None
        if mp is not None and mp.is_file():
            raw = torch.load(mp, map_location="cpu", weights_only=True)
            if (
                isinstance(raw, torch.Tensor)
                and raw.ndim == 2
                and int(raw.shape[0]) >= int(ids.shape[0])
                and int(raw.shape[1]) == int(ids.shape[1])
            ):
                return raw[: int(ids.shape[0])].to(torch.bool).contiguous(), "file"
    tok = tokenizer if tokenizer is not None else try_load_model_tokenizer(model_dir)
    if tok is not None:
        inferred = infer_kl_mask_from_tokens(ids, tok)
        if inferred is not None:
            return inferred.contiguous(), "inferred"
    return None, "none"


def kl_mask_sha256(kl_mask: torch.Tensor) -> str:
    """Deterministic SHA-256 of a 2D boolean KL mask tensor."""
    m = kl_mask.detach().cpu().to(torch.bool).contiguous()
    return hashlib.sha256(m.view(torch.uint8).numpy().tobytes()).hexdigest()


def kl_mask_to_hout_scale(kl_mask: torch.Tensor) -> torch.Tensor:
    """Convert token-aligned ``bool[N, S]`` ``kl_mask`` into next-token Fisher gradient scale ``float32[N, S]``.

    Matches ``fitq/eval.py`` and ``auto_sensitivity.py`` next-token alignment:
      - ``logits[t]`` predicts ``ids[t + 1]``, so position ``t in [0, S - 1)`` gets ``1.0`` iff ``kl_mask[r, t + 1]`` is True.
      - Position ``S - 1`` predicts beyond the window and receives ``0.0`` (for ``S > 1``).
      - If a row has 0 scored positions (e.g. a chat row with no assistant tokens in window), falls back safely to all ``1.0``.
    """
    m = kl_mask.detach().cpu().to(torch.bool).contiguous()
    N, S = int(m.shape[0]), int(m.shape[1])
    scale = torch.zeros((N, S), dtype=torch.float32)
    if S <= 1:
        scale[:] = m.float()
    else:
        scale[:, :-1] = m[:, 1:].float()
    empty_rows = scale.sum(dim=1) <= 0.0
    if bool(empty_rows.any()):
        scale[empty_rows] = 1.0
    return scale

