# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Token-level assistant KL masking, smart chat windowing, and fallback template inference."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any
import weakref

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
        ("<|end|>", "<|endoftext|>", "|||IP_ADDRESS|||"),
        ("<|user|>", "<|system|>", "<|observation|>", "<|tool|>"),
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
        ("<|end|>", "<|return|>", "<|call|>", "<|eot|>", "<|eom|>"),
        ("<|start|>",),
    ),
    (
        ("<｜User｜>", "<｜Assistant｜>"),
        ("<｜Assistant｜>",),
        ("<｜end▁of▁sentence｜>",),
        ("<｜User｜>",),
    ),
    (
        ("<|message_model|>", "<|message_user|>", "<|message_system|>"),
        ("<|message_model|>", "<|content_thinking|>", "<|content_invoke_tool_json|>"),
        ("<|content_model_end_sampling|>",),
        ("<|message_user|>", "<|message_system|>", "<|message_tool|>"),
    ),
    (
        ("[INST]", "[/INST]"),
        ("[/INST]",),
        ("</s>",),
        ("[INST]", "[TOOL_RESULTS]"),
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


_THINK_CLOSE_TAGS: tuple[str, ...] = (
    "</think>",
    "</thought>",
    "<|end_of_thought|>",
    "<|thought_end|>",
    "<|/think|>",
)
_THINK_CLOSE_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple[str, ...], list[tuple[int, ...]]]] = (
    weakref.WeakKeyDictionary()
)


def _compiled_think_close_tags(tok: Any, st: Any = None) -> list[tuple[int, ...]]:
    extra_tags: list[str] = []
    chat = getattr(st, "chat", None) if st is not None else None
    if isinstance(chat, dict):
        te = chat.get("think_end")
        if isinstance(te, str) and te.strip():
            extra_tags.append(te)
        for extra in chat.get("extra_think_tags") or ():
            if isinstance(extra, (list, tuple)) and len(extra) == 2:
                e = extra[1]
                if isinstance(e, str) and e.strip():
                    extra_tags.append(e)
    tag_key = tuple(dict.fromkeys((*extra_tags, *_THINK_CLOSE_TAGS)))
    tok_cache: dict[tuple[str, ...], list[tuple[int, ...]]] | None = None
    try:
        tok_cache = _THINK_CLOSE_CACHE.get(tok)
        if tok_cache is not None and tag_key in tok_cache:
            return tok_cache[tag_key]
    except TypeError:
        tok_cache = None

    encoded: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for tag in tag_key:
        seq = _encode_marker(tok, tag)
        if seq is not None and seq not in seen:
            seen.add(seq)
            encoded.append(seq)
    encoded.sort(key=len, reverse=True)
    try:
        if tok_cache is None:
            tok_cache = {}
            _THINK_CLOSE_CACHE[tok] = tok_cache
        tok_cache[tag_key] = encoded
    except TypeError:
        pass
    return encoded


def find_last_think_close_token_pos(
    ids: Any,
    doc_mask: Any,
    tok: Any,
    st: Any = None,
) -> int | None:
    """Return token index immediately AFTER the last closing think tag inside a masked assistant span.

    Requires at least one masked token after the closing tag; returns ``None`` if no such tag exists.
    """
    if tok is None or ids is None or doc_mask is None:
        return None
    if isinstance(ids, torch.Tensor):
        ids_seq = [int(x) for x in ids.reshape(-1).tolist()]
    elif isinstance(ids, list):
        ids_seq = ids
    else:
        ids_seq = [int(x) for x in ids]

    if isinstance(doc_mask, torch.Tensor):
        mask_seq = [bool(x) for x in doc_mask.bool().reshape(-1).tolist()]
    elif isinstance(doc_mask, list):
        mask_seq = doc_mask
    else:
        mask_seq = [bool(x) for x in doc_mask]

    n = min(len(ids_seq), len(mask_seq))
    if n <= 1:
        return None

    last_true = -1
    for i in range(n - 1, -1, -1):
        if mask_seq[i]:
            last_true = i
            break
    if last_true <= 0:
        return None

    tags = _compiled_think_close_tags(tok, st=st)
    if not tags:
        return None

    best_end = -1
    for tag in tags:
        k = len(tag)
        if k == 0 or k > last_true:
            continue
        first = tag[0]
        min_pos = max(0, best_end - k + 1)
        for pos in range(last_true - k, min_pos - 1, -1):
            if ids_seq[pos] != first:
                continue
            if k > 1 and tuple(ids_seq[pos : pos + k]) != tag:
                continue
            end_pos = pos + k
            if all(mask_seq[j] for j in range(pos, end_pos)):
                if end_pos > best_end:
                    best_end = end_pos
                break
    return best_end if best_end > 0 else None


def select_chat_window_start(
    doc_mask: Any,
    seq_len: int,
    *,
    min_prefix_tokens: int = MIN_WINDOW_MASK_TOKENS,
    min_doc_tokens: int = MIN_DOC_MASK_TOKENS,
    think_close_pos: int | None = None,
) -> int:
    """Choose a contiguous ``seq_len`` window start so long system prompts or long ``<think>`` traces shift into real answers.

    If ``doc_mask[:seq_len]`` already has ``>= min_prefix_tokens`` True entries (exact 64 for ``seq_len >= 256``),
    the baseline start is ``0``. Otherwise, if the full document has ``>= min_doc_tokens`` True entries (exact 32 for
    ``seq_len >= 256``), centers the window around the first assistant token ``a0`` via
    ``max(0, min(a0 - seq_len // 2, n_tok - seq_len))`` so both preceding prompt context and assistant tokens fit.

    When ``think_close_pos`` is provided and the baseline window captures fewer than ``min_prefix_tokens`` masked
    tokens after ``think_close_pos`` while the document has ``>= min_doc_tokens`` masked post-think tokens, shifts
    the window to cover both the tail of ``<think>`` + closing tag and the post-think answer.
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
            w0 = 0
        elif int(m.sum().item()) < eff_doc:
            w0 = 0
        else:
            nz = torch.nonzero(m, as_tuple=False)
            if nz.numel() == 0:
                w0 = 0
            else:
                a0 = int(nz[0].item())
                center = max(0, min(a0 - s // 2, n_tok - s))
                if int(m[center : center + s].sum().item()) >= eff_pref:
                    w0 = center
                else:
                    # Short Turn-1 tool call + huge observation + long Turn-2: pick window with max assistant tokens.
                    cs = torch.zeros(n_tok + 1, dtype=torch.int32)
                    cs[1:] = m.to(torch.int32).cumsum(0)
                    win_sums = cs[s:] - cs[:-s]
                    w0 = int(torch.argmax(win_sums).item())

        if think_close_pos is not None and 0 < think_close_pos < n_tok:
            post_start = max(w0, think_close_pos)
            post_end = w0 + s
            post_in_win = int(m[post_start:post_end].sum().item()) if post_start < post_end else 0
            if post_in_win < eff_pref and int(m[think_close_pos:].sum().item()) >= eff_doc:
                nz_post = torch.nonzero(m[think_close_pos:], as_tuple=False)
                if nz_post.numel() > 0:
                    a_last = think_close_pos + int(nz_post[-1].item())
                    target = max(0, min(think_close_pos - s // 2, n_tok - s))
                    if a_last + 1 > target + s:
                        max_start = min(n_tok - s, max(0, think_close_pos - min(64, s // 4)))
                        target = min(max_start, max(target, a_last + 1 - s))
                    return target
        return w0

    n_tok = len(doc_mask)
    if n_tok <= s:
        return 0
    eff_pref, eff_doc = effective_window_thresholds(
        s, min_prefix_tokens=min_prefix_tokens, min_doc_tokens=min_doc_tokens
    )
    if sum(1 for v in doc_mask[:s] if v) >= eff_pref:
        w0 = 0
    else:
        total = sum(1 for v in doc_mask if v)
        if total < eff_doc:
            w0 = 0
        else:
            a0 = next((i for i, v in enumerate(doc_mask) if v), 0)
            center = max(0, min(a0 - s // 2, n_tok - s))
            if sum(1 for v in doc_mask[center : center + s] if v) >= eff_pref:
                w0 = center
            else:
                # O(n_tok) sliding window argmax for multi-turn docs with a tiny Turn-1 tool call.
                cur = sum(1 for v in doc_mask[:s] if v)
                best_s, best_v = 0, cur
                for start in range(1, n_tok - s + 1):
                    cur += (1 if doc_mask[start + s - 1] else 0) - (1 if doc_mask[start - 1] else 0)
                    if cur > best_v:
                        best_v = cur
                        best_s = start
                w0 = best_s

    if think_close_pos is not None and 0 < think_close_pos < n_tok:
        post_start = max(w0, think_close_pos)
        post_end = w0 + s
        post_in_win = sum(1 for v in doc_mask[post_start:post_end] if v) if post_start < post_end else 0
        if post_in_win < eff_pref and sum(1 for v in doc_mask[think_close_pos:] if v) >= eff_doc:
            a_last = -1
            for i in range(n_tok - 1, think_close_pos - 1, -1):
                if doc_mask[i]:
                    a_last = i
                    break
            if a_last >= think_close_pos:
                target = max(0, min(think_close_pos - s // 2, n_tok - s))
                if a_last + 1 > target + s:
                    max_start = min(n_tok - s, max(0, think_close_pos - min(64, s // 4)))
                    target = min(max_start, max(target, a_last + 1 - s))
                return target
    return w0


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
    special_set: set[str] | None = None
    has_special_meta = hasattr(tok, "added_tokens_encoder") or hasattr(tok, "all_special_tokens")
    if has_special_meta:
        special_set = set()
        ate = getattr(tok, "added_tokens_encoder", None)
        if isinstance(ate, dict):
            special_set.update(str(k) for k in ate.keys())
        ast = getattr(tok, "all_special_tokens", None)
        if isinstance(ast, (list, tuple, set)):
            special_set.update(str(x) for x in ast)

    def _is_special_sentinel(s: str) -> bool:
        return s.startswith("<|") or s.startswith("<｜") or s in ("<start_of_turn>", "<end_of_turn>")

    compiled: list[tuple[bool, list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]]]] = []
    for det_s, open_s, stop_s, next_s in _CHAT_MARKER_FAMILIES:
        det: list[tuple[int, ...]] = []
        has_single_tok_det = False
        for s in det_s:
            e = _encode_marker(tok, s)
            if e is None:
                continue
            if special_set is not None and _is_special_sentinel(s) and len(e) > 1 and s not in special_set:
                continue
            if len(e) == 1:
                has_single_tok_det = True
            det.append(e)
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
            compiled.append((has_single_tok_det, det, opens, stops, nexts))
    if not compiled:
        return None
    # Prefer native single-token special-marker families over multi-token plain-text families.
    compiled.sort(key=lambda item: not item[0])

    B, S = int(ids.shape[0]), int(ids.shape[1])
    out = torch.ones((B, S), dtype=torch.bool)
    for r in range(B):
        row = [int(x) for x in ids[r].tolist()]
        matched_fam = None
        fallback_fam = None
        for _single, det, opens, stops, nexts in compiled:
            if any(_find_subseq(row, d_seq) >= 0 for d_seq in det):
                if any(_find_subseq(row, o_seq) >= 0 for o_seq in opens):
                    matched_fam = (det, opens, stops, nexts)
                    break
                if fallback_fam is None:
                    fallback_fam = (det, opens, stops, nexts)
        if matched_fam is None:
            matched_fam = fallback_fam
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
                and int(raw.shape[1]) >= int(ids.shape[1])
            ):
                return raw[: int(ids.shape[0]), : int(ids.shape[1])].to(torch.bool).contiguous(), "file"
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


def common_prefix_len(a: Any, b: Any) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def tool_call_anchor(msg: dict[str, Any]) -> str:
    """Extract a short literal anchor string from OpenAI/HF ``tool_calls`` or ``function_call`` for fallback span alignment."""
    tc = msg.get("tool_calls")
    if isinstance(tc, list):
        for item in tc:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
                return fn["name"].strip()
            if isinstance(item.get("name"), str) and item["name"].strip():
                return item["name"].strip()
    fc = msg.get("function_call")
    if isinstance(fc, dict) and isinstance(fc.get("name"), str) and fc["name"].strip():
        return fc["name"].strip()
    return ""


_TOOL_CALL_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<|content_invoke_tool_json|>", "<|end_message|>"),
    ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
    ("<|python_tag|>", "<|eom_id|>"),
    ("<atem:function_calls>", "</atem:function_calls>"),
    ("[TOOL_CALLS]", "</s>"),
)

_TURN_END_DELIMS: tuple[str, ...] = (
    "<|im_end|>",
    "<|content_model_end_sampling|>",
    "<|end_message|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<end_of_turn>",
    "<｜end▁of▁sentence｜>",
    "<|eot|>",
    "<|eom|>",
    "<|end|>",
    "</s>",
)


def locate_fallback_assistant_span(
    full_str: str,
    norm_msgs: list[dict[str, Any]],
    msg_index: int,
    cursor: int,
    *,
    rc: str,
    rc_s: str,
    content: str,
    content_s: str,
    has_tc: bool,
    tc_anchor: str,
) -> tuple[int | None, int | None]:
    """Fallback character-span locator for multi-turn thinking-stripping templates where prefix rendering diverges.

    Locates the current assistant turn BEFORE searching for ``next_bound`` so a short later user/tool message
    occurring earlier in the conversation cannot truncate or drop the current turn, and supports all major
    tool-call tag families so tool arguments remain scored.
    """
    n_full = len(full_str)
    rc_idx = full_str.find(rc, cursor) if rc_s else -1
    if rc_idx < 0 and rc_s and rc_s != rc:
        rc_idx = full_str.find(rc_s, cursor)
    c_idx, c_len = -1, 0
    if content_s:
        search_from = (rc_idx + len(rc_s)) if rc_idx >= 0 else cursor
        c_idx, c_len = full_str.find(content, search_from), len(content)
        if c_idx < 0 and content_s != content:
            c_idx, c_len = full_str.find(content_s, search_from), len(content_s)

    tc_idx, tc_end = -1, -1
    tc_close_tag: str | None = None
    tc_anchor_end = -1
    if has_tc:
        search_from = max(
            cursor,
            (c_idx + c_len) if c_idx >= 0 else ((rc_idx + len(rc_s)) if rc_idx >= 0 else cursor),
        )
        tc_anchor_idx = full_str.find(tc_anchor, search_from) if tc_anchor else -1
        if tc_anchor_idx >= 0:
            tc_anchor_end = tc_anchor_idx + len(tc_anchor)
        best_open, best_close = -1, None
        for o_tag, cl_tag in _TOOL_CALL_TAG_PAIRS:
            pos = full_str.find(o_tag, search_from)
            if pos >= 0 and (best_open < 0 or pos < best_open):
                best_open, best_close = pos, cl_tag
        if best_open >= 0 and (tc_anchor_idx < 0 or best_open <= tc_anchor_idx):
            tc_idx, tc_close_tag = best_open, best_close
        elif tc_anchor_idx >= 0:
            tc_idx = tc_anchor_idx

    after_body = max(
        cursor,
        (rc_idx + len(rc_s)) if rc_idx >= 0 else cursor,
        (c_idx + c_len) if c_idx >= 0 else cursor,
        tc_anchor_end if tc_anchor_end >= 0 else (tc_idx if tc_idx >= 0 else cursor),
    )
    next_bound = n_full
    for j in range(msg_index + 1, len(norm_msgs)):
        nxt_txt = str(norm_msgs[j].get("content", "")).strip()
        if nxt_txt:
            nb = full_str.find(nxt_txt, after_body)
            if nb >= 0:
                next_bound = nb
                break

    if rc_idx >= next_bound:
        rc_idx = -1
    if c_idx >= next_bound:
        c_idx, c_len = -1, 0
    if tc_idx >= next_bound:
        tc_idx = -1

    if tc_idx >= 0:
        tc_close = full_str.rfind(tc_close_tag, tc_idx, next_bound) if tc_close_tag else -1
        if tc_close >= tc_idx and tc_close_tag:
            tc_end = min(next_bound, tc_close + len(tc_close_tag))
        else:
            best_delim = -1
            for d_tag in _TURN_END_DELIMS:
                dp = full_str.find(d_tag, max(tc_idx, tc_anchor_end), next_bound)
                if dp >= 0 and (best_delim < 0 or dp < best_delim):
                    best_delim = dp
            tc_end = best_delim if best_delim > tc_idx else next_bound
    starts = [p for p in (rc_idx, c_idx, tc_idx) if p >= 0]
    if not starts:
        return None, None
    c_start = min(starts)
    end_candidates = []
    if rc_idx >= 0:
        end_candidates.append(rc_idx + len(rc_s))
    if c_idx >= 0:
        end_candidates.append(c_idx + c_len)
    if tc_end >= 0:
        end_candidates.append(tc_end)
    return c_start, min(next_bound, max(end_candidates))


def resolve_pad_token_id(tok: Any) -> int:
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        raw = getattr(tok, attr, None)
        if isinstance(raw, (list, tuple)):
            raw = raw[0] if raw else None
        if raw is not None:
            try:
                val = int(raw)
                if val >= 0:
                    return val
            except (TypeError, ValueError):
                pass
    return 0

