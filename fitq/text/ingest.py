# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Outside-user calibration text ingestion (D1): plain text, JSONL, directories, categories, or HF datasets.

Accepts any of:
  1. Existing ``sampletext`` or ``fitq-calib-ingest/1`` directory (``tokens.pt`` + ``manifest.json``) -> used directly.
  2. Plain ``.jsonl`` file (lines with ``{"text": ...}``, ``{"content": ...}``, ``{"code": ...}``,
     ``{"messages": [...]}``, ``{"conversations": [...]}``, ``{"prompt": ..., "completion"|"response": ...}``,
     ``{"instruction": ..., "output": ...}``, ``{"question": ..., "answer": ...}``, or
     ``{"problem": ..., "solution": ...}``; optional ``"category"`` / ``"kind"`` tag per record).
  3. Plain ``.txt`` file (paragraphs/text chunked into fixed-length calibration rows).
  4. Directory of ``.jsonl`` / ``.txt`` files (plain uncategorized files work as one uniform bucket!).
  5. ``category=path.jsonl`` (or ``category=path.txt``) pairs (comma-separated or list), with optional
     ``--domain-weights code=0.6,chat=0.4`` weighting.
  6. HuggingFace dataset identifier (``hf:<dataset>`` or ``org/dataset``) when online/cached.

Deterministically tokenizes with the source model's tokenizer and packs into:
  ``<out_dir>/tokens.pt`` (``int64 [rows, seq_len]``) + ``<out_dir>/manifest.json`` (``fitq-calib-ingest/1``).
Resumable when the input signature matches an existing packed directory.
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
from fitq.text.kl_mask import build_token_kl_mask_from_spans, select_chat_window_start
from fitq.text.schema import (
    DEFAULT_V4_CALIB_DOMAIN_WEIGHTS,
    DEFAULT_V4_EVAL_DOMAIN_WEIGHTS,
    allocate_counts as _schema_allocate_counts,
    default_calib_domain_weights_for,
    extract_record_tags,
    extract_sub_domain,
    extract_sub_lang,
)


@dataclass(frozen=True)
class StructuredDoc:
    """Single document loaded for evaluation with optional chat turns, tools, and domain tags."""

    category: str
    messages: list[dict[str, Any]] | None
    text: str
    tools: list[dict[str, Any]] | None = None
    sub_domain: str | None = None
    sub_lang: str | None = None

INGEST_FORMAT = "fitq-calib-ingest/1"
TEXT_EXTS = (".jsonl", ".txt", ".jsonl.gz", ".txt.gz")
DEFAULT_CALIB_PATH = Path(__file__).resolve().parent / "default_calib.jsonl.gz"
DEFAULT_EVAL_PATH = Path(__file__).resolve().parent / "default_eval.jsonl.gz"
FALLBACK_HF_CALIB = "hf:Salesforce/wikitext:wikitext-2-raw-v1"
DEFAULT_CALIB_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
DEFAULT_EVAL_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_V4_EVAL_DOMAIN_WEIGHTS)


def default_calib_source() -> tuple[str, bool]:
    """Return ``(source_spec, is_bundled)`` for default calibration text."""
    if DEFAULT_CALIB_PATH.is_file():
        return str(DEFAULT_CALIB_PATH), True
    return FALLBACK_HF_CALIB, False


def default_eval_source() -> str | None:
    """Return bundled default held-out evaluation text path when present, else None."""
    return str(DEFAULT_EVAL_PATH) if DEFAULT_EVAL_PATH.is_file() else None


def _text_file_kind(path: Path) -> str | None:
    """Return ``'jsonl'`` or ``'txt'`` for supported plain or gzipped text files, else None."""
    name = path.name.lower()
    if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
        return "jsonl"
    if name.endswith(".txt") or name.endswith(".txt.gz"):
        return "txt"
    return None


def _open_text_auto(path: Path, *, errors: str | None = None):
    """Open plain UTF-8 or gzip-compressed text files transparently."""
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors=errors or "strict")
    return open(path, "r", encoding="utf-8", errors=errors or "strict")
_LOCAL_FILE_EXTS = frozenset({
    ".jsonl", ".txt", ".json", ".csv", ".tsv", ".parquet", ".pt", ".pth", ".bin",
    ".gz", ".bz2", ".xz", ".tar", ".zip", ".md", ".yaml", ".yml",
})
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def is_hf_dataset_spec(src: str) -> bool:
    """True iff ``src`` is an explicit HuggingFace dataset spec (``hf:...``) or an extensionless ``org/repo`` hub ID.

    Missing local file paths like ``data/calib.jsonl``, ``./foo/bar.txt``, ``/abs/path``, or multi-segment
    ``a/b/c`` are NEVER mistaken for HuggingFace datasets.
    """
    s = str(src).strip()
    if not s:
        return False
    if s.startswith("hf:"):
        return True
    if Path(s).exists():
        return False
    if s.startswith(("/", ".", "~")):
        return False
    base = s.split(":", 1)[0]
    if base.count("/") != 1:
        return False
    org, repo = base.split("/", 1)
    if not org or not repo:
        return False
    if Path(repo).suffix.lower() in _LOCAL_FILE_EXTS:
        return False
    return True


class IngestError(ValueError):
    """Hard refusal for invalid or empty calibration text inputs."""


def is_prebuilt_calib_dir(path: Path | str) -> bool:
    """True when ``path`` is an existing packed calibration directory (``tokens.pt`` + ``manifest.json``)."""
    p = Path(path)
    return p.is_dir() and (p / "tokens.pt").is_file() and (p / "manifest.json").is_file()


def parse_domain_weights(raw: str | dict[str, float] | None) -> dict[str, float] | None:
    """Parse ``code=0.6,chat=0.4`` into normalized positive weights."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        items = {}
        for k, v in raw.items():
            ks = str(k).strip()
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise IngestError(f"--domain-weights {k!r}={v!r}: weight must be a number") from None
            if not ks or not math.isfinite(fv) or fv <= 0.0:
                raise IngestError(f"--domain-weights {k!r}={v!r}: weight must be finite and > 0")
            items[ks] = fv
    else:
        s = str(raw).strip()
        if not s:
            return None
        items = {}
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise IngestError(f"--domain-weights {part!r}: expected category=weight (e.g. code=0.6,chat=0.4)")
            k, v = part.split("=", 1)
            k = k.strip()
            try:
                fv = float(v.strip())
            except ValueError:
                raise IngestError(f"--domain-weights {part!r}: weight must be a number") from None
            if not k or not math.isfinite(fv) or fv <= 0.0:
                raise IngestError(f"--domain-weights {part!r}: weight must be finite and > 0")
            items[k] = fv
    if not items:
        return None
    tot = sum(items.values())
    return {k: v / tot for k, v in sorted(items.items())}


def parse_text_specs(specs: str | list[str] | tuple[str, ...]) -> list[tuple[str | None, str]]:
    """Parse ``--text`` specs into ``[(category_or_None, source_str), ...]``.

    Supports:
      - single path: ``/path/to/calib.jsonl`` -> ``[(None, '/path/to/calib.jsonl')]``
      - category pair: ``code=/path/code.jsonl`` -> ``[('code', '/path/code.jsonl')]``
      - comma-separated pairs: ``code=a.jsonl,chat=b.jsonl`` -> ``[('code', 'a.jsonl'), ('chat', 'b.jsonl')]``
      - list of specs (from repeatable ``--text``)
    """
    raw_list = [specs] if isinstance(specs, (str, Path)) else list(specs)
    out: list[tuple[str | None, str]] = []
    for item in raw_list:
        s = str(item).strip()
        if not s:
            continue
        # Only split on commas when at least one part has category=path or multiple existing paths
        parts = [p.strip() for p in s.split(",")] if ("," in s and ("=" in s or not Path(s).exists())) else [s]
        for p in parts:
            if not p:
                continue
            if "=" in p and not Path(p).exists():
                cat, src = p.split("=", 1)
                cat, src = cat.strip(), src.strip()
                if not cat or not src:
                    raise IngestError(f"invalid category=path text spec: {p!r}")
                out.append((cat, src))
            else:
                out.append((None, p))
    if not out:
        raise IngestError("no calibration text sources provided")
    return out


_SHAREGPT_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def _has_reasoning_trace(msgs: list[dict[str, Any]], *, st: Any = None) -> bool:
    """Return True when any assistant turn carries an explicit reasoning trace (``reasoning_content`` or think tags)."""
    from fitq.text.schema import reasoning_tag_pairs

    tags = reasoning_tag_pairs(st)
    for m in msgs:
        if str(m.get("role", "")).strip().lower() != "assistant":
            continue
        for rk in ("reasoning_content", "thinking", "reasoning"):
            rc = m.get(rk)
            if isinstance(rc, str) and rc.strip():
                return True
        content = str(m.get("content", ""))
        if any((s in content or e in content) for s, e in tags):
            return True
    return False


def _normalize_tool_calls(tc: list[Any]) -> list[Any]:
    """Parse JSON-string ``function.arguments`` into dicts when valid JSON objects so strict HF Jinja templates render cleanly."""
    out: list[Any] = []
    for item in tc:
        if not isinstance(item, dict):
            out.append(item)
            continue
        item_c = dict(item)
        fn = item_c.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            raw_args = fn["arguments"].strip()
            if raw_args.startswith("{"):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        fn_c = dict(fn)
                        fn_c["arguments"] = parsed
                        item_c["function"] = fn_c
                except json.JSONDecodeError:
                    pass
        out.append(item_c)
    return out


def _merge_leading_system_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse consecutive leading ``system`` messages into one so templates never emit duplicate system blocks."""
    if len(msgs) <= 1 or str(msgs[0].get("role", "")).strip().lower() != "system":
        return msgs
    i = 0
    sys_parts: list[str] = []
    while i < len(msgs) and str(msgs[i].get("role", "")).strip().lower() == "system":
        part = str(msgs[i].get("content", "")).strip()
        if part:
            sys_parts.append(part)
        i += 1
    if i <= 1:
        return msgs
    merged: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}] if sys_parts else []
    merged.extend(msgs[i:])
    return merged


_CHAT_TEMPLATE_TOOLS_FALLBACKS: int = 0


def _extract_record_tools(obj: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract optional non-empty OpenAI/HF tool definitions from a record's ``tools`` field.

    Accepts a list of tool definition dicts or a JSON-encoded string representing such a list.
    Returns ``None`` when absent, empty, or not a valid list of tool dicts.
    """
    raw = obj.get("tools")
    if isinstance(raw, str):
        s = raw.strip()
        if not s.startswith("["):
            return None
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list) or not raw:
        return None
    tools = [t for t in raw if isinstance(t, dict) and t]
    return tools if tools else None


def _apply_chat_template_safe(
    tok: Any,
    msgs: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
    tools: list[dict[str, Any]] | None = None,
) -> str | None:
    """Call ``tok.apply_chat_template`` passing ``enable_thinking`` and optional ``tools`` when accepted.

    When ``tools`` is non-empty and the tokenizer/template rejects ``tools=`` (via ``TypeError`` or a
    Jinja ``TemplateError`` / runtime error), falls back cleanly by retrying without ``tools=`` and
    increments ``_CHAT_TEMPLATE_TOOLS_FALLBACKS``. When ``tools`` is absent or empty, behavior is
    byte-identical to calling without ``tools``.
    """
    global _CHAT_TEMPLATE_TOOLS_FALLBACKS
    if not hasattr(tok, "apply_chat_template"):
        return None
    norm = _merge_leading_system_messages(msgs)
    has_tools = isinstance(tools, list) and len(tools) > 0

    def _try_call(**kwargs: Any) -> tuple[bool, str | None, BaseException | None]:
        try:
            rendered = tok.apply_chat_template(
                norm,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
            if isinstance(rendered, str) and rendered.strip():
                return True, rendered, None
            return True, None, None
        except Exception as exc:
            return False, None, exc

    if has_tools:
        ok, rendered, exc = _try_call(enable_thinking=enable_thinking, tools=tools)
        if ok:
            return rendered
        if isinstance(exc, TypeError):
            ok2, rendered2, _ = _try_call(tools=tools)
            if ok2:
                return rendered2
        _CHAT_TEMPLATE_TOOLS_FALLBACKS += 1
        ok3, rendered3, exc3 = _try_call(enable_thinking=enable_thinking)
        if ok3:
            return rendered3
        if isinstance(exc3, TypeError):
            ok4, rendered4, _ = _try_call()
            if ok4:
                return rendered4
        return None

    ok, rendered, exc = _try_call(enable_thinking=enable_thinking)
    if ok:
        return rendered
    if isinstance(exc, TypeError):
        ok2, rendered2, _ = _try_call()
        if ok2:
            return rendered2
    return None


def _render_chat_messages(
    msgs: list[dict[str, Any]],
    tok: Any,
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool | None = None,
    tools: list[dict[str, Any]] | None = None,
    st: Any = None,
) -> str:
    """Format normalized chat messages using the model's chat template when available.

    Disables thinking mode (``enable_thinking=False``) for records without an explicit reasoning trace
    (no ``reasoning_content`` and no reasoning tag in assistant turns) so thinking-capable templates do
    not inject high-effort reasoning system prompts before non-reasoning replies. Passes optional
    ``tools`` definitions natively when supported by the tokenizer's chat template.
    """
    from fitq.text.schema import reasoning_tag_pairs

    if not msgs:
        return ""
    norm = _merge_leading_system_messages(msgs)
    want_thinking = _has_reasoning_trace(norm, st=st) if enable_thinking is None else bool(enable_thinking)
    rendered = _apply_chat_template_safe(
        tok,
        norm,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=want_thinking,
        tools=tools,
    )
    if rendered is not None:
        return rendered
    t_start, t_end = reasoning_tag_pairs(st)[0]
    lines: list[str] = []
    if isinstance(tools, list) and tools:
        lines.append(f"tools: {json.dumps(tools, ensure_ascii=False, sort_keys=True)}")
    for m in norm:
        body = str(m.get("content", ""))
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc.strip():
            body = f"{t_start}\n{rc.strip()}\n{t_end}\n{body}" if body.strip() else f"{t_start}\n{rc.strip()}\n{t_end}"
        tc = m.get("tool_calls") or m.get("function_call")
        if tc and not body.strip():
            body = json.dumps(tc, ensure_ascii=False, sort_keys=True)
        elif tc:
            body = f"{body}\n{json.dumps(tc, ensure_ascii=False, sort_keys=True)}"
        lines.append(f"{m['role']}: {body}")
    return "\n".join(lines)


def _extract_message_content(raw: Any) -> str:
    """Extract plain text from a message content field (string or OpenAI/VLM list of content blocks)."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _extract_reasoning_text(m: dict[str, Any]) -> str | None:
    """Extract non-empty reasoning text from OpenAI/HF chat turn keys (reasoning_content / thinking / reasoning)."""
    for key in ("reasoning_content", "thinking", "reasoning"):
        val = m.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _message_char_len(m: dict[str, Any]) -> int:
    n = len(str(m.get("content", "")))
    rc = m.get("reasoning_content")
    if isinstance(rc, str):
        n += len(rc)
    tc = m.get("tool_calls") or m.get("function_call")
    if tc:
        try:
            n += len(json.dumps(tc, ensure_ascii=False))
        except Exception:
            n += 32
    return n


def _extract_record_chat_or_text(obj: dict) -> tuple[list[dict[str, Any]] | None, str]:
    """Extract normalized ``(chat_messages, plain_text)`` from a JSONL / Hugging Face record.

    Structured chat schemas (``messages``, ``conversations``) are checked BEFORE generic ``text``/``content``
    so user/HF chat datasets that also carry a summary ``text`` field still receive proper chat-template
    formatting and assistant-turn evaluation masking.
    Returns ``(msgs, "")`` for structured chat/turn schemas (``messages``, ``conversations``,
    ``prompt``+``response``/``code``, ``instruction``+``output``, ``question``+``answer``,
    ``problem``+``solution``), ``(None, text)`` for plain-text schemas (``text``, ``content``,
    ``prompt``+``completion``, ``code``), or ``(None, "")`` when empty/unrecognized.
    """
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        norm: list[dict[str, Any]] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            content_s = _extract_message_content(m.get("content"))
            rc_s = _extract_reasoning_text(m)
            tc = m.get("tool_calls")
            has_tc = isinstance(tc, list) and len(tc) > 0
            fc = m.get("function_call")
            has_fc = isinstance(fc, dict) and len(fc) > 0
            if content_s.strip() or rc_s is not None or has_tc or has_fc:
                entry: dict[str, Any] = {
                    "role": str(m.get("role") or "user").strip() or "user",
                    "content": content_s,
                }
                if rc_s is not None:
                    entry["reasoning_content"] = rc_s
                if has_tc:
                    entry["tool_calls"] = _normalize_tool_calls(tc)
                if has_fc:
                    entry["function_call"] = fc
                for meta_k in ("name", "tool_call_id"):
                    mv = m.get(meta_k)
                    if isinstance(mv, str) and mv.strip():
                        entry[meta_k] = mv.strip()
                norm.append(entry)
        if norm:
            return norm, ""

    convs = obj.get("conversations")
    if isinstance(convs, list) and convs:
        norm = []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            raw_role = str(turn.get("from") or turn.get("role") or "user").strip().lower()
            role = _SHAREGPT_ROLE_MAP.get(raw_role, raw_role or "user")
            raw_val = turn.get("value") if turn.get("value") is not None else turn.get("content")
            val_s = _extract_message_content(raw_val).strip()
            rc_s = _extract_reasoning_text(turn)
            tc = turn.get("tool_calls")
            has_tc = isinstance(tc, list) and len(tc) > 0
            fc = turn.get("function_call")
            has_fc = isinstance(fc, dict) and len(fc) > 0
            if val_s or rc_s is not None or has_tc or has_fc:
                entry = {"role": role, "content": val_s}
                if rc_s is not None:
                    entry["reasoning_content"] = rc_s
                if has_tc:
                    entry["tool_calls"] = _normalize_tool_calls(tc)
                if has_fc:
                    entry["function_call"] = fc
                for meta_k in ("name", "tool_call_id"):
                    mv = turn.get(meta_k)
                    if isinstance(mv, str) and mv.strip():
                        entry[meta_k] = mv.strip()
                norm.append(entry)
        if norm:
            return norm, ""

    if isinstance(obj.get("text"), str) and obj["text"].strip():
        return None, obj["text"]
    if isinstance(obj.get("content"), str) and obj["content"].strip():
        return None, obj["content"]
    if isinstance(obj.get("prompt"), str) and isinstance(obj.get("completion"), str):
        combined = obj["prompt"] + obj["completion"]
        if combined.strip():
            return None, combined
    if isinstance(obj.get("prompt"), str) and isinstance(obj.get("response"), str):
        if obj["prompt"].strip() and obj["response"].strip():
            return [
                {"role": "user", "content": obj["prompt"].strip()},
                {"role": "assistant", "content": obj["response"].strip()},
            ], ""

    if isinstance(obj.get("instruction"), str) and isinstance(obj.get("output"), str):
        instr = obj["instruction"].strip()
        out = obj["output"].strip()
        if instr and out:
            inp = obj.get("input")
            user_text = f"{instr}\n\n{inp.strip()}" if isinstance(inp, str) and inp.strip() else instr
            return [{"role": "user", "content": user_text}, {"role": "assistant", "content": out}], ""

    for q_key, a_key in (("question", "answer"), ("problem", "solution"), ("prompt", "code")):
        if isinstance(obj.get(q_key), str) and isinstance(obj.get(a_key), str):
            q_val = obj[q_key].strip()
            a_val = obj[a_key].strip()
            if q_val and a_val:
                return [{"role": "user", "content": q_val}, {"role": "assistant", "content": a_val}], ""

    if isinstance(obj.get("code"), str) and obj["code"].strip():
        return None, obj["code"]
    return None, ""


def _render_record_text(obj: dict, tok: Any) -> str:
    """Extract plain text from a JSONL / Hugging Face record.

    Supports common public schemas:
      - ``text``, ``content``
      - ``prompt`` + ``completion`` (raw concatenation) or ``prompt`` + ``response`` / ``code`` (chat turn)
      - ``messages`` (OpenAI / Hugging Face chat format)
      - ``conversations`` (ShareGPT ``from``/``value`` or ``role``/``content`` chat format)
      - ``instruction`` (+ optional ``input``) + ``output`` (Alpaca format)
      - ``question`` + ``answer`` (QA / math datasets such as GSM8K)
      - ``problem`` + ``solution`` (math / reasoning datasets)
      - ``code`` (standalone code field)
    """
    msgs, plain = _extract_record_chat_or_text(obj)
    if msgs is not None:
        tools = _extract_record_tools(obj)
        return _render_chat_messages(msgs, tok, tools=tools)
    return plain


def _extract_record_sub_domain(obj: dict) -> str | None:
    """Extract optional normalized ``sub_domain`` tag from a JSONL / HF record, else ``None``."""
    return extract_sub_domain(obj)


def _extract_record_sub_lang(obj: dict) -> str | None:
    """Extract optional normalized ``sub_lang`` tag from a JSONL / HF record, else ``None``."""
    return extract_sub_lang(obj)


def _read_jsonl_file_meta(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None, str | None]]:
    out: list[tuple[str, str, str | None, str | None]] = []
    for d in _read_jsonl_structured(path, default_cat, explicit_cat=explicit_cat, max_chars=max_chars):
        txt = _render_structured_doc(d, tok)
        if txt.strip():
            out.append((d.category, txt, d.sub_domain, d.sub_lang))
    return out


def _read_jsonl_file_tagged(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None]]:
    return [
        (cat, txt, sl)
        for cat, txt, _sd, sl in _read_jsonl_file_meta(
            path, default_cat, tok, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


def _read_jsonl_file(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str]]:
    return [
        (cat, txt)
        for cat, txt, _ in _read_jsonl_file_tagged(
            path, default_cat, tok, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


def _read_txt_file(path: Path, default_cat: str, *, max_chars: int | None = None) -> list[tuple[str, str]]:
    """Read a plain or gzipped ``.txt`` file preserving continuous documents intact.

    Splits only on explicit document-break markers (form feed ``\\f`` or ``<|endoftext|>``) when present;
    never shatters a single continuous document on paragraph breaks (``\\n\\n``) so packing and evaluation
    slice contiguous, unbroken in-order windows instead of shuffling isolated paragraphs.
    """
    if max_chars is not None and (path.name.lower().endswith(".gz") or path.stat().st_size > max_chars):
        with _open_text_auto(path, errors="replace") as f:
            raw = f.read(max_chars)
    else:
        with _open_text_auto(path) as f:
            raw = f.read()
    if not raw.strip():
        return []
    for sep in ("\f", "<|endoftext|>"):
        if sep in raw:
            chunks = [c.strip() for c in raw.split(sep) if c.strip()]
            if chunks:
                return [(default_cat, c) for c in chunks]
    return [(default_cat, raw.strip())]


def _load_hf_dataset_meta(
    spec: str,
    default_cat: str,
    tok: Any,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None, str | None]]:
    out: list[tuple[str, str, str | None, str | None]] = []
    for d in _load_hf_structured(spec, default_cat, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars):
        txt = _render_structured_doc(d, tok)
        if txt.strip():
            out.append((d.category, txt, d.sub_domain, d.sub_lang))
    return out


def _load_hf_dataset_tagged(
    spec: str,
    default_cat: str,
    tok: Any,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None]]:
    return [
        (cat, txt, sl)
        for cat, txt, _sd, sl in _load_hf_dataset_meta(
            spec, default_cat, tok, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


def _load_hf_dataset(
    spec: str,
    default_cat: str,
    tok: Any,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str]]:
    return [
        (cat, txt)
        for cat, txt, _ in _load_hf_dataset_tagged(
            spec, default_cat, tok, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


_SHA_CHUNK = 1 << 24  # 16 MiB streaming SHA-256 chunks (never loads multi-GB files into RAM!)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_SHA_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint_sources(specs: list[tuple[str | None, str]]) -> tuple[list[dict], list[tuple[str, str, Path | str, bool]]]:
    """Stream-hash all local input sources BEFORE reading/parsing/tokenizing (enables instant cache-hit resume!).

    Returns ``(src_meta, plan_items)`` where each plan item is ``(kind, category, path_or_hf_spec, explicit_cat)``.
    """
    src_meta: list[dict] = []
    plan_items: list[tuple[str, str, Path | str, bool]] = []
    for cat_override, src in specs:
        explicit = cat_override is not None
        p = Path(src)
        if p.is_file():
            kind = _text_file_kind(p)
            if kind is None:
                raise IngestError(f"{p}: unsupported text file extension {p.suffix!r} (expected .jsonl, .jsonl.gz, .txt, or .txt.gz)")
            cat = cat_override or "general"
            sha = _sha256_file(p)
            src_meta.append({"kind": kind, "name": p.name, "category": cat, "sha256": sha})
            plan_items.append((kind, cat, p, explicit))
        elif p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file() and _text_file_kind(f) is not None)
            if not files:
                raise IngestError(f"{p}: directory contains no .jsonl/.jsonl.gz or .txt/.txt.gz calibration files")
            for f in files:
                stem = f.name[:-len(".jsonl.gz")] if f.name.lower().endswith(".jsonl.gz") else (
                    f.name[:-len(".txt.gz")] if f.name.lower().endswith(".txt.gz") else f.stem
                )
                cat = cat_override or ("general" if len(files) == 1 else stem)
                sha = _sha256_file(f)
                kind = _text_file_kind(f) or "txt"
                src_meta.append({"kind": kind, "name": str(f.relative_to(p)), "category": cat, "sha256": sha})
                plan_items.append((kind, cat, f, explicit))
        elif is_hf_dataset_spec(src):
            cat = cat_override or "general"
            src_meta.append({"kind": "hf_dataset", "name": src, "category": cat})
            plan_items.append(("hf_dataset", cat, src, explicit))
        else:
            raise IngestError(f"calibration text source not found: {src!r}")
    return src_meta, plan_items


def _read_jsonl_structured(
    path: Path,
    default_cat: str,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[StructuredDoc]:
    """Read a JSONL/JSONL.GZ file into ``StructuredDoc`` items preserving optional ``sub_domain``/``sub_lang``."""
    docs: list[StructuredDoc] = []
    seen_chars = 0
    with _open_text_auto(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise IngestError(f"{path}:{lineno}: invalid JSON ({e})") from None
            if not isinstance(obj, dict):
                raise IngestError(f"{path}:{lineno}: expected JSON object")
            if explicit_cat:
                cat = default_cat
            else:
                cat = str(obj.get("category") or obj.get("kind") or default_cat).strip() or default_cat
            sub_dom, sub_lang = extract_record_tags(obj)
            msgs, plain = _extract_record_chat_or_text(obj)
            if msgs is not None:
                tools = _extract_record_tools(obj)
                docs.append(StructuredDoc(cat, msgs, "", tools, sub_dom, sub_lang))
                seen_chars += sum(_message_char_len(m) for m in msgs)
            elif plain.strip():
                docs.append(StructuredDoc(cat, None, plain, None, sub_dom, sub_lang))
                seen_chars += len(plain)
            if max_chars is not None and seen_chars >= max_chars:
                break
    return docs


def _load_hf_structured(
    spec: str,
    default_cat: str,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[StructuredDoc]:
    ds_name = spec[3:] if spec.startswith("hf:") else spec
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as e:
        raise IngestError(
            f"HuggingFace dataset {ds_name!r} requires the 'datasets' package (pip install datasets)"
        ) from e
    parts = ds_name.split(":", 2)
    name = parts[0]
    subset = (parts[1] or None) if len(parts) >= 2 else None
    split = (parts[2] or "train") if len(parts) == 3 else "train"
    try:
        ds = load_dataset(name, subset, split=split, streaming=True)
    except Exception as e:
        raise IngestError(f"failed to load HuggingFace dataset {ds_name!r}: {e}") from None
    docs: list[StructuredDoc] = []
    seen_chars = 0
    for idx, row in enumerate(ds):
        if idx >= max_docs:
            break
        if isinstance(row, dict):
            if explicit_cat:
                cat = default_cat
            else:
                cat = str(row.get("category") or row.get("kind") or default_cat).strip() or default_cat
            sub_dom, sub_lang = extract_record_tags(row)
            msgs, plain = _extract_record_chat_or_text(row)
            if msgs is not None:
                tools = _extract_record_tools(row)
                docs.append(StructuredDoc(cat, msgs, "", tools, sub_dom, sub_lang))
                seen_chars += sum(_message_char_len(m) for m in msgs)
            elif plain.strip():
                docs.append(StructuredDoc(cat, None, plain, None, sub_dom, sub_lang))
                seen_chars += len(plain)
            if max_chars is not None and seen_chars >= max_chars:
                break
    if not docs:
        raise IngestError(
            f"HuggingFace dataset {ds_name!r} yielded 0 non-empty text records "
            "(supported columns: text, content, code, messages, conversations, "
            "prompt+completion/response/code, instruction+output, question+answer, problem+solution)"
        )
    return docs


def _load_plan_structured_documents(
    plan_items: list[tuple[str, str, Path | str, bool]],
    *,
    max_chars_per_source: int | None = None,
) -> list[StructuredDoc]:
    """Load all plan items preserving structured chat turns, optional tools, and sub_domain/sub_lang tags."""
    docs: list[StructuredDoc] = []
    for kind, cat, target, explicit in plan_items:
        if kind == "jsonl":
            docs.extend(_read_jsonl_structured(Path(target), cat, explicit_cat=explicit, max_chars=max_chars_per_source))
        elif kind == "txt":
            for c, txt in _read_txt_file(Path(target), cat, max_chars=max_chars_per_source):
                docs.append(StructuredDoc(c, None, txt))
        elif kind == "hf_dataset":
            docs.extend(_load_hf_structured(str(target), cat, explicit_cat=explicit, max_chars=max_chars_per_source))
    if not docs:
        raise IngestError("text sources contained 0 non-empty documents")
    return docs


def _load_plan_documents_meta(
    plan_items: list[tuple[str, str, Path | str, bool]],
    tok: Any,
    *,
    max_chars_per_source: int | None = None,
) -> list[tuple[str, str, str | None, str | None]]:
    docs: list[tuple[str, str, str | None, str | None]] = []
    for kind, cat, target, explicit in plan_items:
        if kind == "jsonl":
            docs.extend(_read_jsonl_file_meta(Path(target), cat, tok, explicit_cat=explicit, max_chars=max_chars_per_source))
        elif kind == "txt":
            for c, txt in _read_txt_file(Path(target), cat, max_chars=max_chars_per_source):
                docs.append((c, txt, None, None))
        elif kind == "hf_dataset":
            docs.extend(_load_hf_dataset_meta(str(target), cat, tok, explicit_cat=explicit, max_chars=max_chars_per_source))
    if not docs:
        raise IngestError("calibration text sources contained 0 non-empty documents")
    return docs


def _load_plan_documents_tagged(
    plan_items: list[tuple[str, str, Path | str, bool]],
    tok: Any,
    *,
    max_chars_per_source: int | None = None,
) -> list[tuple[str, str, str | None]]:
    return [
        (cat, txt, sl)
        for cat, txt, _sd, sl in _load_plan_documents_meta(plan_items, tok, max_chars_per_source=max_chars_per_source)
    ]


def _load_plan_documents(
    plan_items: list[tuple[str, str, Path | str, bool]],
    tok: Any,
    *,
    max_chars_per_source: int | None = None,
) -> list[tuple[str, str]]:
    return [
        (cat, txt)
        for cat, txt, _ in _load_plan_documents_tagged(plan_items, tok, max_chars_per_source=max_chars_per_source)
    ]


def _collect_documents(specs: list[tuple[str | None, str]], tok: Any) -> tuple[list[tuple[str, str]], list[dict]]:
    """Collect ``[(category, text), ...]`` and source fingerprints from all specs."""
    src_meta, plan_items = _fingerprint_sources(specs)
    docs = _load_plan_documents(plan_items, tok)
    return docs, src_meta


def _encode_tokens(tok: Any, text: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    if hasattr(ids, "flatten") and hasattr(ids, "tolist"):
        return [int(x) for x in ids.flatten().tolist()]
    return [int(x) for x in ids]


def _encode_batch(tok: Any, texts: list[str]) -> list[list[int]]:
    """Fast batched tokenization with clean fallback to per-document ``tok.encode`` for custom/stub tokenizers."""
    if not texts:
        return []
    if callable(tok):
        try:
            enc = tok(texts, add_special_tokens=False)
            raw = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "__getitem__") else None
            if isinstance(raw, list) and len(raw) == len(texts):
                return [[int(x) for x in row] for row in raw]
        except Exception:
            pass
    return [_encode_tokens(tok, t) for t in texts]


def _tokenizer_identity(model_path: Path, tok: Any) -> dict:
    """Deterministic tokenizer fingerprint so switching models never silently reuses another model's tokens."""
    vocab_size = getattr(tok, "vocab_size", None)
    if vocab_size is None and hasattr(tok, "__len__"):
        try:
            vocab_size = len(tok)
        except Exception:
            vocab_size = None
    file_hashes: dict[str, str] = {}
    if model_path.is_dir():
        for fname in _TOKENIZER_FILES:
            fp = model_path / fname
            if fp.is_file():
                file_hashes[fname] = _sha256_file(fp)
    return {
        "model_name": model_path.name,
        "tokenizer_class": type(tok).__name__,
        "vocab_size": int(vocab_size) if isinstance(vocab_size, int) else None,
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "bos_token_id": getattr(tok, "bos_token_id", None),
        "files_sha256": file_hashes,
    }


def _stratified_doc_order(
    n: int,
    sub_langs: list[str | None] | None,
    rng: random.Random,
) -> tuple[list[int], list[str] | None]:
    """Return ``(doc_order, active_group_keys_or_None)``.

    When ``sub_langs`` provides at least 2 distinct non-empty groups, shuffles deterministically
    within each ``sub_lang`` group and interleaves indices round-robin across groups so small
    calibration draws hit every language evenly. When ``sub_langs`` is absent or has < 2 groups,
    falls back to a single uniform ``rng.shuffle`` (byte-identical to unstratified behavior).
    """
    if sub_langs is None or len(sub_langs) != n:
        order = list(range(n))
        rng.shuffle(order)
        return order, None
    non_empty = {s for s in sub_langs if isinstance(s, str) and s}
    if len(non_empty) < 2:
        order = list(range(n))
        rng.shuffle(order)
        return order, None

    groups: dict[str, list[int]] = {}
    for idx, sl in enumerate(sub_langs):
        key = sl if (isinstance(sl, str) and sl) else ""
        groups.setdefault(key, []).append(idx)
    keys = sorted(groups.keys())
    for k in keys:
        rng.shuffle(groups[k])
    rng.shuffle(keys)

    order = []
    pos = 0
    while True:
        progressed = False
        for k in keys:
            if pos < len(groups[k]):
                order.append(groups[k][pos])
                progressed = True
        if not progressed:
            break
        pos += 1
    return order, keys


def _render_structured_doc(doc: StructuredDoc, tok: Any) -> str:
    """Render a ``StructuredDoc`` into text using the model's chat template for chat records."""
    if doc.messages is not None:
        return _render_chat_messages(doc.messages, tok, tools=doc.tools)
    return doc.text


def _doc_kl_mask(doc: StructuredDoc | None, rendered: str, ids: list[int], tok: Any) -> list[bool]:
    """Compute token-aligned KL mask for one document (assistant-only for chat, all-True for raw text)."""
    if doc is None or doc.messages is None:
        return [True] * len(ids)
    has_asst = any(str(m.get("role", "")).strip().lower() == "assistant" for m in doc.messages)
    if not has_asst:
        return [False] * len(ids)
    want_thinking = _has_reasoning_trace(doc.messages)
    spans = find_assistant_token_spans(doc.messages, tok, rendered, ids, enable_thinking=want_thinking, tools=doc.tools)
    return build_token_kl_mask_from_spans(len(ids), spans)


def _pack_single_bucket(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
    chat_docs: list[StructuredDoc | None] | None = None,
    bucket_sd: str | None = None,
) -> tuple[list[list[int]], list[list[bool]], list[bool], list[tuple[str | None, str | None]]]:
    """Pack one homogeneous bucket (category or sub-domain) into ``seq_len`` rows with aligned ``kl_mask``."""
    order, strat_keys = _stratified_doc_order(len(texts), sub_langs, rng)
    step = max(1, int(batch_size))
    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    need_tokens = (cap * int(seq_len)) if cap is not None else None

    if not prefer_unbroken and not no_stitch:
        stream: list[int] = []
        m_stream: list[bool] = []
        for off in range(0, len(order), step):
            batch_indices = order[off : off + step]
            batch_texts = [texts[idx] for idx in batch_indices]
            for doc_idx, txt, ids in zip(batch_indices, batch_texts, _encode_batch(tok, batch_texts)):
                if not ids:
                    continue
                cdoc = chat_docs[doc_idx] if (chat_docs is not None and doc_idx < len(chat_docs)) else None
                stream.extend(ids)
                stream.append(eos_id)
                m_stream.extend(_doc_kl_mask(cdoc, txt, ids, tok))
                m_stream.append(False)
                if need_tokens is not None and len(stream) >= need_tokens:
                    break
            if need_tokens is not None and len(stream) >= need_tokens:
                break
        rows: list[list[int]] = []
        masks: list[list[bool]] = []
        limit = len(stream) - seq_len + 1
        for off in range(0, limit, seq_len):
            rows.append(stream[off : off + seq_len])
            masks.append(m_stream[off : off + seq_len])
            if cap is not None and len(rows) >= cap:
                break
        return rows, masks, [False] * len(rows), [(bucket_sd, None)] * len(rows)

    RowRec = tuple[list[int], list[bool], tuple[str | None, str | None]]
    first_unbroken: list[RowRec] = []
    first_unbroken_by_sl: dict[str, list[RowRec]] = {k: [] for k in strat_keys} if strat_keys else {}
    extra_doc_chunks: list[list[RowRec]] = []
    fb_by_sl: dict[str, tuple[list[int], list[bool]]] = {k: ([], []) for k in strat_keys} if strat_keys else {}
    fallback_stream: list[int] = []
    fallback_mask: list[bool] = []
    per_sl_cap = int(math.ceil(cap / len(strat_keys))) + 1 if (strat_keys and cap is not None) else None
    per_sl_tok_need = (per_sl_cap * int(seq_len)) if per_sl_cap is not None else None

    for off in range(0, len(order), step):
        batch_indices = order[off : off + step]
        batch_texts = [texts[idx] for idx in batch_indices]
        for doc_idx, txt, ids in zip(batch_indices, batch_texts, _encode_batch(tok, batch_texts)):
            if not ids:
                continue
            cdoc = chat_docs[doc_idx] if (chat_docs is not None and doc_idx < len(chat_docs)) else None
            dmask = _doc_kl_mask(cdoc, txt, ids, tok)
            n_tok = len(ids)
            doc_sd = sub_domains[doc_idx] if (sub_domains is not None and doc_idx < len(sub_domains)) else bucket_sd
            doc_sl = sub_langs[doc_idx] if (sub_langs is not None and doc_idx < len(sub_langs)) else None
            meta = (doc_sd if doc_sd is not None else bucket_sd, doc_sl)
            sl_key = (doc_sl if (isinstance(doc_sl, str) and doc_sl) else "") if strat_keys is not None else ""
            if n_tok >= seq_len:
                w0 = select_chat_window_start(dmask, seq_len) if (cdoc is not None and cdoc.messages is not None) else 0
                item0: RowRec = (ids[w0 : w0 + seq_len], dmask[w0 : w0 + seq_len], meta)
                if strat_keys is not None and sub_langs is not None:
                    first_unbroken_by_sl[sl_key].append(item0)
                else:
                    first_unbroken.append(item0)
                chunks = [
                    (ids[co : co + seq_len], dmask[co : co + seq_len], meta)
                    for co in range(w0 + seq_len, n_tok - seq_len + 1, seq_len)
                ]
                if chunks:
                    extra_doc_chunks.append(chunks)
                if strat_keys is None and cap is not None and len(first_unbroken) >= cap:
                    break
                if not no_stitch:
                    end_cov = w0 + seq_len * (1 + len(chunks))
                    rem_tok, rem_m = ids[end_cov:], dmask[end_cov:]
                    if rem_tok:
                        if strat_keys is not None:
                            st_s, st_m = fb_by_sl[sl_key]
                            if per_sl_tok_need is None or len(st_s) < per_sl_tok_need:
                                st_s.extend(rem_tok)
                                st_s.append(eos_id)
                                st_m.extend(rem_m)
                                st_m.append(False)
                        elif need_tokens is None or len(fallback_stream) < need_tokens:
                            fallback_stream.extend(rem_tok)
                            fallback_stream.append(eos_id)
                            fallback_mask.extend(rem_m)
                            fallback_mask.append(False)
            elif not no_stitch:
                if strat_keys is not None:
                    st_s, st_m = fb_by_sl[sl_key]
                    if per_sl_tok_need is None or len(st_s) < per_sl_tok_need:
                        st_s.extend(ids)
                        st_s.append(eos_id)
                        st_m.extend(dmask)
                        st_m.append(False)
                elif need_tokens is None or len(fallback_stream) < need_tokens:
                    fallback_stream.extend(ids)
                    fallback_stream.append(eos_id)
                    fallback_mask.extend(dmask)
                    fallback_mask.append(False)
        if strat_keys is None:
            if cap is not None and len(first_unbroken) >= cap:
                break
        elif per_sl_cap is not None and all(len(first_unbroken_by_sl[k]) >= per_sl_cap for k in strat_keys):
            break

    if strat_keys is not None:
        pos = 0
        while True:
            progressed = False
            for k in strat_keys:
                bucket_k = first_unbroken_by_sl[k]
                if pos < len(bucket_k):
                    first_unbroken.append(bucket_k[pos])
                    progressed = True
            if not progressed:
                break
            pos += 1

    unbroken_items = list(first_unbroken[:cap] if cap is not None else first_unbroken)
    if (cap is None or len(unbroken_items) < cap) and extra_doc_chunks:
        round_idx = 0
        while cap is None or len(unbroken_items) < cap:
            progressed = False
            for chunks in extra_doc_chunks:
                if round_idx < len(chunks):
                    unbroken_items.append(chunks[round_idx])
                    progressed = True
                    if cap is not None and len(unbroken_items) >= cap:
                        break
            if not progressed:
                break
            round_idx += 1

    if no_stitch or (cap is not None and len(unbroken_items) >= cap):
        kept = unbroken_items[:cap] if cap is not None else unbroken_items
        return [r for r, _, _ in kept], [m for _, m, _ in kept], [True] * len(kept), [mt for _, _, mt in kept]

    rows = [r for r, _, _ in unbroken_items]
    masks = [m for _, m, _ in unbroken_items]
    unb_flags = [True] * len(unbroken_items)
    metas = [mt for _, _, mt in unbroken_items]

    if strat_keys is not None:
        sl_stitched: dict[str, list[RowRec]] = {}
        for k in strat_keys:
            st_s, st_m = fb_by_sl[k]
            n_full_sl = len(st_s) // seq_len
            sl_val = k if k else None
            sl_stitched[k] = [
                (st_s[j * seq_len : (j + 1) * seq_len], st_m[j * seq_len : (j + 1) * seq_len], (bucket_sd, sl_val))
                for j in range(n_full_sl)
            ]
            rem_off = n_full_sl * seq_len
            if rem_off < len(st_s):
                fallback_stream.extend(st_s[rem_off:])
                fallback_mask.extend(st_m[rem_off:])
        pos = 0
        while cap is None or len(rows) < cap:
            progressed = False
            for k in strat_keys:
                bk = sl_stitched[k]
                if pos < len(bk):
                    r_i, m_i, mt_i = bk[pos]
                    rows.append(r_i)
                    masks.append(m_i)
                    unb_flags.append(False)
                    metas.append(mt_i)
                    progressed = True
                    if cap is not None and len(rows) >= cap:
                        break
            if not progressed:
                break
            pos += 1

    if cap is None or len(rows) < cap:
        limit = len(fallback_stream) - seq_len + 1
        for off in range(0, limit, seq_len):
            rows.append(fallback_stream[off : off + seq_len])
            masks.append(fallback_mask[off : off + seq_len])
            unb_flags.append(False)
            metas.append((bucket_sd, None))
            if cap is not None and len(rows) >= cap:
                break
    return rows, masks, unb_flags, metas


def _pack_category_rows_with_masks(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
    chat_docs: list[StructuredDoc | None] | None = None,
) -> tuple[list[list[int]], list[list[bool]], list[bool], list[tuple[str | None, str | None]]]:
    """Pack documents of one category stratified across sub-domains and sub-langs with aligned ``kl_mask``."""
    n = len(texts)
    has_multi_sd = (
        sub_domains is not None
        and len(sub_domains) == n
        and len({s for s in sub_domains if isinstance(s, str) and s}) >= 2
    )
    if not has_multi_sd:
        single_sd = next((s for s in (sub_domains or ()) if isinstance(s, str) and s), None)
        return _pack_single_bucket(
            texts, tok, seq_len, eos_id, rng, max_rows=max_rows, batch_size=batch_size,
            prefer_unbroken=prefer_unbroken, no_stitch=no_stitch,
            sub_langs=sub_langs, sub_domains=sub_domains, chat_docs=chat_docs, bucket_sd=single_sd,
        )

    assert sub_domains is not None
    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    sd_groups: dict[str, list[int]] = {}
    for idx, sd in enumerate(sub_domains):
        key = sd if (isinstance(sd, str) and sd) else ""
        sd_groups.setdefault(key, []).append(idx)
    sd_keys = sorted(sd_groups.keys())
    init_cap = int(math.ceil(cap / float(len(sd_keys)))) if cap is not None else None
    sd_seeds = {k: rng.randrange(0, 1 << 63) for k in sd_keys}

    def _pack_sd(k: str, sd_cap: int | None):
        idxs = sd_groups[k]
        return _pack_single_bucket(
            [texts[i] for i in idxs],
            tok,
            seq_len,
            eos_id,
            random.Random(sd_seeds[k]),
            max_rows=sd_cap,
            batch_size=batch_size,
            prefer_unbroken=prefer_unbroken,
            no_stitch=no_stitch,
            sub_langs=([sub_langs[i] for i in idxs] if sub_langs is not None else None),
            sub_domains=[sub_domains[i] for i in idxs],
            chat_docs=([chat_docs[i] for i in idxs] if chat_docs is not None else None),
            bucket_sd=(k if k else None),
        )

    packed_sd = {k: _pack_sd(k, init_cap) for k in sd_keys}
    if cap is not None and init_cap is not None and sum(len(packed_sd[k][0]) for k in sd_keys) < cap:
        for k in sd_keys:
            if len(packed_sd[k][0]) >= init_cap:
                packed_sd[k] = _pack_sd(k, cap)

    avail_sd = {k: len(packed_sd[k][0]) for k in sd_keys if len(packed_sd[k][0]) > 0}
    if not avail_sd:
        return [], [], [], []
    sd_take = (
        _schema_allocate_counts(avail_sd, cap, {k: 1.0 for k in avail_sd}, strict_missing=False)
        if cap is not None
        else avail_sd
    )
    sd_order = [k for k in sd_keys if sd_take.get(k, 0) > 0]
    rng.shuffle(sd_order)

    rows: list[list[int]] = []
    masks: list[list[bool]] = []
    unb_flags: list[bool] = []
    metas: list[tuple[str | None, str | None]] = []
    pos = 0
    while True:
        progressed = False
        for k in sd_order:
            if pos < sd_take[k]:
                r_k, m_k, u_k, mt_k = packed_sd[k]
                rows.append(r_k[pos])
                masks.append(m_k[pos])
                unb_flags.append(u_k[pos])
                metas.append(mt_k[pos])
                progressed = True
        if not progressed:
            break
        pos += 1
    return rows, masks, unb_flags, metas


def _pack_category_rows_with_meta(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
) -> tuple[list[list[int]], int, list[tuple[str | None, str | None]]]:
    """Pack documents of one category into ``seq_len`` token rows, stratified across sub-domains and sub-langs."""
    rows, _masks, unb_flags, metas = _pack_category_rows_with_masks(
        texts, tok, seq_len, eos_id, rng, max_rows=max_rows, batch_size=batch_size,
        prefer_unbroken=prefer_unbroken, no_stitch=no_stitch, sub_langs=sub_langs, sub_domains=sub_domains,
    )
    return rows, sum(1 for u in unb_flags if u), metas


def _pack_category_rows_with_stats(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
) -> tuple[list[list[int]], int]:
    """Deterministically tokenize (in batches) and pack documents of one category into fixed ``seq_len`` token rows.

    Returns ``(rows, n_unbroken)`` where the first ``n_unbroken`` entries are unbroken single-document windows
    (zero cross-document concatenation) and any remaining entries are EOS-separated stitched fallback rows.

    When ``no_stitch=True``, never concatenates unrelated documents across boundaries; only single documents
    with ``len(ids) >= seq_len`` contribute unbroken ``seq_len`` chunks.
    When ``prefer_unbroken=True`` (default, with ``no_stitch=False``), prefers unbroken single-document chunks
    first — taking the first window from each distinct long document before taking additional windows round-robin
    so a single giant document never crowds out smaller documents — and only falls back to EOS-separated stream
    stitching when fewer than ``max_rows`` unbroken rows exist.
    When ``sub_langs`` carries 2+ distinct language tags, interleaves both document order and first-window
    unbroken selection round-robin across ``sub_lang`` groups.
    """
    rows, n_unbroken, _ = _pack_category_rows_with_meta(
        texts,
        tok,
        seq_len,
        eos_id,
        rng,
        max_rows=max_rows,
        batch_size=batch_size,
        prefer_unbroken=prefer_unbroken,
        no_stitch=no_stitch,
        sub_langs=sub_langs,
    )
    return rows, n_unbroken


def _pack_category_rows(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
) -> list[list[int]]:
    rows, _ = _pack_category_rows_with_stats(
        texts,
        tok,
        seq_len,
        eos_id,
        rng,
        max_rows=max_rows,
        batch_size=batch_size,
        prefer_unbroken=prefer_unbroken,
        no_stitch=no_stitch,
        sub_langs=sub_langs,
    )
    return rows


def _allocate_counts(avail: dict[str, int], target: int, weights: dict[str, float] | None) -> dict[str, int]:
    """Allocate ``target`` rows across categories respecting ``weights`` (or natural proportions when None)."""
    return _schema_allocate_counts(avail, target, weights, strict_missing=True, error_cls=IngestError)


def _load_tokenizer(model_dir: Path, *, trust_remote_code: bool = False) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise IngestError(f"transformers is required to tokenize plain calibration text: {e}") from e
    trc = bool(trust_remote_code) or os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
    try:
        return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trc, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trc)


def _norm_dedup_text(text: str) -> str:
    return " ".join(text.lower().split())


def _dedup_shingles(norm_text: str, *, k: int = 100, stride: int = 25) -> set[str]:
    if len(norm_text) < k:
        return set()
    return {norm_text[i : i + k] for i in range(0, len(norm_text) - k + 1, stride)}


def _is_same_local_file(plan_items: list[tuple[str, str, Path | str, bool]], target: Path) -> bool:
    if len(plan_items) != 1 or plan_items[0][0] != "jsonl":
        return False
    try:
        return Path(plan_items[0][2]).resolve() == target.resolve()
    except OSError:
        return False


def ingest_calibration_text(
    specs: str | list[str] | tuple[str, ...],
    model_dir: Path | str,
    out_dir: Path | str,
    *,
    rows: int = 128,
    extra_coverage_rows: int = 0,
    seq_len: int = 2048,
    domain_weights: str | dict[str, float] | None = None,
    seed: int = 0,
    tokenizer: Any = None,
    trust_remote_code: bool = False,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    pad_coverage_from_default: bool = True,
    default_coverage_path: Path | str | None = None,
) -> dict:
    """Ingest calibration text into ``out_dir/tokens.pt`` + ``out_dir/manifest.json`` (deterministic & resumable).

    If ``specs`` is already a single pre-built calibration directory (``tokens.pt`` + ``manifest.json``),
    returns its path and manifest directly without re-tokenizing.

    When ``extra_coverage_rows > 0`` (MoE coverage pool) and a custom ``--text`` source produces fewer
    extra coverage rows than requested:
      - All ``base`` rows (for ``H_out``, sensitivity, and dense ``H_in``) remain 100% from ``--text``.
      - When ``pad_coverage_from_default=True`` (default), only the missing extra coverage rows are drawn
        from bundled ``default_calib.jsonl.gz`` (deduplicated against ``--text``) with an explicit log notice
        and ``coverage_padded_rows`` recorded in ``manifest.json``.
      - When ``pad_coverage_from_default=False`` (``--no-coverage-pad``), refuses cleanly with ``IngestError``
        naming the shortfall.
    """
    parsed = parse_text_specs(specs)
    if len(parsed) == 1 and parsed[0][0] is None and is_prebuilt_calib_dir(parsed[0][1]):
        existing = Path(parsed[0][1])
        man = json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
        return {"dir": str(existing), "prebuilt": True, "manifest": man}

    if rows < 1 or seq_len < 16:
        raise IngestError(f"rows ({rows}) must be >= 1 and seq_len ({seq_len}) must be >= 16")

    weights = parse_domain_weights(domain_weights)
    model_path = Path(model_dir)
    out_path = Path(out_dir)
    tok = tokenizer if tokenizer is not None else _load_tokenizer(model_path, trust_remote_code=trust_remote_code)
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        raw_eos = raw_eos[0] if raw_eos else None
    if raw_eos is None:
        raw_eos = getattr(tok, "bos_token_id", None)
        if isinstance(raw_eos, (list, tuple)):
            raw_eos = raw_eos[0] if raw_eos else None
    eos_id = int(raw_eos) if raw_eos is not None else 0

    # B5: Fingerprint input files (streaming 16 MiB SHA-256) and check cache hit BEFORE reading/parsing/tokenizing!
    src_meta, plan_items = _fingerprint_sources(parsed)
    want_extra = max(0, int(extra_coverage_rows))
    pad_src = Path(default_coverage_path) if default_coverage_path is not None else DEFAULT_CALIB_PATH
    is_already_default = _is_same_local_file(plan_items, pad_src)
    pad_src_sha: str | None = None
    if want_extra > 0 and pad_coverage_from_default and not is_already_default and pad_src.is_file():
        pad_src_sha = _sha256_file(pad_src)

    # Signature for resumable cache hit (includes tokenizer identity so switching models never reuses wrong tokens)
    tok_identity = _tokenizer_identity(model_path, tok)
    sig_payload = {
        "format": INGEST_FORMAT,
        "packing_v": 5,
        "sources": src_meta,
        "tokenizer": tok_identity,
        "rows": int(rows),
        "extra_coverage_rows": want_extra,
        "seq_len": int(seq_len),
        "domain_weights": weights,
        "seed": int(seed),
        "prefer_unbroken": bool(prefer_unbroken),
        "no_stitch": bool(no_stitch),
        "pad_coverage_from_default": bool(pad_coverage_from_default),
        "pad_source_sha256": pad_src_sha,
    }
    ingest_sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    man_path = out_path / "manifest.json"
    tok_path = out_path / "tokens.pt"
    mask_path = out_path / "kl_mask.pt"
    if man_path.is_file() and tok_path.is_file() and mask_path.is_file():
        try:
            prev = json.loads(man_path.read_text(encoding="utf-8"))
            if prev.get("format") == INGEST_FORMAT and prev.get("ingest_signature") == ingest_sig:
                return {"dir": str(out_path), "prebuilt": False, "resumed": True, "manifest": prev}
        except (OSError, json.JSONDecodeError):
            pass

    want_total = int(rows) + want_extra
    # Bound raw text loaded per source (generous 16 chars/tok + 64 MiB floor) so multi-GB JSONL files never OOM host RAM
    max_chars_src = max(64 << 20, want_total * int(seq_len) * 16)
    sdocs = _load_plan_structured_documents(plan_items, max_chars_per_source=max_chars_src)

    by_cat: dict[str, list[str]] = {}
    by_cat_docs: dict[str, list[StructuredDoc]] = {}
    by_cat_sub_domains: dict[str, list[str | None]] = {}
    by_cat_sub_langs: dict[str, list[str | None]] = {}
    rendered_all: list[str] = []
    for d in sdocs:
        txt = _render_structured_doc(d, tok)
        if not txt.strip():
            continue
        rendered_all.append(txt)
        by_cat.setdefault(d.category, []).append(txt)
        by_cat_docs.setdefault(d.category, []).append(d)
        by_cat_sub_domains.setdefault(d.category, []).append(d.sub_domain)
        by_cat_sub_langs.setdefault(d.category, []).append(d.sub_lang)
    if not by_cat:
        raise IngestError("calibration text sources contained 0 non-empty documents")

    # Auto-apply locked canonical calibration domain weights when --domain-weights is omitted
    # and the input matches the exact v4 7-domain or legacy v3 6-domain schema (prevents
    # passing --text <v4_file> from underweighting sparse-doc domains like long_context).
    if weights is None:
        auto_w = default_calib_domain_weights_for(by_cat, exact=True)
        if auto_w is not None:
            weights = auto_w

    # Cap tokenization per category: exact want_total when single-cat or weighted, or proportional char-budget cap
    # when unweighted multi-cat so huge multi-GB corpora don't tokenize 100% of unused rows.
    cat_chars = {c: sum(len(t) for t in ts) for c, ts in by_cat.items()}
    tot_chars = max(1, sum(cat_chars.values()))
    rng = random.Random(seed)
    PackedRow = tuple[list[int], list[bool], bool, str | None, str | None]
    packed_by_cat: dict[str, list[PackedRow]] = {}
    any_capped_unweighted = False
    for cat in sorted(by_cat):
        if len(by_cat) == 1 or weights is not None:
            cap_c = want_total
        else:
            share = float(cat_chars[cat]) / float(tot_chars)
            cap_c = min(want_total, max(1, int(math.ceil(want_total * share * 1.5)) + 16))
        cat_rows, cat_masks, cat_unb, cat_metas = _pack_category_rows_with_masks(
            by_cat[cat],
            tok,
            seq_len,
            eos_id,
            rng,
            max_rows=cap_c,
            prefer_unbroken=prefer_unbroken,
            no_stitch=no_stitch,
            sub_langs=by_cat_sub_langs[cat],
            sub_domains=by_cat_sub_domains[cat],
            chat_docs=by_cat_docs[cat],
        )
        if weights is None and len(by_cat) > 1 and len(cat_rows) >= cap_c:
            any_capped_unweighted = True
        if cat_rows:
            packed_by_cat[cat] = [
                (r, cat_masks[idx], bool(cat_unb[idx]), cat_metas[idx][0], cat_metas[idx][1])
                for idx, r in enumerate(cat_rows)
            ]

    avail = {c: len(rs) for c, rs in packed_by_cat.items()}
    total_avail = sum(avail.values())
    if total_avail == 0:
        if no_stitch:
            raise IngestError(
                f"no_stitch=True produced 0 single-document rows of length >= {seq_len} tokens; "
                "provide longer single documents, lower seq_len, or disable no_stitch"
            )
        raise IngestError(
            f"tokenized text produced 0 full rows of length {seq_len} tokens; provide more calibration text or lower seq_len"
        )

    eff_alloc_weights = weights
    if eff_alloc_weights is None and any_capped_unweighted:
        c_sum = float(sum(cat_chars[c] for c in avail))
        eff_alloc_weights = {c: float(cat_chars[c]) / max(1.0, c_sum) for c in avail}
    take = _allocate_counts(avail, want_total, eff_alloc_weights)

    TaggedRow = tuple[str, list[int], list[bool], bool, str | None, str | None]
    selected_base: list[TaggedRow] = []
    selected_extra_user: list[TaggedRow] = []
    cat_counts: dict[str, int] = {}

    # Interleave categories deterministically; split base rows vs extra coverage rows cleanly.
    base_quota = _allocate_counts(take, min(int(rows), sum(take.values())), weights)
    for cat in sorted(take):
        n_tot = take[cat]
        n_base = base_quota.get(cat, 0)
        cat_counts[cat] = n_tot
        selected_base.extend((cat, r, m, is_unb, sd, sl) for r, m, is_unb, sd, sl in packed_by_cat[cat][:n_base])
        selected_extra_user.extend((cat, r, m, is_unb, sd, sl) for r, m, is_unb, sd, sl in packed_by_cat[cat][n_base:n_tot])

    selected_extra_padded: list[TaggedRow] = []
    coverage_padded_rows = 0
    coverage_pad_source: str | None = None
    extra_shortfall = want_extra - len(selected_extra_user)
    base_shortfall = int(rows) - len(selected_base)

    if want_extra > 0 and extra_shortfall > 0:
        if not pad_coverage_from_default:
            total_got = len(selected_base) + len(selected_extra_user)
            detail = (
                f"base={len(selected_base)}/{int(rows)}, extra_coverage={len(selected_extra_user)}/{want_extra}, "
                f"shortfall={extra_shortfall} extra coverage row(s)"
            )
            if base_shortfall > 0:
                detail += f" and {base_shortfall} base row(s)"
            raise IngestError(
                f"calibration text supplied {total_got}/{want_total} rows ({detail}), and --no-coverage-pad was set; "
                f"provide more calibration text (e.g. fitq self-calib --preset moe), lower --coverage-rows, "
                f"or omit --no-coverage-pad to pad extra MoE coverage rows from bundled default_calib"
            )
        if not is_already_default:
            if not pad_src.is_file():
                raise IngestError(
                    f"calibration text ran short by {extra_shortfall}/{want_extra} extra MoE coverage row(s), "
                    f"and bundled default_calib was not found at {pad_src}"
                )
            # Deduplicate bundled default_calib against user's --text (exact + 100-char shingles + token rows)
            user_norms: set[str] = set()
            user_shingles: set[str] = set()
            for txt in rendered_all:
                nt = _norm_dedup_text(txt)
                if nt:
                    user_norms.add(nt)
                    user_shingles.update(_dedup_shingles(nt, k=100, stride=25))
            existing_row_keys = {tuple(r) for _, r, _, _, _, _ in selected_base}
            existing_row_keys.update(tuple(r) for _, r, _, _, _, _ in selected_extra_user)

            pad_max_chars = max(64 << 20, extra_shortfall * int(seq_len) * 20)
            raw_pad_docs = _read_jsonl_structured(pad_src, "general", max_chars=pad_max_chars)
            pad_by_cat: dict[str, list[str]] = {}
            pad_by_cat_docs: dict[str, list[StructuredDoc]] = {}
            pad_by_cat_sd: dict[str, list[str | None]] = {}
            pad_by_cat_sl: dict[str, list[str | None]] = {}
            for pd in raw_pad_docs:
                p_txt = _render_structured_doc(pd, tok)
                nt = _norm_dedup_text(p_txt)
                if not nt or nt in user_norms:
                    continue
                if user_shingles and (_dedup_shingles(nt, k=100, stride=10) & user_shingles):
                    continue
                pad_by_cat.setdefault(pd.category, []).append(p_txt)
                pad_by_cat_docs.setdefault(pd.category, []).append(pd)
                pad_by_cat_sd.setdefault(pd.category, []).append(pd.sub_domain)
                pad_by_cat_sl.setdefault(pd.category, []).append(pd.sub_lang)

            pad_rng = random.Random(seed + 1337)
            pad_packed_by_cat: dict[str, list[PackedRow]] = {}
            for p_cat in sorted(pad_by_cat):
                p_rows, p_masks, p_unb, p_metas = _pack_category_rows_with_masks(
                    pad_by_cat[p_cat],
                    tok,
                    seq_len,
                    eos_id,
                    pad_rng,
                    max_rows=extra_shortfall,
                    prefer_unbroken=prefer_unbroken,
                    no_stitch=no_stitch,
                    sub_langs=pad_by_cat_sl[p_cat],
                    sub_domains=pad_by_cat_sd[p_cat],
                    chat_docs=pad_by_cat_docs[p_cat],
                )
                deduped_rows: list[PackedRow] = []
                for idx_r, r in enumerate(p_rows):
                    rk = tuple(r)
                    if rk not in existing_row_keys:
                        existing_row_keys.add(rk)
                        deduped_rows.append((r, p_masks[idx_r], bool(p_unb[idx_r]), p_metas[idx_r][0], p_metas[idx_r][1]))
                if deduped_rows:
                    pad_packed_by_cat[p_cat] = deduped_rows

            pad_avail = {c: len(rs) for c, rs in pad_packed_by_cat.items()}
            if sum(pad_avail.values()) > 0:
                pad_weights = default_calib_domain_weights_for(pad_avail)
                pad_take = _allocate_counts(pad_avail, extra_shortfall, pad_weights)
                for p_cat in sorted(pad_take):
                    n_p = pad_take[p_cat]
                    if n_p > 0:
                        cat_counts[p_cat] = cat_counts.get(p_cat, 0) + n_p
                        selected_extra_padded.extend(
                            (p_cat, r, m, is_unb, sd, sl) for r, m, is_unb, sd, sl in pad_packed_by_cat[p_cat][:n_p]
                        )
                coverage_padded_rows = len(selected_extra_padded)
                if coverage_padded_rows > 0:
                    coverage_pad_source = str(pad_src)
                    src_label = ", ".join(s for _, s in parsed)
                    print(
                        f"[fitq] MoE coverage pool: padded {coverage_padded_rows}/{want_extra} extra coverage rows "
                        f"from bundled default_calib (base rows 100% from {src_label}; "
                        f"pass --no-coverage-pad to require all rows from --text)",
                        file=sys.stderr,
                        flush=True,
                    )

    rng.shuffle(selected_base)
    rng.shuffle(selected_extra_user)
    rng.shuffle(selected_extra_padded)
    # Keep user --text extra coverage rows ahead of padded rows so MoE early-stop consumes on-policy rows first!
    selected_extra = selected_extra_user + selected_extra_padded
    all_tagged = selected_base + selected_extra
    all_rows = [r for _, r, _, _, _, _ in all_tagged]
    all_masks = [m for _, _, m, _, _, _ in all_tagged]
    row_categories = [c for c, _, _, _, _, _ in all_tagged]
    row_is_unbroken = [bool(u) for _, _, _, u, _, _ in all_tagged]
    row_sub_domains = [sd for _, _, _, _, sd, _ in all_tagged]
    row_sub_langs = [sl for _, _, _, _, _, sl in all_tagged]
    base_unbroken_rows = sum(1 for _, _, _, u, _, _ in selected_base if u)
    base_stitched_rows = len(selected_base) - base_unbroken_rows
    total_unbroken_rows = sum(1 for u in row_is_unbroken if u)
    total_stitched_rows = len(row_is_unbroken) - total_unbroken_rows
    import torch
    tensor = torch.tensor(all_rows, dtype=torch.int64).contiguous()
    mask_tensor = torch.tensor(all_masks, dtype=torch.bool).contiguous()
    ids_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    mask_sha = hashlib.sha256(mask_tensor.numpy().tobytes()).hexdigest()
    kl_scored_tok = int(mask_tensor.sum().item())
    kl_total_tok = int(mask_tensor.numel())

    out_path.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(tensor, tok_path)
    atomic_torch_save(mask_tensor, mask_path)
    manifest: dict[str, Any] = {
        "format": INGEST_FORMAT,
        "text_id": f"ingest_{ids_sha[:16]}",
        "ingest_signature": ingest_sig,
        "tokenizer": tok_identity,
        "rows": int(tensor.shape[0]),
        "base_rows": len(selected_base),
        "extra_coverage_rows": len(selected_extra),
        "coverage_padded_rows": int(coverage_padded_rows),
        "coverage_pad_source": coverage_pad_source,
        "pad_coverage_from_default": bool(pad_coverage_from_default),
        "unbroken_rows": int(total_unbroken_rows),
        "stitched_rows": int(total_stitched_rows),
        "base_unbroken_rows": int(base_unbroken_rows),
        "base_stitched_rows": int(base_stitched_rows),
        "row_is_unbroken": row_is_unbroken,
        "seq_len": int(seq_len),
        "seed": int(seed),
        "prefer_unbroken": bool(prefer_unbroken),
        "no_stitch": bool(no_stitch),
        "categories": cat_counts,
        "row_categories": row_categories,
        "domain_weights": weights,
        "sources": src_meta,
        "kl_scored_tokens": kl_scored_tok,
        "kl_total_tokens": kl_total_tok,
        "kl_scored_fraction": round(float(kl_scored_tok) / float(max(1, kl_total_tok)), 6),
        "files": {
            "tokens.pt": {
                "rows": int(tensor.shape[0]),
                "seq_len": int(seq_len),
                "ids_sha256": ids_sha,
            },
            "kl_mask.pt": {
                "rows": int(mask_tensor.shape[0]),
                "seq_len": int(seq_len),
                "mask_sha256": mask_sha,
            },
        },
    }
    if any(sd is not None for sd in row_sub_domains):
        sd_counts: dict[str, int] = {}
        for sd in row_sub_domains:
            if sd is not None:
                sd_counts[sd] = sd_counts.get(sd, 0) + 1
        manifest["sub_domains"] = dict(sorted(sd_counts.items()))
        manifest["row_sub_domains"] = row_sub_domains
    if any(sl is not None for sl in row_sub_langs):
        manifest["row_sub_langs"] = row_sub_langs
    atomic_write_json(man_path, manifest, indent=2, sort_keys=True, trailing_newline=True)
    return {"dir": str(out_path), "prebuilt": False, "resumed": False, "manifest": manifest}


def _common_prefix_len(a: Any, b: Any) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _tool_call_anchor(msg: dict[str, Any]) -> str:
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


def find_assistant_token_spans(
    msgs: list[dict[str, Any]],
    tok: Any,
    full_str: str,
    full_ids: list[int],
    *,
    enable_thinking: bool | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> list[tuple[int, int]]:
    """Locate ``[tok_start, tok_end)`` token spans of assistant turns inside ``full_ids``."""
    norm_msgs = _merge_leading_system_messages(msgs)
    want_thinking = _has_reasoning_trace(norm_msgs) if enable_thinking is None else bool(enable_thinking)
    char_spans: list[tuple[int, int]] = []
    n_full = len(full_str)
    cursor = 0

    for i, msg in enumerate(norm_msgs):
        role = str(msg.get("role", "")).strip().lower()
        if role != "assistant":
            non_asst = str(msg.get("content", "")).strip()
            if non_asst:
                pos_na = full_str.find(non_asst, cursor)
                if pos_na >= 0:
                    cursor = pos_na + len(non_asst)
            continue
        content = str(msg.get("content", ""))
        content_s = content.strip()
        rc = str(msg.get("reasoning_content", ""))
        rc_s = rc.strip()
        tc_anchor = _tool_call_anchor(msg)
        has_tc = bool(msg.get("tool_calls") or msg.get("function_call"))
        if not content_s and not rc_s and not has_tc:
            continue

        anchor = rc if rc_s else (content if content_s else tc_anchor)
        anchor_s = rc_s if rc_s else (content_s if content_s else tc_anchor)
        before_str = _render_chat_messages(norm_msgs[:i], tok, enable_thinking=want_thinking, tools=tools) if i > 0 else ""
        after_str = _render_chat_messages(norm_msgs[: i + 1], tok, enable_thinking=want_thinking, tools=tools)

        c_start: int | None = None
        c_end: int | None = None
        if after_str and full_str.startswith(after_str) and after_str.startswith(before_str):
            c_end = len(after_str)
            gen_str = (
                _apply_chat_template_safe(
                    tok, norm_msgs[:i], add_generation_prompt=True, enable_thinking=want_thinking, tools=tools
                )
                if i > 0
                else None
            )
            if gen_str is not None and after_str.startswith(gen_str) and len(gen_str) < c_end:
                c_start = len(gen_str)
            else:
                if has_tc and not content_s and not rc_s:
                    tc_open = after_str.find("<tool_call>", len(before_str))
                    if tc_open >= len(before_str):
                        c_start = tc_open
                    elif gen_str is not None:
                        lcp = _common_prefix_len(gen_str, after_str)
                        if len(before_str) < lcp < c_end:
                            c_start = lcp
                if c_start is None:
                    idx = after_str.find(anchor, len(before_str)) if anchor else -1
                    if idx < 0 and anchor_s and anchor_s != anchor:
                        idx = after_str.find(anchor_s, len(before_str))
                    if idx < 0 and content_s and content_s != anchor_s:
                        idx = after_str.find(content_s, len(before_str))
                    if idx >= len(before_str):
                        c_start = idx
                    elif gen_str is not None:
                        lcp = _common_prefix_len(gen_str, after_str)
                        if len(before_str) < lcp < c_end:
                            c_start = lcp
                if c_start is None:
                    c_start = len(before_str)
        else:
            next_bound = n_full
            for j in range(i + 1, len(norm_msgs)):
                nxt_txt = str(norm_msgs[j].get("content", "")).strip()
                if nxt_txt:
                    nb = full_str.find(nxt_txt, cursor)
                    if nb >= 0:
                        next_bound = nb
                        break

            def _find_in_window(needle: str, start_at: int) -> int:
                return full_str.find(needle, start_at, next_bound) if needle else -1

            rc_idx = _find_in_window(rc, cursor) if rc_s else -1
            if rc_idx < 0 and rc_s and rc_s != rc:
                rc_idx = _find_in_window(rc_s, cursor)
            c_idx, c_len = -1, 0
            if content_s:
                search_from = (rc_idx + len(rc_s)) if rc_idx >= 0 else cursor
                c_idx, c_len = _find_in_window(content, search_from), len(content)
                if c_idx < 0 and content_s != content:
                    c_idx, c_len = _find_in_window(content_s, search_from), len(content_s)
            tc_idx, tc_end = -1, -1
            if has_tc:
                search_from = max(cursor, (c_idx + c_len) if c_idx >= 0 else (rc_idx + len(rc_s) if rc_idx >= 0 else cursor))
                tc_open = _find_in_window("<tool_call>", search_from)
                tc_anchor_idx = _find_in_window(tc_anchor, search_from) if tc_anchor else -1
                tc_idx = tc_open if (tc_open >= 0 and (tc_anchor_idx < 0 or tc_open <= tc_anchor_idx)) else tc_anchor_idx
                if tc_idx >= 0:
                    tc_close = full_str.rfind("</tool_call>", tc_idx, next_bound)
                    if tc_close >= tc_idx:
                        tc_end = min(next_bound, tc_close + len("</tool_call>"))
                    elif tc_anchor_idx >= 0:
                        tc_end = min(next_bound, tc_anchor_idx + len(tc_anchor))
                    else:
                        tc_end = next_bound
            starts = [p for p in (rc_idx, c_idx, tc_idx) if p >= 0]
            if starts:
                c_start = min(starts)
                end_candidates = []
                if rc_idx >= 0:
                    end_candidates.append(rc_idx + len(rc_s))
                if c_idx >= 0:
                    end_candidates.append(c_idx + c_len)
                if tc_end >= 0:
                    end_candidates.append(tc_end)
                c_end = min(n_full, max(end_candidates))

        if c_start is not None and c_end is not None and c_end > c_start:
            char_spans.append((c_start, c_end))
            cursor = max(cursor, c_end)

    tok_spans: list[tuple[int, int]] = []
    n_ids = len(full_ids)
    for c_start, c_end in char_spans:
        p_start = _encode_tokens(tok, full_str[:c_start]) if c_start > 0 else []
        t_start = _common_prefix_len(full_ids, p_start)
        if c_end >= n_full:
            t_end = n_ids
        else:
            p_end = _encode_tokens(tok, full_str[:c_end])
            t_end = _common_prefix_len(full_ids, p_end)
            if t_end <= t_start:
                t_end = min(n_ids, len(p_end))
        if t_end > t_start:
            tok_spans.append((t_start, t_end))
    return tok_spans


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
