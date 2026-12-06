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

import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json

INGEST_FORMAT = "fitq-calib-ingest/1"
TEXT_EXTS = (".jsonl", ".txt", ".jsonl.gz", ".txt.gz")
DEFAULT_CALIB_PATH = Path(__file__).resolve().parent / "default_calib.jsonl.gz"
DEFAULT_EVAL_PATH = Path(__file__).resolve().parent / "default_eval.jsonl.gz"
FALLBACK_HF_CALIB = "hf:Salesforce/wikitext:wikitext-2-raw-v1"
DEFAULT_CALIB_DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 0.20,
    "tools": 0.20,
    "math": 0.15,
    "multilingual": 0.15,
    "chat": 0.15,
    "structured": 0.15,
}
DEFAULT_EVAL_DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 1.0 / 6.0,
    "tools": 1.0 / 6.0,
    "math": 1.0 / 6.0,
    "multilingual": 1.0 / 6.0,
    "chat": 1.0 / 6.0,
    "structured": 1.0 / 6.0,
}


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


def _has_reasoning_trace(msgs: list[dict[str, Any]]) -> bool:
    """Return True when any assistant turn carries an explicit reasoning trace (``reasoning_content`` or ``<think>``)."""
    for m in msgs:
        if str(m.get("role", "")).strip().lower() != "assistant":
            continue
        for rk in ("reasoning_content", "thinking", "reasoning"):
            rc = m.get(rk)
            if isinstance(rc, str) and rc.strip():
                return True
        content = str(m.get("content", ""))
        if (
            "<think>" in content
            or "</think>" in content
            or "<|begin_of_thought|>" in content
            or "<|end_of_thought|>" in content
        ):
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
) -> str:
    """Format normalized chat messages using the model's chat template when available.

    Disables thinking mode (``enable_thinking=False``) for records without an explicit reasoning trace
    (no ``reasoning_content`` and no ``<think>`` tag in assistant turns) so thinking-capable templates do
    not inject high-effort reasoning system prompts before non-reasoning replies. Passes optional
    ``tools`` definitions natively when supported by the tokenizer's chat template.
    """
    if not msgs:
        return ""
    norm = _merge_leading_system_messages(msgs)
    want_thinking = _has_reasoning_trace(norm) if enable_thinking is None else bool(enable_thinking)
    rendered = _apply_chat_template_safe(
        tok,
        norm,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=want_thinking,
        tools=tools,
    )
    if rendered is not None:
        return rendered
    lines: list[str] = []
    if isinstance(tools, list) and tools:
        lines.append(f"tools: {json.dumps(tools, ensure_ascii=False, sort_keys=True)}")
    for m in norm:
        body = str(m.get("content", ""))
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc.strip():
            body = f"<think>\n{rc.strip()}\n</think>\n{body}" if body.strip() else f"<think>\n{rc.strip()}\n</think>"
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


def _read_jsonl_file(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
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
            txt = _render_record_text(obj, tok)
            if txt.strip():
                docs.append((cat, txt))
                seen_chars += len(txt)
                if max_chars is not None and seen_chars >= max_chars:
                    break
    return docs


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


def _load_hf_dataset(
    spec: str,
    default_cat: str,
    tok: Any,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str]]:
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
    docs: list[tuple[str, str]] = []
    seen_chars = 0
    for idx, row in enumerate(ds):
        if idx >= max_docs:
            break
        if isinstance(row, dict):
            if explicit_cat:
                cat = default_cat
            else:
                cat = str(row.get("category") or row.get("kind") or default_cat).strip() or default_cat
            txt = _render_record_text(row, tok)
            if txt.strip():
                docs.append((cat, txt))
                seen_chars += len(txt)
                if max_chars is not None and seen_chars >= max_chars:
                    break
    if not docs:
        raise IngestError(
            f"HuggingFace dataset {ds_name!r} yielded 0 non-empty text records "
            "(supported columns: text, content, code, messages, conversations, "
            "prompt+completion/response/code, instruction+output, question+answer, problem+solution)"
        )
    return docs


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
) -> list[tuple[str, list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]]:
    """Read a JSONL/JSONL.GZ file into ``[(category, chat_messages_or_None, plain_text, tools_or_None), ...]``."""
    docs: list[tuple[str, list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]] = []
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
            msgs, plain = _extract_record_chat_or_text(obj)
            if msgs is not None:
                tools = _extract_record_tools(obj)
                docs.append((cat, msgs, "", tools))
                seen_chars += sum(_message_char_len(m) for m in msgs)
            elif plain.strip():
                docs.append((cat, None, plain, None))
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
) -> list[tuple[str, list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]]:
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
    docs: list[tuple[str, list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]] = []
    seen_chars = 0
    for idx, row in enumerate(ds):
        if idx >= max_docs:
            break
        if isinstance(row, dict):
            if explicit_cat:
                cat = default_cat
            else:
                cat = str(row.get("category") or row.get("kind") or default_cat).strip() or default_cat
            msgs, plain = _extract_record_chat_or_text(row)
            if msgs is not None:
                tools = _extract_record_tools(row)
                docs.append((cat, msgs, "", tools))
                seen_chars += sum(_message_char_len(m) for m in msgs)
            elif plain.strip():
                docs.append((cat, None, plain, None))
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
) -> list[tuple[str, list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]]:
    """Load all plan items preserving structured chat turns, optional tools, vs. plain text per document."""
    docs: list[tuple[str, list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]] = []
    for kind, cat, target, explicit in plan_items:
        if kind == "jsonl":
            docs.extend(_read_jsonl_structured(Path(target), cat, explicit_cat=explicit, max_chars=max_chars_per_source))
        elif kind == "txt":
            for c, txt in _read_txt_file(Path(target), cat, max_chars=max_chars_per_source):
                docs.append((c, None, txt, None))
        elif kind == "hf_dataset":
            docs.extend(_load_hf_structured(str(target), cat, explicit_cat=explicit, max_chars=max_chars_per_source))
    if not docs:
        raise IngestError("text sources contained 0 non-empty documents")
    return docs


def _load_plan_documents(
    plan_items: list[tuple[str, str, Path | str, bool]],
    tok: Any,
    *,
    max_chars_per_source: int | None = None,
) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for kind, cat, target, explicit in plan_items:
        if kind == "jsonl":
            docs.extend(_read_jsonl_file(Path(target), cat, tok, explicit_cat=explicit, max_chars=max_chars_per_source))
        elif kind == "txt":
            docs.extend(_read_txt_file(Path(target), cat, max_chars=max_chars_per_source))
        elif kind == "hf_dataset":
            docs.extend(_load_hf_dataset(str(target), cat, tok, explicit_cat=explicit, max_chars=max_chars_per_source))
    if not docs:
        raise IngestError("calibration text sources contained 0 non-empty documents")
    return docs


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
    """
    order = list(range(len(texts)))
    rng.shuffle(order)
    step = max(1, int(batch_size))
    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    need_tokens = (cap * int(seq_len)) if cap is not None else None

    if not prefer_unbroken and not no_stitch:
        stream: list[int] = []
        for off in range(0, len(order), step):
            batch_texts = [texts[idx] for idx in order[off : off + step]]
            for ids in _encode_batch(tok, batch_texts):
                if not ids:
                    continue
                stream.extend(ids)
                stream.append(eos_id)
                if need_tokens is not None and len(stream) >= need_tokens:
                    break
            if need_tokens is not None and len(stream) >= need_tokens:
                break
        rows: list[list[int]] = []
        limit = len(stream) - seq_len + 1
        for off in range(0, limit, seq_len):
            rows.append(stream[off: off + seq_len])
            if cap is not None and len(rows) >= cap:
                break
        return rows, 0

    first_unbroken: list[list[int]] = []
    extra_doc_chunks: list[list[list[int]]] = []
    fallback_stream: list[int] = []
    for off in range(0, len(order), step):
        batch_texts = [texts[idx] for idx in order[off : off + step]]
        for ids in _encode_batch(tok, batch_texts):
            if not ids:
                continue
            n_tok = len(ids)
            if n_tok >= seq_len:
                first_unbroken.append(ids[:seq_len])
                n_full = n_tok // seq_len
                if n_full > 1:
                    extra_doc_chunks.append([ids[k * seq_len : (k + 1) * seq_len] for k in range(1, n_full)])
                if cap is not None and len(first_unbroken) >= cap:
                    break
                if not no_stitch:
                    rem_tok = ids[n_full * seq_len :]
                    if rem_tok and (need_tokens is None or len(fallback_stream) < need_tokens):
                        fallback_stream.extend(rem_tok)
                        fallback_stream.append(eos_id)
            elif not no_stitch:
                if need_tokens is None or len(fallback_stream) < need_tokens:
                    fallback_stream.extend(ids)
                    fallback_stream.append(eos_id)
        if cap is not None and len(first_unbroken) >= cap:
            break

    unbroken = list(first_unbroken[:cap] if cap is not None else first_unbroken)
    if (cap is None or len(unbroken) < cap) and extra_doc_chunks:
        # Take additional non-overlapping contiguous windows round-robin across long documents.
        # For a single long .txt file (len(extra_doc_chunks) == 1), this preserves exact sequential order!
        round_idx = 0
        while cap is None or len(unbroken) < cap:
            progressed = False
            for chunks in extra_doc_chunks:
                if round_idx < len(chunks):
                    unbroken.append(chunks[round_idx])
                    progressed = True
                    if cap is not None and len(unbroken) >= cap:
                        break
            if not progressed:
                break
            round_idx += 1

    n_unbroken = len(unbroken)
    if no_stitch or (cap is not None and n_unbroken >= cap):
        return (unbroken[:cap] if cap is not None else unbroken), min(n_unbroken, cap) if cap is not None else n_unbroken

    rows = list(unbroken)
    limit = len(fallback_stream) - seq_len + 1
    for off in range(0, limit, seq_len):
        rows.append(fallback_stream[off: off + seq_len])
        if cap is not None and len(rows) >= cap:
            break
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
    )
    return rows


def _allocate_counts(avail: dict[str, int], target: int, weights: dict[str, float] | None) -> dict[str, int]:
    """Allocate ``target`` rows across categories respecting ``weights`` (or natural proportions when None)."""
    cats = sorted(k for k, v in avail.items() if v > 0)
    if not cats:
        return {}
    total_avail = sum(avail[c] for c in cats)
    target = min(target, total_avail)
    if weights is None:
        w = {c: float(avail[c]) / float(total_avail) for c in cats}
    else:
        missing = [c for c in weights if c not in avail]
        if missing:
            raise IngestError(f"--domain-weights references categories not found in text input: {missing} (have {cats})")
        w_sum = sum(weights.get(c, 0.0) for c in cats)
        if w_sum <= 0:
            raise IngestError("--domain-weights leaves 0 weight on available categories")
        w = {c: weights.get(c, 0.0) / w_sum for c in cats}

    # Iterative water-filling so categories capped by availability redistribute remaining quota cleanly
    take = {c: 0 for c in cats}
    rem = target
    active = [c for c in cats if w[c] > 0]
    while rem > 0 and active:
        w_tot = sum(w[c] for c in active)
        progressed = False
        exact = {c: rem * (w[c] / w_tot) for c in active}
        for c in active:
            add = min(avail[c] - take[c], int(math.floor(exact[c])))
            if add > 0:
                take[c] += add
                rem -= add
                progressed = True
        if rem <= 0:
            break
        # Distribute fractional remainders deterministically
        frac_order = sorted(
            [c for c in active if take[c] < avail[c]],
            key=lambda c: (-(exact[c] - math.floor(exact[c])), c),
        )
        if not frac_order:
            break
        for c in frac_order:
            if rem <= 0:
                break
            take[c] += 1
            rem -= 1
            progressed = True
        active = [c for c in active if take[c] < avail[c]]
        if not progressed:
            break
    return take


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
) -> dict:
    """Ingest calibration text into ``out_dir/tokens.pt`` + ``out_dir/manifest.json`` (deterministic & resumable).

    If ``specs`` is already a single pre-built calibration directory (``tokens.pt`` + ``manifest.json``),
    returns its path and manifest directly without re-tokenizing.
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

    # Signature for resumable cache hit (includes tokenizer identity so switching models never reuses wrong tokens)
    tok_identity = _tokenizer_identity(model_path, tok)
    sig_payload = {
        "format": INGEST_FORMAT,
        "packing_v": 2,
        "sources": src_meta,
        "tokenizer": tok_identity,
        "rows": int(rows),
        "extra_coverage_rows": int(extra_coverage_rows),
        "seq_len": int(seq_len),
        "domain_weights": weights,
        "seed": int(seed),
        "prefer_unbroken": bool(prefer_unbroken),
        "no_stitch": bool(no_stitch),
    }
    ingest_sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    man_path = out_path / "manifest.json"
    tok_path = out_path / "tokens.pt"
    if man_path.is_file() and tok_path.is_file():
        try:
            prev = json.loads(man_path.read_text(encoding="utf-8"))
            if prev.get("format") == INGEST_FORMAT and prev.get("ingest_signature") == ingest_sig:
                return {"dir": str(out_path), "prebuilt": False, "resumed": True, "manifest": prev}
        except (OSError, json.JSONDecodeError):
            pass

    want_total = int(rows) + max(0, int(extra_coverage_rows))
    # Bound raw text loaded per source (generous 16 chars/tok + 64 MiB floor) so multi-GB JSONL files never OOM host RAM
    max_chars_src = max(64 << 20, want_total * int(seq_len) * 16)
    docs = _load_plan_documents(plan_items, tok, max_chars_per_source=max_chars_src)

    by_cat: dict[str, list[str]] = {}
    for cat, txt in docs:
        by_cat.setdefault(cat, []).append(txt)

    # Cap tokenization per category: exact want_total when single-cat or weighted, or proportional char-budget cap
    # when unweighted multi-cat so huge multi-GB corpora don't tokenize 100% of unused rows.
    cat_chars = {c: sum(len(t) for t in ts) for c, ts in by_cat.items()}
    tot_chars = max(1, sum(cat_chars.values()))
    rng = random.Random(seed)
    packed_by_cat: dict[str, list[tuple[list[int], bool]]] = {}
    any_capped_unweighted = False
    for cat in sorted(by_cat):
        if len(by_cat) == 1 or weights is not None:
            cap_c = want_total
        else:
            share = float(cat_chars[cat]) / float(tot_chars)
            cap_c = min(want_total, max(1, int(math.ceil(want_total * share * 1.5)) + 16))
        cat_rows, n_unb_c = _pack_category_rows_with_stats(
            by_cat[cat],
            tok,
            seq_len,
            eos_id,
            rng,
            max_rows=cap_c,
            prefer_unbroken=prefer_unbroken,
            no_stitch=no_stitch,
        )
        if weights is None and len(by_cat) > 1 and len(cat_rows) >= cap_c:
            any_capped_unweighted = True
        if cat_rows:
            packed_by_cat[cat] = [(r, idx < n_unb_c) for idx, r in enumerate(cat_rows)]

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

    selected_base: list[tuple[str, list[int], bool]] = []
    selected_extra: list[tuple[str, list[int], bool]] = []
    cat_counts: dict[str, int] = {}

    # Interleave categories deterministically; split base rows vs extra coverage rows cleanly.
    # Because packed_by_cat places unbroken single-doc rows first, base_rows (used for hout + sensitivity)
    # always receive unbroken rows first before any stitched fallback rows.
    base_quota = _allocate_counts(take, min(int(rows), sum(take.values())), weights)
    for cat in sorted(take):
        n_tot = take[cat]
        n_base = base_quota.get(cat, 0)
        cat_counts[cat] = n_tot
        selected_base.extend((cat, r, is_unb) for r, is_unb in packed_by_cat[cat][:n_base])
        selected_extra.extend((cat, r, is_unb) for r, is_unb in packed_by_cat[cat][n_base:n_tot])

    rng.shuffle(selected_base)
    rng.shuffle(selected_extra)
    all_tagged = selected_base + selected_extra
    all_rows = [r for _, r, _ in all_tagged]
    row_categories = [c for c, _, _ in all_tagged]
    row_is_unbroken = [bool(u) for _, _, u in all_tagged]
    base_unbroken_rows = sum(1 for _, _, u in selected_base if u)
    base_stitched_rows = len(selected_base) - base_unbroken_rows
    total_unbroken_rows = sum(1 for u in row_is_unbroken if u)
    total_stitched_rows = len(row_is_unbroken) - total_unbroken_rows
    import torch
    tensor = torch.tensor(all_rows, dtype=torch.int64).contiguous()
    ids_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()

    out_path.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(tensor, tok_path)
    manifest = {
        "format": INGEST_FORMAT,
        "text_id": f"ingest_{ids_sha[:16]}",
        "ingest_signature": ingest_sig,
        "tokenizer": tok_identity,
        "rows": int(tensor.shape[0]),
        "base_rows": len(selected_base),
        "extra_coverage_rows": len(selected_extra),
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
        "files": {
            "tokens.pt": {
                "rows": int(tensor.shape[0]),
                "seq_len": int(seq_len),
                "ids_sha256": ids_sha,
            }
        },
    }
    atomic_write_json(man_path, manifest, indent=2, sort_keys=True, trailing_newline=True)
    return {"dir": str(out_path), "prebuilt": False, "resumed": False, "manifest": manifest}
