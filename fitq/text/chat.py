# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stateless chat-record normalization, tool-call parsing, and schema extraction helpers for ``fitq.text.ingest``."""
from __future__ import annotations

import json
from typing import Any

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
