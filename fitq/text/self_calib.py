# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""On-policy self-calibration text generator (``fitq self-calib``).

Generates model-matched calibration corpora against any OpenAI-compatible
``/v1/chat/completions`` server, enforcing quality and diversity gates:

  - Balanced 6-domain prompt mix (20% code, 20% tools, 15% math,
    15% multilingual, 15% chat, 15% structured) from bundled leak-disjoint
    prompt seeds or a custom JSONL/JSONL.GZ prompt file.
  - Native OpenAI ``tools`` schema forwarding and full preservation of
    ``reasoning_content``, ``tool_calls``, ``tools``, ``category``,
    ``sub_lang``, ``thinking_mode``, and ``finish_reason``.
  - Configurable reasoning-effort / thinking-mode mix (``50,20,10,20`` or
    ``on:50,off:50``) with ``--no-thinking-toggle`` for single-mode models.
  - Automatic rejection of truncated replies (``finish_reason == "length"``),
    empty final answers, and runaway repetition loops (16-word / 64-char
    trailing n-gram checks), with a 95% natural-EOS quality gate.
  - Per-domain non-``<think>`` target-content share reporting (warning if
    ``code``, ``tools``, ``multilingual``, or ``structured`` drops below 40%).
  - Optional external-anchor blending (default 20% diverse non-thinking
    documents from the bundled default calibration corpus) to prevent
    external-text drift.
  - Durable fsync checkpointing and idempotent ``--resume`` by prompt ID.

Output ``.jsonl.gz`` plugs directly into ``fitq quantize --text <out>``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from fitq.convert.runtime.atomic import atomic_write_json
from fitq.text.ingest import (
    DEFAULT_CALIB_DOMAIN_WEIGHTS,
    DEFAULT_CALIB_PATH,
    _extract_message_content,
    _extract_reasoning_text,
    _extract_record_tools,
    _has_reasoning_trace,
    _open_text_auto,
)

DEFAULT_SEEDS_PATH = Path(__file__).resolve().parent / "self_calib_seeds.jsonl.gz"
DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_CALIB_DOMAIN_WEIGHTS)
PRESET_COUNTS: dict[str, int] = {
    "standard": 300,
    "max": 600,
    "moe": 1200,
}
DEFAULT_PRESET = "max"
DEFAULT_COUNT = PRESET_COUNTS[DEFAULT_PRESET]
DEFAULT_CONCURRENCY = 8
DEFAULT_MAX_TOKENS = 16384
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_THINKING_MIX = "50,20,10,20"
DEFAULT_EXTERNAL_ANCHOR = 0.20

NATURAL_EOS_FLOOR = 0.95
NON_THINK_FLOOR_RATIO = 0.40
NON_THINK_FLOOR_DOMAINS = ("code", "tools", "multilingual", "structured")

NATURAL_EOS_REASONS = frozenset({"stop", "tool_calls", "function_call", "end_turn", "eos"})
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})

_THINK_BLOCK_RE = re.compile(
    r"(?:<think>.*?</think>|<\|begin_of_thought\|>.*?<\|end_of_thought\|>)",
    re.DOTALL,
)
_UNCLOSED_THINK_RE = re.compile(
    r"(?:<think>|<\|begin_of_thought\|>).*$",
    re.DOTALL,
)

_MODE_ALIASES = {
    "max": "max",
    "high": "max",
    "xhigh": "max",
    "med": "med",
    "medium": "med",
    "mid": "med",
    "low": "low",
    "off": "off",
    "none": "off",
    "disabled": "off",
    "on": "on",
    "enabled": "on",
}
_REASONING_EFFORT_MAP = {
    "max": "high",
    "med": "medium",
    "low": "low",
}
_CANONICAL_MODE_ORDER = ("max", "med", "low", "on", "off")


class SelfCalibError(ValueError):
    """Hard refusal error for invalid configuration, inputs, or quality gates."""


def resolve_prompt_count(
    *,
    preset: str | None = None,
    count: int | None = None,
) -> tuple[int, str | None]:
    """Resolve ``(--preset, --count)`` into ``(prompt_count, resolved_preset_or_None)``.

    Refuses combining both ``--preset`` and ``--count`` explicitly. When neither is supplied,
    defaults to ``--preset max`` (600 prompts, matching ``fitq quantize`` default ``--quality max``).
    """
    if preset is not None and count is not None:
        raise SelfCalibError(
            f"cannot combine --preset {preset!r} and --count {count}; "
            "pass either --preset standard|max|moe or an explicit --count N"
        )
    if count is not None:
        if int(count) < 1:
            raise SelfCalibError(f"--count must be >= 1, got {count}")
        return int(count), None
    eff_preset = DEFAULT_PRESET if preset is None else str(preset).strip().lower()
    if eff_preset not in PRESET_COUNTS:
        valid = ", ".join(PRESET_COUNTS)
        raise SelfCalibError(f"unknown --preset {preset!r} (expected one of: {valid})")
    return PRESET_COUNTS[eff_preset], eff_preset


def _normalize_completions_url(base_url: str) -> str:
    raw = str(base_url).strip().rstrip("/")
    if not raw:
        raise SelfCalibError("--base-url must not be empty")
    if not (raw.startswith("http://") or raw.startswith("https://")):
        raise SelfCalibError(f"--base-url must start with http:// or https://, got {base_url!r}")
    if raw.endswith("/chat/completions"):
        return raw
    return f"{raw}/chat/completions"


def parse_thinking_mix(raw: str) -> dict[str, float]:
    """Parse ``--thinking-mix`` into normalized positive mode weights.

    Accepts either:
      - Positional 4-tuple ``max,med,low,off`` (e.g. ``50,20,10,20``)
      - Named pairs ``mode:weight,...`` or ``mode=weight,...`` (e.g. ``on:50,off:50``)
    """
    s = str(raw).strip()
    if not s:
        raise SelfCalibError("--thinking-mix must not be empty")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise SelfCalibError("--thinking-mix must contain at least one entry")

    weights: dict[str, float] = {}
    is_named = any((":" in p or "=" in p) for p in parts)
    if not is_named:
        if len(parts) != 4:
            raise SelfCalibError(
                f"positional --thinking-mix expects 4 values (max,med,low,off), got {len(parts)}: {raw!r}"
            )
        pos_names = ("max", "med", "low", "off")
        for name, token in zip(pos_names, parts):
            try:
                val = float(token)
            except ValueError:
                raise SelfCalibError(f"invalid numeric weight in --thinking-mix: {token!r}") from None
            if not math.isfinite(val) or val < 0.0:
                raise SelfCalibError(f"--thinking-mix weight for {name!r} must be finite and >= 0, got {val}")
            if val > 0.0:
                weights[name] = weights.get(name, 0.0) + val
    else:
        for p in parts:
            if ":" in p:
                k, v = p.split(":", 1)
            elif "=" in p:
                k, v = p.split("=", 1)
            else:
                raise SelfCalibError(f"mixed positional and named entries in --thinking-mix: {raw!r}")
            canon = _MODE_ALIASES.get(k.strip().lower())
            if canon is None:
                raise SelfCalibError(
                    f"unknown thinking mode {k.strip()!r} (expected one of: max, med, low, on, off)"
                )
            try:
                val = float(v.strip())
            except ValueError:
                raise SelfCalibError(f"invalid numeric weight in --thinking-mix entry {p!r}") from None
            if not math.isfinite(val) or val < 0.0:
                raise SelfCalibError(f"--thinking-mix weight for {canon!r} must be finite and >= 0, got {val}")
            if val > 0.0:
                weights[canon] = weights.get(canon, 0.0) + val

    tot = sum(weights.values())
    if tot <= 0.0:
        raise SelfCalibError("--thinking-mix weights must sum to > 0")
    return {k: weights[k] / tot for k in _CANONICAL_MODE_ORDER if k in weights}


def thinking_request_kwargs(
    mode: str,
    *,
    use_toggle: bool = True,
    send_reasoning_effort: bool = True,
) -> dict[str, Any]:
    """Build OpenAI request extra fields for a thinking mode."""
    if not use_toggle or mode == "native":
        return {}
    if mode == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if mode == "on":
        return {"chat_template_kwargs": {"enable_thinking": True}}
    if mode in _REASONING_EFFORT_MAP:
        out: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": True}}
        if send_reasoning_effort:
            out["reasoning_effort"] = _REASONING_EFFORT_MAP[mode]
        return out
    raise SelfCalibError(f"unsupported thinking mode: {mode!r}")


def _allocate_counts(avail: dict[str, int], target: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder water-filling integer allocation respecting availability caps."""
    cats = sorted(k for k, v in avail.items() if v > 0)
    if not cats or target <= 0:
        return {c: 0 for c in cats}
    target = min(int(target), sum(avail[c] for c in cats))
    w_sum = sum(weights.get(c, 0.0) for c in cats)
    if w_sum <= 0.0:
        w = {c: float(avail[c]) / float(sum(avail[x] for x in cats)) for c in cats}
    else:
        w = {c: weights.get(c, 0.0) / w_sum for c in cats}

    take = {c: 0 for c in cats}
    rem = target
    active = [c for c in cats if w[c] > 0.0]
    while rem > 0 and active:
        w_tot = sum(w[c] for c in active)
        exact = {c: rem * (w[c] / w_tot) for c in active}
        progressed = False
        for c in active:
            add = min(avail[c] - take[c], int(math.floor(exact[c])))
            if add > 0:
                take[c] += add
                rem -= add
                progressed = True
        if rem <= 0:
            break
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


def _serialize_openai_tool_calls(tc: list[Any]) -> list[Any]:
    """Preserve OpenAI-compatible ``tool_calls`` objects with JSON-string ``function.arguments``."""
    out: list[Any] = []
    for item in tc:
        if not isinstance(item, dict):
            out.append(item)
            continue
        item_c = dict(item)
        fn = item_c.get("function")
        if isinstance(fn, dict):
            fn_c = dict(fn)
            args = fn_c.get("arguments")
            if isinstance(args, (dict, list)):
                fn_c["arguments"] = json.dumps(args, ensure_ascii=False)
            elif args is not None and not isinstance(args, str):
                fn_c["arguments"] = str(args)
            item_c["function"] = fn_c
        out.append(item_c)
    return out


def load_prompt_seeds(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load prompt seed records from a ``.jsonl`` or ``.jsonl.gz`` file."""
    src = Path(path) if path is not None else DEFAULT_SEEDS_PATH
    if not src.is_file():
        raise SelfCalibError(f"prompt seed file not found: {src}")

    seeds: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with _open_text_auto(src) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SelfCalibError(f"{src}:{lineno}: invalid JSON ({exc})") from None
            if not isinstance(obj, dict):
                raise SelfCalibError(f"{src}:{lineno}: expected JSON object")

            msgs_raw = obj.get("messages")
            messages: list[dict[str, Any]] = []
            if isinstance(msgs_raw, list) and msgs_raw:
                for m in msgs_raw:
                    if not isinstance(m, dict):
                        continue
                    role = str(m.get("role") or "user").strip() or "user"
                    content = _extract_message_content(m.get("content"))
                    rc_s = _extract_reasoning_text(m)
                    tc = m.get("tool_calls")
                    has_tc = isinstance(tc, list) and len(tc) > 0
                    fc = m.get("function_call")
                    has_fc = isinstance(fc, dict) and len(fc) > 0
                    if content.strip() or rc_s is not None or has_tc or has_fc:
                        entry: dict[str, Any] = {"role": role, "content": content}
                        if rc_s is not None:
                            entry["reasoning_content"] = rc_s
                        if has_tc:
                            entry["tool_calls"] = _serialize_openai_tool_calls(tc)
                        if has_fc:
                            entry["function_call"] = fc
                        for meta_k in ("tool_call_id", "name"):
                            mv = m.get(meta_k)
                            if isinstance(mv, str) and mv.strip():
                                entry[meta_k] = mv.strip()
                        messages.append(entry)
            else:
                for key in ("prompt", "question", "instruction", "problem", "text"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        inp = obj.get("input")
                        if key == "instruction" and isinstance(inp, str) and inp.strip():
                            val = f"{val.strip()}\n\n{inp.strip()}"
                        messages = [{"role": "user", "content": val.strip()}]
                        break
            if not messages:
                raise SelfCalibError(f"{src}:{lineno}: record has no usable 'messages' or prompt text")

            raw_id = obj.get("id")
            if isinstance(raw_id, str) and raw_id.strip():
                pid = raw_id.strip()
            else:
                pid = f"prompt_{lineno:05d}"
            if pid in seen_ids:
                raise SelfCalibError(f"{src}:{lineno}: duplicate prompt id {pid!r}")
            seen_ids.add(pid)

            cat = str(obj.get("category") or obj.get("kind") or "general").strip() or "general"
            rec: dict[str, Any] = {
                "id": pid,
                "category": cat,
                "messages": messages,
            }
            for meta_k in ("sub_lang", "sub_type", "turn_pattern"):
                mv = obj.get(meta_k)
                if isinstance(mv, str) and mv.strip():
                    rec[meta_k] = mv.strip()
            tools = _extract_record_tools(obj)
            if tools:
                rec["tools"] = tools
            seeds.append(rec)

    if not seeds:
        raise SelfCalibError(f"{src}: prompt seed file contains 0 records")
    return seeds


def _round_robin_by_sub_lang(items: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Sample ``k`` items evenly across ``sub_lang`` groups (preserving diversity at any count)."""
    if k <= 0 or not items:
        return []
    if k >= len(items):
        out = list(items)
        rng.shuffle(out)
        return out
    has_sub = any("sub_lang" in x for x in items)
    if not has_sub:
        pool = list(items)
        rng.shuffle(pool)
        return pool[:k]

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        sl = str(item.get("sub_lang") or "_other")
        groups.setdefault(sl, []).append(item)
    lang_keys = sorted(groups)
    rng.shuffle(lang_keys)
    for lk in lang_keys:
        rng.shuffle(groups[lk])

    chosen: list[dict[str, Any]] = []
    idx = 0
    while len(chosen) < k:
        progressed = False
        for lk in lang_keys:
            grp = groups[lk]
            if idx < len(grp):
                chosen.append(grp[idx])
                progressed = True
                if len(chosen) >= k:
                    break
        if not progressed:
            break
        idx += 1
    return chosen


def select_balanced_prompts(
    seeds: list[dict[str, Any]],
    count: int,
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically select up to ``count`` prompts balanced across domains and ``sub_lang``."""
    if count < 1:
        raise SelfCalibError(f"--count must be >= 1, got {count}")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for s in seeds:
        by_cat.setdefault(s["category"], []).append(s)

    avail = {c: len(v) for c, v in by_cat.items()}
    target = min(int(count), len(seeds))

    if all(c in avail for c in DEFAULT_DOMAIN_WEIGHTS):
        weights = dict(DEFAULT_DOMAIN_WEIGHTS)
    else:
        tot = float(sum(avail.values()))
        weights = {c: float(n) / tot for c, n in avail.items()}

    quotas = _allocate_counts(avail, target, weights)
    rng = random.Random(seed)
    selected_by_cat: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(quotas):
        q = quotas[cat]
        if q > 0:
            selected_by_cat[cat] = _round_robin_by_sub_lang(by_cat[cat], q, rng)

    # Interleave domains round-robin so partial/interrupted runs stay balanced across domains
    cat_order = [c for c in ("code", "tools", "math", "multilingual", "chat", "structured") if c in selected_by_cat]
    cat_order.extend(c for c in sorted(selected_by_cat) if c not in cat_order)
    interleaved: list[dict[str, Any]] = []
    pos = 0
    while len(interleaved) < sum(len(v) for v in selected_by_cat.values()):
        progressed = False
        for cat in cat_order:
            lst = selected_by_cat[cat]
            if pos < len(lst):
                interleaved.append(lst[pos])
                progressed = True
        if not progressed:
            break
        pos += 1
    return interleaved


def assign_thinking_modes(
    prompts: list[dict[str, Any]],
    mix: dict[str, float] | None,
    *,
    use_toggle: bool = True,
    seed: int = 0,
) -> list[tuple[dict[str, Any], str]]:
    """Stratify thinking-mode assignments per domain according to ``mix``."""
    if not use_toggle or not mix:
        return [(p, "native") for p in prompts]

    rng = random.Random(seed + 104729)
    by_cat_indices: dict[str, list[int]] = {}
    for idx, p in enumerate(prompts):
        by_cat_indices.setdefault(p["category"], []).append(idx)

    assigned = ["native"] * len(prompts)
    mode_keys = list(mix.keys())
    for cat in sorted(by_cat_indices):
        idxs = by_cat_indices[cat]
        avail_modes = {m: len(idxs) for m in mode_keys}
        quotas = _allocate_counts(avail_modes, len(idxs), mix)
        mode_pool: list[str] = []
        for m in mode_keys:
            mode_pool.extend([m] * quotas.get(m, 0))
        rng.shuffle(mode_pool)
        for i, m in zip(idxs, mode_pool):
            assigned[i] = m

    return list(zip(prompts, assigned))


def detect_repetition_loop(text: str) -> str | None:
    """Detect runaway trailing repetition loops using 16-word and 64-char n-gram checks.

    Returns a short diagnostic reason string if a runaway loop is detected, else ``None``.
    """
    if not text:
        return None
    s = text.rstrip()
    if not s:
        return None

    # 1. Single-character spam runaway (e.g. >= 256 identical non-space chars at tail)
    if len(s) >= 256:
        last_ch = s[-1]
        if not last_ch.isspace() and s.endswith(last_ch * 256):
            return "single_char_runaway"

    # 2. 16-word trailing & trailing-window n-gram repetition check
    words = s.split()
    if len(words) >= 48:
        tail_words = words[-256:]
        tail16 = tuple(tail_words[-16:])
        n_tail = len(tail_words)
        tail_hits = 0
        for i in range(0, n_tail - 15):
            if tuple(tail_words[i : i + 16]) == tail16:
                tail_hits += 1
        if tail_hits >= 3:
            return "trailing_16word_loop"

        win_words = words[-160:]
        seen_16: Counter[tuple[str, ...]] = Counter()
        for i in range(0, len(win_words) - 15):
            ng = tuple(win_words[i : i + 16])
            seen_16[ng] += 1
            if seen_16[ng] >= 3:
                return "window_16word_loop"

    # 3. 64-character trailing n-gram repetition check (skipping trivial low-entropy borders like '----')
    window = s[-2048:]
    if len(window) >= 192:
        tail_slice = window[-1024:]
        tail64 = window[-64:]
        if len(set(tail64)) >= 4 and tail_slice.count(tail64) >= 3:
            return "trailing_64char_loop"
        for shift in (16, 32, 48):
            if len(window) >= 64 + shift:
                blk = window[-64 - shift : -shift]
                if len(set(blk)) >= 4 and tail_slice.count(blk) >= 3:
                    return "periodic_64char_loop"

    return None


def split_think_and_target_chars(
    content: str,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
) -> tuple[int, int]:
    """Return ``(think_chars, non_think_target_chars)`` for an assistant reply."""
    think_chars = len(reasoning_content.strip()) if isinstance(reasoning_content, str) and reasoning_content.strip() else 0

    rem = content or ""
    for m in _THINK_BLOCK_RE.finditer(rem):
        think_chars += len(m.group(0).strip())
    rem = _THINK_BLOCK_RE.sub("", rem)

    unclosed = _UNCLOSED_THINK_RE.search(rem)
    if unclosed is not None:
        think_chars += len(unclosed.group(0).strip())
        rem = rem[: unclosed.start()]

    non_think_chars = len(rem.strip())
    if isinstance(tool_calls, list) and tool_calls:
        non_think_chars += len(json.dumps(tool_calls, ensure_ascii=False, separators=(",", ":")))
    return think_chars, non_think_chars


def _extract_response_reasoning(msg: dict[str, Any]) -> str | None:
    for key in ("reasoning_content", "reasoning", "thinking"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def validate_completion(resp: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, str]:
    """Validate an OpenAI ``/v1/chat/completions`` JSON response.

    Returns ``(assistant_message_or_None, reject_reason_or_None, finish_reason)``.
    """
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None, "malformed_response", "missing"

    choice = choices[0]
    raw_fr = choice.get("finish_reason")
    finish_reason = str(raw_fr).strip().lower() if raw_fr is not None else "missing"
    if not finish_reason:
        finish_reason = "missing"

    if finish_reason in TRUNCATED_FINISH_REASONS:
        return None, "length", finish_reason
    if finish_reason not in NATURAL_EOS_REASONS:
        return None, f"finish_reason:{finish_reason}", finish_reason

    msg = choice.get("message")
    if not isinstance(msg, dict):
        return None, "malformed_message", finish_reason

    content = _extract_message_content(msg.get("content"))
    reasoning = _extract_response_reasoning(msg)
    raw_tc = msg.get("tool_calls")
    tool_calls = raw_tc if isinstance(raw_tc, list) and len(raw_tc) > 0 else None
    raw_fc = msg.get("function_call")
    function_call = raw_fc if isinstance(raw_fc, dict) and len(raw_fc) > 0 else None

    _, non_think_chars = split_think_and_target_chars(content, reasoning, tool_calls)
    if non_think_chars == 0 and function_call is None:
        return None, "empty_final", finish_reason

    loop_hit = detect_repetition_loop(content)
    if loop_hit is None and reasoning is not None:
        loop_hit = detect_repetition_loop(reasoning)
    if loop_hit is not None:
        return None, f"loop:{loop_hit}", finish_reason

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": content,
    }
    if reasoning is not None:
        assistant_msg["reasoning_content"] = reasoning
    if tool_calls is not None:
        assistant_msg["tool_calls"] = tool_calls
    if function_call is not None:
        assistant_msg["function_call"] = function_call
    return assistant_msg, None, finish_reason


def _post_chat_completion(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 300.0,
    retries: int = 2,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(max(0, int(retries)) + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise SelfCalibError("server returned non-object JSON response")
                return parsed
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(8.0, 0.5 * (2**attempt)))
                continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = RuntimeError(str(exc))
            if attempt < retries:
                time.sleep(min(8.0, 0.5 * (2**attempt)))
                continue
            raise last_err from None
    raise last_err or RuntimeError("request failed")


def sample_external_anchor(
    n_onpolicy: int,
    ratio: float,
    *,
    anchor_path: Path | str | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Sample diverse non-thinking external anchor records from ``default_calib.jsonl.gz``.

    With ``ratio = 0.20``, returns ``round(n_onpolicy * 0.20 / 0.80)`` records so the
    final blended corpus is 80% on-policy and 20% external anchor.
    """
    if ratio <= 0.0 or n_onpolicy <= 0:
        return []
    if not math.isfinite(ratio) or ratio >= 1.0:
        raise SelfCalibError(f"--external-anchor must be in [0.0, 1.0), got {ratio}")

    n_anchor = int(round(float(n_onpolicy) * float(ratio) / (1.0 - float(ratio))))
    if n_anchor <= 0:
        return []

    src = Path(anchor_path) if anchor_path is not None else DEFAULT_CALIB_PATH
    if not src.is_file():
        raise SelfCalibError(
            f"external anchor corpus not found: {src} (pass --external-anchor 0.0 to disable blending)"
        )

    text_by_cat: dict[str, list[dict[str, Any]]] = {}
    msg_by_cat: dict[str, list[dict[str, Any]]] = {}
    with _open_text_auto(src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            cat = str(obj.get("category") or obj.get("kind") or "general").strip() or "general"
            msgs = obj.get("messages")
            if isinstance(msgs, list) and msgs:
                # Never inject off-policy foreign <think> traces from external anchor records
                if _has_reasoning_trace(msgs):
                    continue
                msg_by_cat.setdefault(cat, []).append(obj)
            elif isinstance(obj.get("text"), str) and obj["text"].strip():
                text_by_cat.setdefault(cat, []).append(obj)

    rng = random.Random(seed + 7919)
    pool_by_cat: dict[str, list[dict[str, Any]]] = {}
    all_cats = sorted(set(text_by_cat) | set(msg_by_cat))
    for cat in all_cats:
        texts = list(text_by_cat.get(cat, []))
        msgs = list(msg_by_cat.get(cat, []))
        rng.shuffle(texts)
        rng.shuffle(msgs)
        # Prefer diverse external prose/code documents first, then plain non-thinking turns
        pool_by_cat[cat] = texts + msgs

    avail = {c: len(v) for c, v in pool_by_cat.items() if v}
    if not avail:
        raise SelfCalibError(f"external anchor corpus {src} contained 0 eligible non-thinking records")

    if all(c in avail for c in DEFAULT_DOMAIN_WEIGHTS):
        weights = dict(DEFAULT_DOMAIN_WEIGHTS)
    else:
        tot = float(sum(avail.values()))
        weights = {c: float(n) / tot for c, n in avail.items()}

    quotas = _allocate_counts(avail, n_anchor, weights)
    anchors: list[dict[str, Any]] = []
    idx_counter = 0
    for cat in sorted(quotas):
        for rec in pool_by_cat[cat][: quotas[cat]]:
            idx_counter += 1
            copied = dict(rec)
            copied["source"] = "external_anchor"
            copied.setdefault("id", f"ext_anchor_{cat}_{idx_counter:04d}")
            anchors.append(copied)
    return anchors


def _load_resumed_records(out_path: Path, ckpt_path: Path) -> dict[str, dict[str, Any]]:
    """Load already-completed on-policy records by prompt ID from existing output and checkpoint."""
    resumed: dict[str, dict[str, Any]] = {}
    for src in (out_path, ckpt_path):
        if not src.is_file():
            continue
        try:
            with _open_text_auto(src) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("source") == "external_anchor":
                        continue
                    pid = obj.get("id")
                    if isinstance(pid, str) and pid.strip():
                        resumed[pid.strip()] = obj
        except (OSError, gzip.BadGzipFile):
            continue
    return resumed


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically write JSONL or gzipped JSONL via per-PID temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    is_gz = path.name.lower().endswith(".gz")
    try:
        if is_gz:
            with open(tmp, "wb") as raw_f:
                with gzip.GzipFile(filename=path.stem, mode="wb", fileobj=raw_f, compresslevel=6, mtime=0) as gz:
                    for rec in records:
                        gz.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                raw_f.flush()
                os.fsync(raw_f.fileno())
        else:
            with open(tmp, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def compute_non_think_domain_stats(records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Compute per-domain non-``<think>`` character share and floor warnings across on-policy records."""
    think_by_cat: Counter[str] = Counter()
    non_think_by_cat: Counter[str] = Counter()
    count_by_cat: Counter[str] = Counter()

    for rec in records:
        if rec.get("source") == "external_anchor":
            continue
        cat = str(rec.get("category") or "general")
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or not msgs:
            continue
        # Score the generated final assistant turn
        last_asst = None
        for m in reversed(msgs):
            if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "assistant":
                last_asst = m
                break
        if last_asst is None:
            continue
        content = _extract_message_content(last_asst.get("content"))
        reasoning = _extract_response_reasoning(last_asst)
        tc = last_asst.get("tool_calls") if isinstance(last_asst.get("tool_calls"), list) else None
        t_ch, nt_ch = split_think_and_target_chars(content, reasoning, tc)
        think_by_cat[cat] += t_ch
        non_think_by_cat[cat] += nt_ch
        count_by_cat[cat] += 1

    stats: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for cat in sorted(count_by_cat):
        t_ch = int(think_by_cat[cat])
        nt_ch = int(non_think_by_cat[cat])
        tot = t_ch + nt_ch
        share = float(nt_ch) / float(tot) if tot > 0 else 0.0
        below_floor = cat in NON_THINK_FLOOR_DOMAINS and share < NON_THINK_FLOOR_RATIO
        stats[cat] = {
            "count": int(count_by_cat[cat]),
            "think_chars": t_ch,
            "non_think_chars": nt_ch,
            "non_think_share": share,
            "below_floor": below_floor,
        }
        if below_floor:
            warnings.append(
                f"domain {cat!r} non-<think> share is {share * 100.0:.1f}% "
                f"(< {NON_THINK_FLOOR_RATIO * 100.0:.0f}% target-token floor)"
            )
    return stats, warnings


def run_self_calib(
    *,
    base_url: str,
    model: str,
    out_path: str | Path,
    prompts_path: str | Path | None = None,
    count: int | None = None,
    preset: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    temperature: float | None = DEFAULT_TEMPERATURE,
    top_p: float | None = DEFAULT_TOP_P,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    api_key: str | None = None,
    thinking_mix: str = DEFAULT_THINKING_MIX,
    no_thinking_toggle: bool = False,
    no_reasoning_effort: bool = False,
    external_anchor: float = DEFAULT_EXTERNAL_ANCHOR,
    external_anchor_path: str | Path | None = None,
    resume: bool = False,
    allow_partial: bool = False,
    seed: int = 0,
    timeout: float = 300.0,
    retries: int = 2,
    report_json: str | Path | None = None,
) -> dict[str, Any]:
    """Execute on-policy self-calibration generation with full quality & hygiene gates."""
    url = _normalize_completions_url(base_url)
    model_id = str(model).strip()
    if not model_id:
        raise SelfCalibError("--model must not be empty")
    eff_count, eff_preset = resolve_prompt_count(preset=preset, count=count)
    if concurrency < 1:
        raise SelfCalibError(f"--concurrency must be >= 1, got {concurrency}")
    if max_tokens < 16:
        raise SelfCalibError(f"--max-tokens must be >= 16, got {max_tokens}")
    if not math.isfinite(external_anchor) or external_anchor < 0.0 or external_anchor >= 1.0:
        raise SelfCalibError(f"--external-anchor must be in [0.0, 1.0), got {external_anchor}")

    parsed_mix = None if no_thinking_toggle else parse_thinking_mix(thinking_mix)
    seeds = load_prompt_seeds(prompts_path)
    if eff_count > len(seeds):
        print(
            f"[fitq self-calib] WARNING: requested count {eff_count} exceeds available prompts ({len(seeds)}); "
            f"using all {len(seeds)} prompts without duplication.",
            file=sys.stderr,
        )
    selected = select_balanced_prompts(seeds, eff_count, seed=seed)
    scheduled = assign_thinking_modes(
        selected,
        parsed_mix,
        use_toggle=not no_thinking_toggle,
        seed=seed,
    )

    out_p = Path(out_path)
    ckpt_p = out_p.with_name(f"{out_p.name}.ckpt.jsonl")
    eff_api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")

    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        prior = _load_resumed_records(out_p, ckpt_p)
        for prompt_rec, _ in scheduled:
            pid = prompt_rec["id"]
            if pid in prior:
                completed_by_id[pid] = prior[pid]
    else:
        ckpt_p.unlink(missing_ok=True)

    pending = [(p, mode) for p, mode in scheduled if p["id"] not in completed_by_id]
    n_resumed = len(completed_by_id)

    ckpt_lock = threading.Lock()
    rejections: Counter[str] = Counter()
    natural_eos_new = 0
    new_accepted: dict[str, dict[str, Any]] = {}

    if pending:
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        # Ensure resumed records from out_p are preserved in ckpt_p if we crash mid-run
        if resume and completed_by_id and not ckpt_p.exists():
            with open(ckpt_p, "w", encoding="utf-8") as cf:
                for rec in completed_by_id.values():
                    cf.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                cf.flush()
                os.fsync(cf.fileno())

        def _worker(item: tuple[dict[str, Any], str]) -> tuple[str, dict[str, Any] | None, str | None, bool]:
            prompt_rec, mode = item
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": prompt_rec["messages"],
                "max_tokens": int(max_tokens),
            }
            if temperature is not None:
                payload["temperature"] = float(temperature)
            if top_p is not None:
                payload["top_p"] = float(top_p)
            if top_k is not None:
                payload["top_k"] = int(top_k)
            if presence_penalty is not None:
                payload["presence_penalty"] = float(presence_penalty)
            if "tools" in prompt_rec:
                payload["tools"] = prompt_rec["tools"]
            payload.update(
                thinking_request_kwargs(
                    mode,
                    use_toggle=not no_thinking_toggle,
                    send_reasoning_effort=not no_reasoning_effort,
                )
            )
            try:
                resp = _post_chat_completion(
                    url,
                    payload,
                    api_key=eff_api_key,
                    timeout=timeout,
                    retries=retries,
                )
            except Exception as exc:
                return prompt_rec["id"], None, f"api_error:{exc}", False

            asst_msg, reject_reason, finish_reason = validate_completion(resp)
            is_nat_eos = finish_reason in NATURAL_EOS_REASONS
            if reject_reason is not None or asst_msg is None:
                return prompt_rec["id"], None, reject_reason or "rejected", is_nat_eos

            out_rec: dict[str, Any] = {
                "id": prompt_rec["id"],
                "source": "self_calib",
                "model": model_id,
                "category": prompt_rec["category"],
                "thinking_mode": mode,
                "finish_reason": finish_reason,
                "messages": [*prompt_rec["messages"], asst_msg],
            }
            for meta_k in ("sub_lang", "sub_type", "turn_pattern"):
                if meta_k in prompt_rec:
                    out_rec[meta_k] = prompt_rec[meta_k]
            if "tools" in prompt_rec:
                out_rec["tools"] = prompt_rec["tools"]
            return prompt_rec["id"], out_rec, None, is_nat_eos

        with open(ckpt_p, "a", encoding="utf-8") as ckpt_f:
            with ThreadPoolExecutor(max_workers=int(concurrency)) as pool:
                futures = [pool.submit(_worker, item) for item in pending]
                for fut in as_completed(futures):
                    pid, rec, rej, is_nat_eos = fut.result()
                    if is_nat_eos:
                        natural_eos_new += 1
                    if rej is not None or rec is None:
                        bucket = (
                            "api_error"
                            if (rej or "").startswith("api_error:")
                            else ("loop" if (rej or "").startswith("loop:") else (rej or "rejected"))
                        )
                        rejections[bucket] += 1
                        continue
                    with ckpt_lock:
                        new_accepted[pid] = rec
                        ckpt_f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                        ckpt_f.flush()
                        os.fsync(ckpt_f.fileno())

    all_accepted_map = {**completed_by_id, **new_accepted}
    ordered_onpolicy = [all_accepted_map[p["id"]] for p, _ in scheduled if p["id"] in all_accepted_map]

    n_scheduled = len(scheduled)
    n_accepted = len(ordered_onpolicy)
    n_natural_eos_total = n_resumed + natural_eos_new
    natural_eos_rate = float(n_natural_eos_total) / float(max(1, n_scheduled))

    domain_stats, non_think_warnings = compute_non_think_domain_stats(ordered_onpolicy)
    mode_counts = Counter(str(r.get("thinking_mode", "native")) for r in ordered_onpolicy)
    sub_lang_counts: dict[str, dict[str, int]] = {}
    for r in ordered_onpolicy:
        sl = r.get("sub_lang")
        if isinstance(sl, str) and sl:
            cat = str(r.get("category", "general"))
            sub_lang_counts.setdefault(cat, {})
            sub_lang_counts[cat][sl] = sub_lang_counts[cat].get(sl, 0) + 1

    eos_gate_passed = (n_accepted > 0) and (natural_eos_rate >= NATURAL_EOS_FLOOR)
    anchors: list[dict[str, Any]] = []
    wrote_output = False
    if n_accepted > 0 and (eos_gate_passed or allow_partial):
        if external_anchor > 0.0:
            anchors = sample_external_anchor(
                n_accepted,
                external_anchor,
                anchor_path=external_anchor_path,
                seed=seed,
            )
        final_records = ordered_onpolicy + anchors
        _atomic_write_jsonl(out_p, final_records)
        ckpt_p.unlink(missing_ok=True)
        wrote_output = True

    summary: dict[str, Any] = {
        "format": "fitq-self-calib/1",
        "model": model_id,
        "base_url": url,
        "out": str(out_p),
        "preset": eff_preset,
        "requested_count": eff_count,
        "wrote_output": wrote_output,
        "scheduled": n_scheduled,
        "resumed": n_resumed,
        "requested": len(pending),
        "accepted": n_accepted,
        "external_anchor_count": len(anchors),
        "total_written": (n_accepted + len(anchors)) if wrote_output else 0,
        "external_anchor_ratio_actual": (
            float(len(anchors)) / float(n_accepted + len(anchors)) if (wrote_output and (n_accepted + len(anchors)) > 0) else 0.0
        ),
        "natural_eos_count": n_natural_eos_total,
        "natural_eos_rate": natural_eos_rate,
        "natural_eos_floor": NATURAL_EOS_FLOOR,
        "eos_gate_passed": eos_gate_passed,
        "allow_partial": bool(allow_partial),
        "rejections": dict(sorted(rejections.items())),
        "thinking_modes": dict(sorted(mode_counts.items())),
        "domains": domain_stats,
        "sub_langs": sub_lang_counts,
        "warnings": list(non_think_warnings),
    }
    if not eos_gate_passed:
        summary["warnings"].append(
            f"natural-EOS rate {natural_eos_rate * 100.0:.2f}% is below {NATURAL_EOS_FLOOR * 100.0:.0f}% gate "
            f"(length cutoffs: {rejections.get('length', 0)}, empty: {rejections.get('empty_final', 0)}, "
            f"loops: {rejections.get('loop', 0)}, api_errors: {rejections.get('api_error', 0)})"
        )

    if report_json is not None:
        atomic_write_json(report_json, summary, indent=2, sort_keys=True, trailing_newline=True)

    return summary


def format_summary(summary: dict[str, Any]) -> str:
    """Format a human-readable quality & coverage report for ``fitq self-calib``."""
    preset_tag = f" preset={summary['preset']}" if summary.get("preset") else ""
    lines = [
        f"[fitq self-calib] model={summary['model']}{preset_tag} out={summary['out']}",
        (
            f"  Prompts: scheduled={summary['scheduled']} resumed={summary['resumed']} "
            f"accepted={summary['accepted']} external_anchor={summary['external_anchor_count']} "
            f"total_written={summary['total_written']}"
        ),
        (
            f"  Natural EOS: {summary['natural_eos_count']}/{summary['scheduled']} "
            f"({summary['natural_eos_rate'] * 100.0:.2f}%, gate >= {summary['natural_eos_floor'] * 100.0:.0f}%)"
        ),
    ]
    rejs = summary.get("rejections") or {}
    if rejs:
        rej_str = ", ".join(f"{k}={v}" for k, v in sorted(rejs.items()))
        lines.append(f"  Rejected: {rej_str}")
    modes = summary.get("thinking_modes") or {}
    if modes:
        mode_str = ", ".join(f"{k}={v}" for k, v in sorted(modes.items()))
        lines.append(f"  Thinking modes: {mode_str}")

    domains = summary.get("domains") or {}
    if domains:
        lines.append("  By domain (non-<think> target share):")
        for cat in sorted(domains):
            d = domains[cat]
            flag = " [WARN <40%]" if d.get("below_floor") else ""
            lines.append(
                f"    {cat:<14} n={d['count']:>4}  non_think={d['non_think_share'] * 100.0:5.1f}%  "
                f"target_chars={d['non_think_chars']}  think_chars={d['think_chars']}{flag}"
            )
    for w in summary.get("warnings") or []:
        lines.append(f"  WARNING: {w}")
    if summary.get("wrote_output"):
        lines.append(f"  Ready for quantization: fitq quantize --text {summary['out']} ...")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq self-calib",
        description=(
            "Generate on-policy FITQ calibration text via an OpenAI-compatible /v1/chat/completions endpoint. "
            "IMPORTANT: always point --base-url / --model at the UNQUANTIZED original model (BF16/FP16) using "
            "its model-card sampling settings — NEVER a quantized checkpoint."
        ),
        epilog=(
            "IMPORTANT: Always generate self-calibration corpora from the unquantized original model (BF16/FP16) "
            "using its recommended model-card sampling settings (--temperature, --top-p, --top-k, "
            "--presence-penalty). Never point fitq self-calib at a quantized checkpoint."
        ),
    )
    p.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible API base URL serving the UNQUANTIZED original model (e.g. http://127.0.0.1:8000/v1)",
    )
    p.add_argument("--model", required=True, help="Unquantized original model ID served by the endpoint")
    p.add_argument("--out", required=True, help="Output .jsonl.gz (or .jsonl) calibration file path")
    p.add_argument(
        "--prompts",
        default=None,
        help="Optional custom prompt .jsonl/.jsonl.gz (default: bundled leak-disjoint 1,296-prompt 6-domain seed bank)",
    )
    p.add_argument(
        "--preset",
        choices=tuple(PRESET_COUNTS.keys()),
        default=None,
        help=(
            "Prompt volume preset (cannot be combined with --count; default when neither is given: max): "
            "max=600 (default — dense --quality max 256 rows + MoE base 128 rows), "
            "standard=300 (dense --quality standard 128 rows + MoE base 128 rows), "
            "moe=1200 (full MoE 128 base + 384 coverage = 1.05M+ tokens on its own)"
        ),
    )
    p.add_argument(
        "--count",
        type=int,
        default=None,
        help=(
            f"Explicit number of on-policy prompts to generate across the 6 domains "
            f"(cannot be combined with --preset; default: --preset {DEFAULT_PRESET} = {DEFAULT_COUNT})"
        ),
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Concurrent HTTP worker threads (default: {DEFAULT_CONCURRENCY})",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
    p.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        help=f"Nucleus sampling top-p (default: {DEFAULT_TOP_P})",
    )
    p.add_argument("--top-k", type=int, default=None, help="Optional top-k sampling parameter")
    p.add_argument("--presence-penalty", type=float, default=None, help="Optional presence_penalty parameter")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum completion tokens per reply (default: {DEFAULT_MAX_TOKENS})",
    )
    p.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key (falls back to OPENAI_API_KEY environment variable)",
    )
    p.add_argument(
        "--thinking-mix",
        default=DEFAULT_THINKING_MIX,
        help=(
            f"Reasoning-effort mix as 'max,med,low,off' (default: {DEFAULT_THINKING_MIX}) "
            "or named pairs such as 'on:50,off:50'"
        ),
    )
    p.add_argument(
        "--no-thinking-toggle",
        action="store_true",
        help="Disable chat_template_kwargs/reasoning_effort injection (for single-mode non-reasoning models)",
    )
    p.add_argument(
        "--no-reasoning-effort",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking without the reasoning_effort field",
    )
    p.add_argument(
        "--external-anchor",
        type=float,
        default=DEFAULT_EXTERNAL_ANCHOR,
        help=(
            f"Fraction of final corpus blended from diverse external docs (default: {DEFAULT_EXTERNAL_ANCHOR} = "
            "80%% on-policy / 20%% external anchor; 0.0 disables blending)"
        ),
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run by skipping prompt IDs already saved in the checkpoint or output file",
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write accepted records even when natural-EOS rate drops below 95%% (default refuses)",
    )
    p.add_argument("--seed", type=int, default=0, help="Deterministic prompt/anchor sampling seed (default: 0)")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default: 300)")
    p.add_argument("--retries", type=int, default=2, help="Transient HTTP retry count (default: 2)")
    p.add_argument("--report-json", default=None, help="Optional path to write the machine-readable JSON summary")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_self_calib(
            base_url=args.base_url,
            model=args.model,
            out_path=args.out,
            prompts_path=args.prompts,
            count=args.count,
            preset=args.preset,
            concurrency=args.concurrency,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
            thinking_mix=args.thinking_mix,
            no_thinking_toggle=args.no_thinking_toggle,
            no_reasoning_effort=args.no_reasoning_effort,
            external_anchor=args.external_anchor,
            resume=args.resume,
            allow_partial=args.allow_partial,
            seed=args.seed,
            timeout=args.timeout,
            retries=args.retries,
            report_json=args.report_json,
        )
    except SelfCalibError as exc:
        print(f"[fitq self-calib] ERROR: {exc}", file=sys.stderr)
        return 2

    print(format_summary(summary))
    if summary["accepted"] == 0:
        print("[fitq self-calib] ERROR: 0 accepted replies; refusing to write an empty file.", file=sys.stderr)
        return 2
    if not summary["eos_gate_passed"] and not args.allow_partial:
        print(
            "[fitq self-calib] ERROR: natural-EOS rate fell below 95%; raise --max-tokens and re-run with "
            "--resume, or pass --allow-partial to keep accepted records.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
