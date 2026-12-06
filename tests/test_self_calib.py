# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for ``fitq self-calib`` CLI, bundled seed bank, quality gates, resume, and ingest."""
from __future__ import annotations

from collections import Counter
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

import pytest

from fitq import cli
from fitq.text import ingest
from fitq.text import self_calib as sc


class _MockOpenAIServer:
    """Thread-safe local OpenAI ``/v1/chat/completions`` mock HTTP server for testing."""

    def __init__(self, handler_fn: Callable[[dict[str, Any], dict[str, str]], tuple[int, dict[str, Any]]]) -> None:
        self.handler_fn = handler_fn
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "_MockOpenAIServer":
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer.lock:
                    outer.requests.append(payload)
                    outer.headers_seen.append(hdrs)
                    outer.in_flight += 1
                    if outer.in_flight > outer.max_in_flight:
                        outer.max_in_flight = outer.in_flight
                try:
                    status, body = outer.handler_fn(payload, hdrs)
                finally:
                    with outer.lock:
                        outer.in_flight -= 1
                encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def _flatten_text(obj: dict[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(obj.get("text"), str):
        parts.append(obj["text"])
    if isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            if isinstance(m, dict):
                if isinstance(m.get("content"), str):
                    parts.append(m["content"])
                if isinstance(m.get("reasoning_content"), str):
                    parts.append(m["reasoning_content"])
    return "\n".join(parts)


def _shingles(text: str, k: int = 100, step: int = 10) -> set[str]:
    norm = " ".join(text.lower().split())
    if len(norm) < k:
        return {norm} if norm else set()
    return {norm[i : i + k] for i in range(0, len(norm) - k + 1, step)}


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_bundled_seeds_diversity_schemas_and_leak_disjointness():
    """Bundled seeds satisfy >=180 count, 6-domain balance, sub-lang caps, valid tools, and 0 eval overlap."""
    seeds = sc.load_prompt_seeds()
    assert len(seeds) >= 180
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids))

    cats = Counter(s["category"] for s in seeds)
    assert set(cats.keys()) == {"code", "tools", "math", "multilingual", "chat", "structured"}
    total = len(seeds)
    for domain, want_ratio in sc.DEFAULT_DOMAIN_WEIGHTS.items():
        actual_ratio = cats[domain] / total
        assert abs(actual_ratio - want_ratio) <= 0.01, f"{domain}: {actual_ratio:.3f} vs {want_ratio:.3f}"

    # Code sub-language cap (<= 25% each across all 6 language groups)
    code_langs = Counter(s.get("sub_lang") for s in seeds if s["category"] == "code")
    assert set(code_langs.keys()) == {"python", "cpp", "rust", "typescript", "go", "sql_shell"}
    for lang, n in code_langs.items():
        assert n / cats["code"] <= 0.25, f"code sub_lang {lang} exceeds 25%: {n}/{cats['code']}"

    # Multilingual balance across all 10 languages
    multi_langs = Counter(s.get("sub_lang") for s in seeds if s["category"] == "multilingual")
    assert set(multi_langs.keys()) == {"zh", "ja", "ko", "es", "fr", "de", "ru", "ar", "hi", "pt"}
    assert min(multi_langs.values()) == max(multi_langs.values()) >= 3

    # Every tools prompt carries genuine multi-tool OpenAI function schemas
    tool_seeds = [s for s in seeds if s["category"] == "tools"]
    for s in tool_seeds:
        tools = s.get("tools")
        assert isinstance(tools, list) and len(tools) >= 2
        for t in tools:
            assert t.get("type") == "function"
            fn = t.get("function")
            assert isinstance(fn, dict) and fn.get("name") and fn.get("description")
            params = fn.get("parameters")
            assert isinstance(params, dict) and params.get("type") == "object" and isinstance(params.get("properties"), dict)

    # Balanced selection at default --count 180 preserves exact 20/20/15/15/15/15 and code/multilingual spread
    sel180 = sc.select_balanced_prompts(seeds, 180, seed=0)
    assert len(sel180) == 180
    sel_cats = Counter(s["category"] for s in sel180)
    assert dict(sel_cats) == {"code": 36, "tools": 36, "math": 27, "multilingual": 27, "chat": 27, "structured": 27}
    sel_code_langs = Counter(s["sub_lang"] for s in sel180 if s["category"] == "code")
    assert all(v == 6 for v in sel_code_langs.values()) and len(sel_code_langs) == 6
    sel_multi_langs = Counter(s["sub_lang"] for s in sel180 if s["category"] == "multilingual")
    assert len(sel_multi_langs) == 10 and min(sel_multi_langs.values()) >= 2

    # Leak-disjointness vs default_eval.jsonl.gz WITH a planted-leak control!
    eval_path = ingest.DEFAULT_EVAL_PATH
    assert eval_path.is_file()
    seed_texts = [_flatten_text(s) for s in seeds]
    seed_exact = {" ".join(t.lower().split()) for t in seed_texts}
    seed_sh100: set[str] = set()
    for t in seed_texts:
        seed_sh100.update(_shingles(t, k=100, step=1))

    eval_texts: list[str] = []
    with gzip.open(eval_path, "rt", encoding="utf-8") as f:
        for line in f:
            eval_texts.append(_flatten_text(json.loads(line)))
    assert len(eval_texts) > 0

    def _count_overlaps(candidates: list[str]) -> tuple[int, int]:
        ex, sh = 0, 0
        for t in candidates:
            norm = " ".join(t.lower().split())
            if norm in seed_exact:
                ex += 1
            if _shingles(t, k=100, step=10) & seed_sh100:
                sh += 1
        return ex, sh

    real_exact, real_sh = _count_overlaps(eval_texts)
    assert real_exact == 0 and real_sh == 0, f"leak detected vs default_eval: exact={real_exact}, sh100={real_sh}"

    # Planted-leak control MUST trigger FAIL (proves detector is live!)
    planted_exact, planted_sh = _count_overlaps([seed_texts[0], "prefix noise " + seed_texts[1][:180] + " suffix"])
    assert planted_exact >= 1 and planted_sh >= 2


def test_thinking_mix_parsing_and_request_kwargs():
    mix_pos = sc.parse_thinking_mix("50,20,10,20")
    assert mix_pos == pytest.approx({"max": 0.50, "med": 0.20, "low": 0.10, "off": 0.20})

    mix_named = sc.parse_thinking_mix("on:50,off:50")
    assert mix_named == pytest.approx({"on": 0.50, "off": 0.50})

    mix_alias = sc.parse_thinking_mix("high:60,medium:20,low:10,none:10")
    assert mix_alias == pytest.approx({"max": 0.60, "med": 0.20, "low": 0.10, "off": 0.10})

    assert sc.thinking_request_kwargs("max") == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "high",
    }
    assert sc.thinking_request_kwargs("med") == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "medium",
    }
    assert sc.thinking_request_kwargs("low") == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "low",
    }
    assert sc.thinking_request_kwargs("on") == {"chat_template_kwargs": {"enable_thinking": True}}
    assert sc.thinking_request_kwargs("off") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert sc.thinking_request_kwargs("max", use_toggle=False) == {}
    assert sc.thinking_request_kwargs("max", send_reasoning_effort=False) == {
        "chat_template_kwargs": {"enable_thinking": True}
    }

    for bad in ("", "50,50", "0,0,0,0", "bogus:50,off:50", "max:-10,off:50"):
        with pytest.raises(sc.SelfCalibError):
            sc.parse_thinking_mix(bad)


def test_loop_detector_catches_word_and_char_loops_without_false_positives():
    # 1. Repeated 16-word loop
    phrase16 = "we must check the next step carefully and verify every single invariant before moving forward now"
    assert len(phrase16.split()) == 16
    assert sc.detect_repetition_loop("Intro sentence. " + " ".join([phrase16] * 4)) is not None

    # 2. Repeated 64-char CJK / non-space loop
    cjk_block = "我们需要重新检查配置文件中的网络超时参数并确保所有节点同步完成当前的事务提交状态然后再继续执行下一步操作流程以及日志归档校验工作。"
    assert len(cjk_block) >= 64
    assert sc.detect_repetition_loop("分析结果：" + (cjk_block * 4)) is not None

    # 3. Single-char spam runaway
    assert sc.detect_repetition_loop("answer: " + ("x" * 300)) == "single_char_runaway"

    # 4. Clean technical content + Markdown separator line MUST NOT false-positive
    clean_doc = (
        "| Algorithm | Ratio | Compress | Decompress | Memory | Use Case |\n"
        "|-----------|-------|----------|------------|--------|----------|\n"
        "| zstd      | high  | fast     | very fast  | low    | general  |\n"
        "| lz4       | med   | ultra    | ultra      | tiny   | realtime |\n\n"
        + "-" * 80
        + "\n"
        "def token_bucket(rate: float, cap: float) -> float:\n"
        "    return min(cap, rate * 0.5)\n"
    )
    assert sc.detect_repetition_loop(clean_doc) is None


class _IngestToolsTok:
    """Minimal tokenizer verifying native tools= and reasoning_content flow straight through fitq.text.ingest."""

    eos_token_id = 2
    vocab_size = 512

    def __init__(self) -> None:
        self.tools_rendered = 0
        self.thinking_enabled_calls = 0

    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = False, **kwargs) -> str:
        if kwargs.get("tools"):
            self.tools_rendered += 1
        if kwargs.get("enable_thinking"):
            self.thinking_enabled_calls += 1
        parts = []
        if kwargs.get("tools"):
            names = ",".join(t["function"]["name"] for t in kwargs["tools"])
            parts.append(f"<tools>{names}</tools>")
        for m in msgs:
            body = m.get("content", "")
            if m.get("reasoning_content"):
                body = f"<think>{m['reasoning_content']}</think>{body}"
            if m.get("tool_calls"):
                body = f"{body}<tc>{json.dumps(m['tool_calls'], sort_keys=True)}</tc>"
            parts.append(f"<{m['role']}>{body}</{m['role']}>")
        return "|".join(parts)

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 400) for c in s]


def test_end_to_end_concurrent_generation_anchor_and_ingest(tmp_path: Path, monkeypatch, capsys):
    """End-to-end CLI run: concurrency, native tools/tool_calls/reasoning, 80/20 anchor, and fitq.text.ingest."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-token")

    def _handler(payload: dict[str, Any], hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        assert hdrs.get("authorization") == "Bearer sk-test-token"
        assert payload["model"] == "demo-model"
        assert payload["max_tokens"] == 1024
        # Slight sleep so ThreadPoolExecutor overlaps concurrent requests deterministically
        time.sleep(0.03)
        ctk = payload.get("chat_template_kwargs") or {}
        think_on = bool(ctk.get("enable_thinking", False))
        tools = payload.get("tools")
        if tools:
            first_fn = tools[0]["function"]["name"]
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_01",
                        "type": "function",
                        "function": {
                            "name": first_fn,
                            "arguments": json.dumps({"query": "status", "limit": 5}),
                        },
                    }
                ],
            }
            if think_on:
                msg["reasoning_content"] = f"Select tool {first_fn}."
            return 200, {"choices": [{"finish_reason": "tool_calls", "message": msg}]}

        body = (
            "Section 1 outlines the core system architecture, data invariants, and bounded memory guarantees. "
            "Section 2 derives exact latency and throughput bounds under concurrent load with backpressure. "
            "Section 3 walks through failure recovery, checksum validation, and deterministic retry behavior. "
            "Section 4 provides concrete verification cases covering boundary conditions and clean shutdown."
        )
        msg = {"role": "assistant", "content": body}
        if think_on:
            msg["reasoning_content"] = "Outline key steps concisely before answering."
        return 200, {"choices": [{"finish_reason": "stop", "message": msg}]}

    out_gz = tmp_path / "calib_own.jsonl.gz"
    report_p = tmp_path / "report.json"

    with _MockOpenAIServer(_handler) as srv:
        rc = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "demo-model",
            "--out", str(out_gz),
            "--count", "20",
            "--concurrency", "4",
            "--max-tokens", "1024",
            "--external-anchor", "0.20",
            "--report-json", str(report_p),
        ])
        assert rc == 0, capsys.readouterr()
        assert len(srv.requests) == 20
        assert srv.max_in_flight >= 2, f"expected concurrent requests, peak was {srv.max_in_flight}"

        # Verify server received native tools= on tool prompts and thinking kwargs on all prompts
        reqs_with_tools = [r for r in srv.requests if r.get("tools")]
        assert len(reqs_with_tools) == 4  # 20% of 20 = 4
        ctk_flags = [r["chat_template_kwargs"]["enable_thinking"] for r in srv.requests]
        assert any(ctk_flags) and not all(ctk_flags)
        assert any(r.get("reasoning_effort") == "high" for r in srv.requests)

    assert out_gz.is_file()
    assert not out_gz.with_name(f"{out_gz.name}.ckpt.jsonl").exists()

    records = _read_jsonl_gz(out_gz)
    on_policy = [r for r in records if r.get("source") == "self_calib"]
    anchors = [r for r in records if r.get("source") == "external_anchor"]
    assert len(on_policy) == 20
    assert len(anchors) == 5  # round(20 * 0.20 / 0.80) = 5 -> exact 80/20 split!
    assert len(records) == 25

    # External anchors must NOT inject foreign <think> traces
    for a in anchors:
        if isinstance(a.get("messages"), list):
            assert not ingest._has_reasoning_trace(a["messages"])

    # Verify structured fields preserved on on-policy records
    tool_recs = [r for r in on_policy if r["category"] == "tools"]
    assert len(tool_recs) == 4
    for tr in tool_recs:
        assert tr["finish_reason"] == "tool_calls"
        assert isinstance(tr.get("tools"), list) and len(tr["tools"]) >= 2
        asst = tr["messages"][-1]
        assert asst["role"] == "assistant"
        assert isinstance(asst.get("tool_calls"), list) and len(asst["tool_calls"]) == 1

    code_recs = [r for r in on_policy if r["category"] == "code"]
    assert len(code_recs) == 4 and all(r.get("sub_lang") for r in code_recs)
    assert any("reasoning_content" in r["messages"][-1] for r in on_policy)
    assert any("reasoning_content" not in r["messages"][-1] for r in on_policy)

    # Report JSON check
    rep = json.loads(report_p.read_text(encoding="utf-8"))
    assert rep["accepted"] == 20
    assert rep["external_anchor_count"] == 5
    assert rep["external_anchor_ratio_actual"] == pytest.approx(0.20)
    assert rep["natural_eos_rate"] == pytest.approx(1.0)
    assert rep["eos_gate_passed"] is True

    # Plug generated calib_own.jsonl.gz STRAIGHT into fitq.text.ingest!
    tok = _IngestToolsTok()
    ing_out = tmp_path / "ingested_calib"
    ing_res = ingest.ingest_calibration_text(
        [str(out_gz)],
        tmp_path,
        ing_out,
        rows=12,
        seq_len=64,
        domain_weights=ingest.DEFAULT_CALIB_DOMAIN_WEIGHTS,
        tokenizer=tok,
    )
    man = ing_res["manifest"]
    assert man["rows"] == 12
    assert set(man["categories"].keys()) == {"code", "tools", "math", "multilingual", "chat", "structured"}
    assert tok.tools_rendered >= 4
    assert tok.thinking_enabled_calls >= 1


def test_quality_gates_length_empty_loop_and_allow_partial(tmp_path: Path, capsys):
    """Rejects finish_reason=='length', empty_final, and repetition loops; enforces 95% EOS gate unless --allow-partial."""
    prompts_file = tmp_path / "custom_prompts.jsonl"
    prompts = [
        {"id": f"p_{i:02d}", "category": "code", "sub_lang": "python", "messages": [{"role": "user", "content": f"Task #{i}"}]}
        for i in range(10)
    ]
    prompts_file.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")

    loop_phrase = "repeat this sixteen word runaway loop phrase over and over again until it triggers rejection"
    assert len(loop_phrase.split()) == 15
    loop_phrase16 = loop_phrase + " now"
    assert len(loop_phrase16.split()) == 16

    def _handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        txt = payload["messages"][-1]["content"]
        idx = int(txt.split("#")[1])
        if idx in (0, 1):
            # 2 length cutoffs -> natural EOS rate = 8/10 = 80% < 95%
            return 200, {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "cut off..."}}]}
        if idx == 2:
            # Empty final (only reasoning_content, blank content, no tool_calls)
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "   ", "reasoning_content": "thought only"},
                    }
                ]
            }
        if idx == 3:
            # Runaway repetition loop
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Start. " + " ".join([loop_phrase16] * 4)},
                    }
                ]
            }
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": f"Clean complete answer for item {idx} with code."},
                }
            ]
        }

    out_refuse = tmp_path / "refused.jsonl.gz"
    out_partial = tmp_path / "partial.jsonl.gz"

    with _MockOpenAIServer(_handler) as srv:
        # 1. Default strict gate MUST refuse (< 95% natural EOS) and NOT write final output
        rc_fail = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_refuse),
            "--count", "10",
            "--concurrency", "2",
            "--external-anchor", "0.0",
        ])
        captured = capsys.readouterr()
        assert rc_fail == 2
        assert not out_refuse.exists()
        assert out_refuse.with_name(f"{out_refuse.name}.ckpt.jsonl").is_file()
        assert "80.00%" in captured.out
        assert "length=2" in captured.out
        assert "empty_final=1" in captured.out
        assert "loop=1" in captured.out

        # 2. --allow-partial writes ONLY the 6 clean accepted records (drops length, empty_final, and loop!)
        rc_ok = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_partial),
            "--count", "10",
            "--concurrency", "2",
            "--external-anchor", "0.0",
            "--allow-partial",
        ])
        assert rc_ok == 0
        kept = _read_jsonl_gz(out_partial)
        assert sorted(r["id"] for r in kept) == ["p_04", "p_05", "p_06", "p_07", "p_08", "p_09"]


def test_resume_crash_recovery_and_idempotence(tmp_path: Path):
    """--resume recovers from partial checkpoint without re-querying done IDs and is 100% idempotent once done."""
    prompts_file = tmp_path / "p12.jsonl"
    prompts = [
        {"id": f"item_{i:02d}", "category": "chat", "messages": [{"role": "user", "content": f"Prompt {i}"}]}
        for i in range(12)
    ]
    prompts_file.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")

    fail_high = {"active": True}

    def _handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        idx = int(payload["messages"][-1]["content"].split()[-1])
        if fail_high["active"] and idx >= 8:
            return 500, {"error": "transient failure"}
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": f"Completed reply for prompt {idx}."},
                }
            ]
        }

    out_gz = tmp_path / "resumed.jsonl.gz"

    with _MockOpenAIServer(_handler) as srv:
        # Run 1: items 8..11 fail -> 8/12 (66.7%) < 95% gate -> refuses, leaves 8 saved in checkpoint
        rc1 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_gz),
            "--count", "12",
            "--concurrency", "2",
            "--retries", "0",
            "--external-anchor", "0.0",
        ])
        assert rc1 == 2
        assert not out_gz.exists()
        ckpt = out_gz.with_name(f"{out_gz.name}.ckpt.jsonl")
        assert ckpt.is_file()
        assert len([l for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]) == 8

        # Run 2: server recovers -> --resume requests ONLY the 4 missing items!
        fail_high["active"] = False
        srv.requests.clear()
        rc2 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_gz),
            "--count", "12",
            "--concurrency", "2",
            "--retries", "0",
            "--external-anchor", "0.20",
            "--resume",
        ])
        assert rc2 == 0
        assert len(srv.requests) == 4
        requested_ids = sorted(int(r["messages"][-1]["content"].split()[-1]) for r in srv.requests)
        assert requested_ids == [8, 9, 10, 11]
        assert out_gz.is_file()
        assert not ckpt.exists()
        recs = _read_jsonl_gz(out_gz)
        on_pol = [r for r in recs if r["source"] == "self_calib"]
        ext = [r for r in recs if r["source"] == "external_anchor"]
        assert len(on_pol) == 12
        assert len(ext) == 3  # round(12 * 0.20 / 0.80) = 3

        # Run 3: re-running --resume on completed output makes ZERO API requests (100% idempotent)
        srv.requests.clear()
        rc3 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_gz),
            "--count", "12",
            "--concurrency", "2",
            "--external-anchor", "0.20",
            "--resume",
        ])
        assert rc3 == 0
        assert len(srv.requests) == 0
        assert len(_read_jsonl_gz(out_gz)) == 15


def test_non_think_floor_warning_and_no_thinking_toggle(tmp_path: Path, capsys):
    """Warns cleanly when a target domain falls below 40% non-<think> share, and honors --no-thinking-toggle."""
    prompts_file = tmp_path / "p_nt.jsonl"
    prompts = [
        {"id": "c1", "category": "code", "sub_lang": "rust", "messages": [{"role": "user", "content": "Rust task"}]},
        {"id": "s1", "category": "structured", "messages": [{"role": "user", "content": "JSON task"}]},
        {"id": "m1", "category": "math", "messages": [{"role": "user", "content": "Math proof"}]},
    ]
    prompts_file.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")

    def _handler_think_heavy(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        txt = payload["messages"][-1]["content"]
        if "Rust" in txt:
            # ~1500 chars non-repeating reasoning vs 30 chars target code (~2% < 40% floor -> WARN!)
            long_thought = " ".join(
                f"Step {i}: analyze borrow-checker lifetime constraint L{i} and check slot invariant {i * 13}."
                for i in range(1, 20)
            )
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": long_thought,
                            "content": "fn main() { println!(\"ok\"); }",
                        },
                    }
                ]
            }
        if "Math" in txt:
            # Heavy thinking in math is expected (math is NOT in NON_THINK_FLOOR_DOMAINS -> no warning!)
            math_thought = " ".join(
                f"Step {i}: differentiate parameter alpha_{i} and simplify residue term R{i} = {i * 17}/{i + 2}."
                for i in range(1, 18)
            )
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": math_thought,
                            "content": "Answer: pi / 2.",
                        },
                    }
                ]
            }
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Format JSON.",
                        "content": '{"status":"ok","items":[1,2,3],"summary":"clean structured output payload"}',
                    },
                }
            ]
        }

    out1 = tmp_path / "warn_floor.jsonl.gz"
    rep1 = tmp_path / "warn_floor_report.json"
    with _MockOpenAIServer(_handler_think_heavy) as srv:
        rc = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "reasoner",
            "--prompts", str(prompts_file),
            "--out", str(out1),
            "--count", "3",
            "--thinking-mix", "on:50,off:50",
            "--external-anchor", "0.0",
            "--report-json", str(rep1),
        ])
        out_txt = capsys.readouterr().out
        assert rc == 0
        # on:50,off:50 must NOT send reasoning_effort
        assert all("reasoning_effort" not in r for r in srv.requests)
        assert "[WARN <40%]" in out_txt
        assert "domain 'code' non-<think> share" in out_txt

    rep = json.loads(rep1.read_text(encoding="utf-8"))
    assert rep["domains"]["code"]["below_floor"] is True
    assert rep["domains"]["structured"]["below_floor"] is False
    assert rep["domains"]["math"]["below_floor"] is False

    # --no-thinking-toggle must omit both chat_template_kwargs and reasoning_effort and label thinking_mode='native'
    out2 = tmp_path / "single_mode.jsonl.gz"
    with _MockOpenAIServer(_handler_think_heavy) as srv:
        rc2 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "plain-model",
            "--prompts", str(prompts_file),
            "--out", str(out2),
            "--count", "3",
            "--no-thinking-toggle",
            "--external-anchor", "0.0",
        ])
        assert rc2 == 0
        for req in srv.requests:
            assert "chat_template_kwargs" not in req
            assert "reasoning_effort" not in req
    recs2 = _read_jsonl_gz(out2)
    assert all(r["thinking_mode"] == "native" for r in recs2)


def test_cli_help_lists_self_calib(capsys):
    assert cli.main(["--help"]) == 0
    top_help = capsys.readouterr().out
    assert "fitq self-calib" in top_help
    assert cli.main(["self-calib", "--help"]) == 0
    sub_help = capsys.readouterr().out
    assert "--base-url" in sub_help
    assert "--thinking-mix" in sub_help
    assert "--external-anchor" in sub_help
    assert "--resume" in sub_help
    assert "--allow-partial" in sub_help

