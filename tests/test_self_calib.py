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


def _flatten_text(obj: dict[str, Any], *, include_system: bool = False) -> str:
    parts: list[str] = []
    if isinstance(obj.get("text"), str):
        parts.append(obj["text"])
    if isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            if isinstance(m, dict):
                if not include_system and m.get("role") == "system":
                    continue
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
    """Bundled 2,100-seed v4 bank satisfies exact 7-domain balance (300/domain incl. 90 multi-turn
    role:tool prefixes), 7 code langs (<=20%), 10 human langs, 100% native OpenAI tools schemas
    on agentic seeds, prefix balance, and 0 exact / 150-char overlap vs default_eval + default_calib
    (with planted controls)."""
    from fitq.text.schema import CANONICAL_V4_DOMAINS

    seeds = sc.load_prompt_seeds()
    assert len(seeds) == 2100
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids))

    gz_size = sc.DEFAULT_SEEDS_PATH.stat().st_size
    assert 1_000_000 <= gz_size <= 8_000_000, f"unexpected compressed seed bank size: {gz_size} bytes"

    # Every seed MUST end on a user or tool prompt prefix (zero trailing assistant answers)
    tool_multi = 0
    for s in seeds:
        assert len(s["messages"]) >= 1
        last_role = s["messages"][-1]["role"]
        if s["category"] == "agentic" and len(s["messages"]) > 1:
            assert last_role == "tool", f"multi-turn agentic seed {s['id']} ends on {last_role!r}"
            assert any(
                m["role"] == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) >= 1
                for m in s["messages"]
            ), f"multi-turn agentic seed {s['id']} missing assistant tool_calls"
            assert s["messages"][-1].get("tool_call_id") and s["messages"][-1].get("name")
            tool_multi += 1
        else:
            assert last_role == "user", f"seed {s['id']} ends on non-user turn {last_role!r}"
    assert tool_multi == 90, f"expected 90 multi-turn role:tool seeds, got {tool_multi}"

    cats = Counter(s["category"] for s in seeds)
    assert dict(cats) == {d: 300 for d in CANONICAL_V4_DOMAINS}

    # Code sub-language cap (<= 20% each across all 7 languages)
    code_langs = Counter(s.get("sub_lang") for s in seeds if s["category"] == "code")
    assert set(code_langs.keys()) == {"python", "cpp", "rust", "typescript", "go", "java", "sql_shell"}
    for lang, n in code_langs.items():
        assert n >= 30, f"code sub_lang {lang} too sparse: {n}"
        assert n / cats["code"] <= 0.20 + 1e-9, f"code sub_lang {lang} exceeds 20%: {n}/{cats['code']}"

    # Multilingual coverage across all 10 languages
    multi_langs = Counter(s.get("sub_lang") for s in seeds if s["category"] == "multilingual")
    assert set(multi_langs.keys()) == {"zh", "ja", "ko", "es", "fr", "de", "ru", "ar", "hi", "pt"}
    assert all(v >= 14 for v in multi_langs.values()), f"sparse multilingual counts: {multi_langs}"

    # Every agentic prompt carries genuine OpenAI function schemas (>=1 tool) and zero legacy <tools> XML
    agentic_seeds = [s for s in seeds if s["category"] == "agentic"]
    for s in agentic_seeds:
        tools = s.get("tools")
        assert isinstance(tools, list) and len(tools) >= 1
        for t in tools:
            assert t.get("type") == "function"
            fn = t.get("function")
            assert isinstance(fn, dict) and fn.get("name") and fn.get("description")
            params = fn.get("parameters")
            assert isinstance(params, dict) and params.get("type") == "object" and isinstance(params.get("properties"), dict)
        txt_low = _flatten_text(s).lower()
        assert "<tools>" not in txt_low and "<tool_call>" not in txt_low and "<tool_response>" not in txt_low

    # Raw file prefixes AND select_balanced_prompts at preset counts (300/600/1200) hit all domains & languages
    for n_pref in (100, 300, 600):
        pref = seeds[:n_pref]
        p_cats = Counter(s["category"] for s in pref)
        assert set(p_cats.keys()) == set(CANONICAL_V4_DOMAINS)
        assert len({s["sub_lang"] for s in pref if s["category"] == "code"}) == 7
        assert len({s["sub_lang"] for s in pref if s["category"] == "multilingual"}) == 10

    for preset_name, want_n in (("standard", 300), ("max", 600), ("moe", 1200)):
        sel = sc.select_balanced_prompts(seeds, want_n, seed=0)
        assert len(sel) == want_n
        sel_cats = Counter(s["category"] for s in sel)
        assert dict(sel_cats) == {
            "agentic": want_n * 20 // 100,
            "code": want_n * 16 // 100,
            "chat": want_n * 15 // 100,
            "multilingual": want_n * 14 // 100,
            "stem": want_n * 13 // 100,
            "long_context": want_n * 12 // 100,
            "structured": want_n * 10 // 100,
        }
        sel_code = Counter(s["sub_lang"] for s in sel if s["category"] == "code")
        assert len(sel_code) == 7 and (max(sel_code.values()) - min(sel_code.values())) <= 1
        sel_multi = Counter(s["sub_lang"] for s in sel if s["category"] == "multilingual")
        assert len(sel_multi) == 10
        if want_n <= 600:
            assert (max(sel_multi.values()) - min(sel_multi.values())) <= 1
        else:
            assert min(sel_multi.values()) >= 14

    # Leak-disjointness vs BOTH default_eval.jsonl.gz AND default_calib.jsonl.gz WITH planted-leak controls!
    eval_path = ingest.DEFAULT_EVAL_PATH
    calib_path = ingest.DEFAULT_CALIB_PATH
    assert eval_path.is_file() and calib_path.is_file()
    seed_texts = [_flatten_text(s) for s in seeds]
    seed_exact = {" ".join(t.lower().split()) for t in seed_texts}
    seed_sh150: set[str] = set()
    for t in seed_texts:
        seed_sh150.update(_shingles(t, k=150, step=25))

    def _count_overlaps(candidates: list[str]) -> tuple[int, int]:
        ex, sh = 0, 0
        for t in candidates:
            norm = " ".join(t.lower().split())
            if norm in seed_exact:
                ex += 1
            if _shingles(t, k=150, step=25) & seed_sh150:
                sh += 1
        return ex, sh

    eval_texts: list[str] = []
    with gzip.open(eval_path, "rt", encoding="utf-8") as f:
        for line in f:
            eval_texts.append(_flatten_text(json.loads(line)))
    assert len(eval_texts) == 1131
    ev_exact, ev_sh = _count_overlaps(eval_texts)
    assert ev_exact == 0 and ev_sh == 0, f"leak detected vs default_eval: exact={ev_exact}, sh150={ev_sh}"

    calib_texts: list[str] = []
    with gzip.open(calib_path, "rt", encoding="utf-8") as f:
        for line in f:
            calib_texts.append(_flatten_text(json.loads(line)))
    assert len(calib_texts) == 6956
    cal_exact, cal_sh = _count_overlaps(calib_texts)
    assert cal_exact == 0 and cal_sh == 0, f"leak detected vs default_calib: exact={cal_exact}, sh150={cal_sh}"

    # Planted-leak controls MUST trigger FAIL for both exact and 150-char shingle detection!
    probe_seed = next(t for t in seed_texts if len(" ".join(t.lower().split())) >= 220)
    planted_exact, planted_sh = _count_overlaps([seed_texts[0], "prefix noise " + probe_seed[:220] + " suffix"])
    assert planted_exact >= 1 and planted_sh >= 1
    # Also verify a real default_calib doc planted into seed_texts would be caught!
    probe_calib = next(t for t in calib_texts if len(" ".join(t.lower().split())) >= 220)
    probe_sh = _shingles(probe_calib, k=150, step=1)
    assert bool(_shingles("noise " + probe_calib[:220] + " tail", k=150, step=25) & probe_sh)


def test_presets_default_and_preset_count_conflict_red(tmp_path: Path, capsys):
    """--preset max|standard|moe maps to 600|300|1200 (default max=600), and combining --preset + --count refuses."""
    assert sc.resolve_prompt_count() == (600, "max")
    assert sc.resolve_prompt_count(preset="standard") == (300, "standard")
    assert sc.resolve_prompt_count(preset="max") == (600, "max")
    assert sc.resolve_prompt_count(preset="moe") == (1200, "moe")
    assert sc.resolve_prompt_count(count=42) == (42, None)

    with pytest.raises(sc.SelfCalibError, match="cannot combine --preset"):
        sc.resolve_prompt_count(preset="max", count=100)
    with pytest.raises(sc.SelfCalibError, match="unknown --preset"):
        sc.resolve_prompt_count(preset="ultra")

    # CLI must refuse --preset + --count with exit code 2 and clear stderr message
    rc_conflict = cli.main([
        "self-calib",
        "--base-url", "http://127.0.0.1:9/v1",
        "--model", "m",
        "--out", str(tmp_path / "nope.jsonl.gz"),
        "--preset", "max",
        "--count", "100",
    ])
    err = capsys.readouterr().err
    assert rc_conflict == 2
    assert "cannot combine --preset" in err

    # CLI with omitted --preset/--count defaults to preset='max' & requested_count=600;
    # explicit --preset standard records preset='standard' & requested_count=300.
    prompts_file = tmp_path / "p4.jsonl"
    prompts_file.write_text(
        "\n".join(
            json.dumps({"id": f"pr_{i}", "category": "chat", "messages": [{"role": "user", "content": f"Question {i}"}]})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    def _ok_handler(_payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        return 200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Clean complete reply."}}]}

    rep_def_p = tmp_path / "preset_def_rep.json"
    rep_p = tmp_path / "preset_rep.json"
    with _MockOpenAIServer(_ok_handler) as srv:
        rc_def = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(tmp_path / "preset_def_out.jsonl.gz"),
            "--external-anchor", "0.0",
            "--report-json", str(rep_def_p),
        ])
        assert rc_def == 0
        rc_ok = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(tmp_path / "preset_out.jsonl.gz"),
            "--preset", "standard",
            "--external-anchor", "0.0",
            "--report-json", str(rep_p),
        ])
        assert rc_ok == 0
    rep_def = json.loads(rep_def_p.read_text(encoding="utf-8"))
    assert rep_def["preset"] == "max"
    assert rep_def["requested_count"] == 600
    assert rep_def["accepted"] == 4
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["preset"] == "standard"
    assert rep["requested_count"] == 300
    assert rep["accepted"] == 4


def test_thinking_mix_parsing_and_request_kwargs():
    assert sc.DEFAULT_THINKING_MIX == "10,15,25,50"
    mix_default = sc.parse_thinking_mix(sc.DEFAULT_THINKING_MIX)
    assert mix_default == pytest.approx({"max": 0.10, "med": 0.15, "low": 0.25, "off": 0.50})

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
        assert any(r.get("reasoning_effort") in ("high", "medium", "low") for r in srv.requests)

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
    tool_recs = [r for r in on_policy if r["category"] == "agentic"]
    assert len(tool_recs) == 4
    for tr in tool_recs:
        assert tr["finish_reason"] == "tool_calls"
        assert isinstance(tr.get("tools"), list) and len(tr["tools"]) >= 1
        asst = tr["messages"][-1]
        assert asst["role"] == "assistant"
        assert isinstance(asst.get("tool_calls"), list) and len(asst["tool_calls"]) == 1

    code_recs = [r for r in on_policy if r["category"] == "code"]
    assert len(code_recs) == 3 and all(r.get("sub_lang") for r in code_recs)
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
    from fitq.text.schema import CANONICAL_V4_DOMAINS

    tok = _IngestToolsTok()
    ing_out = tmp_path / "ingested_calib"
    ing_res = ingest.ingest_calibration_text(
        [str(out_gz)],
        tmp_path,
        ing_out,
        rows=14,
        seq_len=64,
        domain_weights=ingest.DEFAULT_CALIB_DOMAIN_WEIGHTS,
        tokenizer=tok,
    )
    man = ing_res["manifest"]
    assert man["rows"] == 14
    assert set(man["categories"].keys()) == set(CANONICAL_V4_DOMAINS)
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
    assert sc.DEFAULT_MAX_TOKENS == 16384
    assert cli.main(["--help"]) == 0
    top_help = capsys.readouterr().out
    assert "fitq self-calib" in top_help
    assert cli.main(["self-calib", "--help"]) == 0
    sub_help = capsys.readouterr().out
    assert "--base-url" in sub_help
    assert "--preset" in sub_help
    assert "--thinking-mix" in sub_help
    assert "--external-anchor" in sub_help
    assert "--resume" in sub_help
    assert "--allow-partial" in sub_help
    assert "UNQUANTIZED" in sub_help


def test_bundled_corpora_no_secret_patterns():
    """Bundled text corpora must contain zero API keys, tokens, or private keys."""
    import re
    text_dir = Path(sc.__file__).resolve().parent
    pats = (
        re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
        re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    )
    checked = 0
    for name in ("default_calib.jsonl.gz", "default_eval.jsonl.gz", "self_calib_seeds.jsonl.gz"):
        p = text_dir / name
        assert p.is_file(), f"missing bundled corpus {p}"
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                for pat in pats:
                    assert pat.search(line) is None, f"secret pattern {pat.pattern!r} matched {name}:{lineno}"
        checked += 1
    assert checked == 3


def test_multiturn_tool_seeds_preserve_fields_end_to_end_and_planted_control(tmp_path: Path):
    """load_prompt_seeds() preserves assistant tool_calls (OpenAI JSON-string arguments), tool_call_id, name,
    and tools across 3-turn and 5-turn role:tool prefixes, forwards them intact to /v1/chat/completions,
    and ingests them cleanly (with planted-fault RED control proving stripping fails)."""
    all_seeds = sc.load_prompt_seeds()
    mt_seeds = [s for s in all_seeds if s["category"] == "agentic" and len(s["messages"]) > 1]
    assert len(mt_seeds) == 90

    def _check_mt_invariants(recs: list[dict[str, Any]]) -> None:
        assert len(recs) > 0
        for rec in recs:
            assert isinstance(rec.get("tools"), list) and len(rec["tools"]) >= 1
            msgs = rec["messages"]
            asst_tc = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
            tool_obs = [m for m in msgs if m["role"] == "tool"]
            assert len(asst_tc) >= 1, f"{rec['id']}: missing assistant tool_calls"
            assert len(tool_obs) >= 1, f"{rec['id']}: missing role:tool observations"
            seen_call_ids: set[str] = set()
            for am in asst_tc:
                for tc in am["tool_calls"]:
                    assert isinstance(tc["function"]["arguments"], str)
                    json.loads(tc["function"]["arguments"])
                    seen_call_ids.add(tc["id"])
            for tm in tool_obs:
                assert tm.get("tool_call_id") in seen_call_ids, f"{rec['id']}: missing/mismatched tool_call_id"
                assert isinstance(tm.get("name"), str) and tm["name"].strip(), f"{rec['id']}: missing tool name"

    # 1. All 96 bundled multi-turn tool seeds satisfy every invariant!
    _check_mt_invariants(mt_seeds)
    has_3turn = any(len(s["messages"]) == 3 for s in mt_seeds)
    has_5turn = any(len(s["messages"]) == 5 for s in mt_seeds)
    assert has_3turn and has_5turn

    # 2. Custom seed with dict function.arguments is serialized to OpenAI JSON-string cleanly
    custom_p = tmp_path / "mt_dict_args.jsonl"
    sample_5t = next(s for s in mt_seeds if len(s["messages"]) == 5)
    sample_3t = next(s for s in mt_seeds if len(s["messages"]) == 3)
    dict_arg_rec = json.loads(json.dumps(sample_3t))
    dict_arg_rec["id"] = "custom_dict_args"
    dict_arg_rec["messages"][1]["tool_calls"][0]["function"]["arguments"] = {"sku": "SKU-1", "qty": 3}
    custom_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (sample_3t, sample_5t, dict_arg_rec)) + "\n",
        encoding="utf-8",
    )
    loaded_custom = sc.load_prompt_seeds(custom_p)
    _check_mt_invariants(loaded_custom)
    assert loaded_custom[2]["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"sku": "SKU-1", "qty": 3}'

    # 3. End-to-end HTTP forwarding through run_self_calib -> fitq.text.ingest preserves all turns & metadata
    seen_payloads: list[dict[str, Any]] = []

    def _mt_handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        seen_payloads.append(payload)
        msgs = payload["messages"]
        assert msgs[-1]["role"] == "tool"
        assert msgs[-1].get("tool_call_id") and msgs[-1].get("name")
        assert any(m["role"] == "assistant" and m.get("tool_calls") for m in msgs)
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Based on the tool results above, here is the verified summary and next action.",
                    },
                }
            ]
        }

    out_gz = tmp_path / "mt_out.jsonl.gz"
    with _MockOpenAIServer(_mt_handler) as srv:
        summ = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-bf16",
            out_path=out_gz,
            prompts_path=custom_p,
            count=3,
            concurrency=2,
            external_anchor=0.0,
            no_thinking_toggle=True,
        )
    assert summ["accepted"] == 3 and summ["wrote_output"] is True
    assert len(seen_payloads) == 3

    written = _read_jsonl_gz(out_gz)
    assert len(written) == 3
    for wrec in written:
        assert wrec["messages"][-1]["role"] == "assistant"
        assert any(m["role"] == "tool" and m.get("tool_call_id") and m.get("name") for m in wrec["messages"])
        assert any(m["role"] == "assistant" and m.get("tool_calls") for m in wrec["messages"][:-1])

    # Feed into fitq.text.ingest with strict chat-template renderer
    tok = _IngestToolsTok()
    ing = ingest.ingest_calibration_text(
        [str(out_gz)],
        tmp_path,
        tmp_path / "mt_ingested",
        rows=3,
        seq_len=64,
        tokenizer=tok,
    )
    assert ing["manifest"]["rows"] == 3
    assert tok.tools_rendered >= 3

    # 4. Planted-fault RED control: stripping tool_calls / tool_call_id / name MUST fail invariants!
    def _legacy_strip_loader(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        broken = []
        for r in recs:
            msgs_b = [
                {"role": m["role"], "content": m["content"]}
                for m in r["messages"]
                if str(m.get("content", "")).strip()
            ]
            broken.append({**r, "messages": msgs_b})
        return broken

    with pytest.raises(AssertionError, match="missing assistant tool_calls"):
        _check_mt_invariants(_legacy_strip_loader([sample_5t]))

    # Stripping only tool_call_id / name on role:tool also trips RED
    stripped_meta = json.loads(json.dumps(sample_5t))
    for m in stripped_meta["messages"]:
        if m["role"] == "tool":
            m.pop("tool_call_id", None)
            m.pop("name", None)
    with pytest.raises(AssertionError, match="tool_call_id"):
        _check_mt_invariants([stripped_meta])



