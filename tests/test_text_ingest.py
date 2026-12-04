# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for public dataset and JSONL text ingestion schemas."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fitq.text import ingest


class _ChatTemplateTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        assert add_generation_prompt is False
        return "|".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs)


class _PlainTok:
    """Tokenizer without apply_chat_template (exercises fallback rendering)."""


def test_render_record_text_all_public_schemas_with_chat_template():
    tok = _ChatTemplateTok()

    # Plain text / content / raw completion / standalone code
    assert ingest._render_record_text({"text": "hello world"}, tok) == "hello world"
    assert ingest._render_record_text({"content": "body text"}, tok) == "body text"
    assert ingest._render_record_text({"prompt": "def f():\n", "completion": "    return 1"}, tok) == "def f():\n    return 1"
    assert ingest._render_record_text({"code": "print(42)"}, tok) == "print(42)"

    # Chat messages
    assert (
        ingest._render_record_text(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
            tok,
        )
        == "<user>hi</user>|<assistant>hello</assistant>"
    )

    # ShareGPT conversations (from/value role normalization)
    assert (
        ingest._render_record_text(
            {
                "conversations": [
                    {"from": "system", "value": "Be brief."},
                    {"from": "human", "value": "2+2?"},
                    {"from": "gpt", "value": "4"},
                    {"from": "observation", "value": "ok"},
                ]
            },
            tok,
        )
        == "<system>Be brief.</system>|<user>2+2?</user>|<assistant>4</assistant>|<tool>ok</tool>"
    )

    # Alpaca instruction (+ optional input) + output
    assert (
        ingest._render_record_text(
            {"instruction": "Summarize", "input": "A long doc.", "output": "Short."},
            tok,
        )
        == "<user>Summarize\n\nA long doc.</user>|<assistant>Short.</assistant>"
    )
    assert (
        ingest._render_record_text({"instruction": "Say hi", "input": "", "output": "Hi!"}, tok)
        == "<user>Say hi</user>|<assistant>Hi!</assistant>"
    )

    # GSM8K / QA / MATH / MBPP pairs
    assert (
        ingest._render_record_text({"question": "1+1?", "answer": "2"}, tok)
        == "<user>1+1?</user>|<assistant>2</assistant>"
    )
    assert (
        ingest._render_record_text({"problem": "Solve x=1", "solution": "x=1"}, tok)
        == "<user>Solve x=1</user>|<assistant>x=1</assistant>"
    )
    assert (
        ingest._render_record_text({"prompt": "Write add(a,b)", "code": "def add(a,b): return a+b"}, tok)
        == "<user>Write add(a,b)</user>|<assistant>def add(a,b): return a+b</assistant>"
    )
    assert (
        ingest._render_record_text({"prompt": "Hello?", "response": "World!"}, tok)
        == "<user>Hello?</user>|<assistant>World!</assistant>"
    )


def test_render_record_text_fallback_and_empty_rejection():
    tok = _PlainTok()

    # Fallback rendering without chat template
    assert (
        ingest._render_record_text({"question": "What is 3*3?", "answer": "9"}, tok)
        == "user: What is 3*3?\nassistant: 9"
    )
    assert (
        ingest._render_record_text(
            {"conversations": [{"from": "human", "value": "ping"}, {"from": "model", "value": "pong"}]},
            tok,
        )
        == "user: ping\nassistant: pong"
    )

    # Blank text field falls through to chat messages
    assert (
        ingest._render_record_text(
            {"text": "   ", "question": "q", "answer": "a"},
            tok,
        )
        == "user: q\nassistant: a"
    )

    # Incomplete or unknown schemas return empty string cleanly
    assert ingest._render_record_text({}, tok) == ""
    assert ingest._render_record_text({"question": "only question", "answer": "   "}, tok) == ""
    assert ingest._render_record_text({"instruction": "only instr"}, tok) == ""
    assert ingest._render_record_text({"foo": "bar"}, tok) == ""


def test_read_jsonl_and_hf_domain_specs(tmp_path: Path):
    p = tmp_path / "mixed.jsonl"
    rows = [
        {"question": "2+2?", "answer": "4", "category": "math"},
        {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]},
        {"foo": "ignored"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    docs = ingest._read_jsonl_file(p, "general", _ChatTemplateTok())
    assert docs == [
        ("math", "<user>2+2?</user>|<assistant>4</assistant>"),
        ("general", "<user>hi</user>|<assistant>yo</assistant>"),
    ]

    specs = ingest.parse_text_specs([
        "prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:test",
        "chat=hf:HuggingFaceH4/ultrachat_200k::test_sft",
    ])
    assert specs == [
        ("prose", "hf:Salesforce/wikitext:wikitext-2-raw-v1:test"),
        ("chat", "hf:HuggingFaceH4/ultrachat_200k::test_sft"),
    ]
    assert all(ingest.is_hf_dataset_spec(src) for _, src in specs)
    assert not ingest.is_hf_dataset_spec("data/heldout.jsonl")


class _AsciiTok:
    eos_token_id = 2
    vocab_size = 256

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 200) for c in s]


def test_ingest_prefer_unbroken_and_no_stitch_guard(tmp_path: Path):
    import torch

    tok = _AsciiTok()
    # Mix of 4 long single-char docs (each 40 tokens >= seq_len=32) and 4 short docs (each 10 tokens < 32)
    mixed_p = tmp_path / "mixed_len.jsonl"
    records = [
        {"text": "A" * 40},
        {"text": "B" * 40},
        {"text": "C" * 40},
        {"text": "D" * 40},
        {"text": "w" * 10},
        {"text": "x" * 10},
        {"text": "y" * 10},
        {"text": "z" * 10},
    ]
    mixed_p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # 1. prefer_unbroken=True (default): all 4 rows must be pure single-document unbroken rows (zero EOS stitching!)
    out_unb = tmp_path / "out_unbroken"
    res = ingest.ingest_calibration_text(
        [str(mixed_p)],
        tmp_path,
        out_unb,
        rows=4,
        seq_len=32,
        tokenizer=tok,
        prefer_unbroken=True,
        no_stitch=False,
    )
    ids = torch.load(Path(res["dir"]) / "tokens.pt", weights_only=True)
    assert ids.shape == (4, 32)
    assert res["manifest"]["prefer_unbroken"] is True
    assert res["manifest"]["no_stitch"] is False
    for r in range(4):
        uniq = set(ids[r].tolist())
        assert tok.eos_token_id not in uniq, f"row {r} stitched across EOS boundary: {uniq}"
        assert len(uniq) == 1, f"row {r} mixed tokens from multiple documents: {uniq}"

    # 2. no_stitch=True on short-only corpus MUST refuse (never silently concatenate unrelated short docs!)
    short_p = tmp_path / "short_only.jsonl"
    short_p.write_text(
        "\n".join(json.dumps({"text": ch * 12}) for ch in "abcdefgh") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ingest.IngestError, match="no_stitch=True"):
        ingest.ingest_calibration_text(
            [str(short_p)],
            tmp_path,
            tmp_path / "out_nostitch_fail",
            rows=2,
            seq_len=32,
            tokenizer=tok,
            no_stitch=True,
        )

    # 3. prefer_unbroken=True with no_stitch=False still falls back to stitching when all docs < seq_len
    res_fb = ingest.ingest_calibration_text(
        [str(short_p)],
        tmp_path,
        tmp_path / "out_fallback",
        rows=2,
        seq_len=32,
        tokenizer=tok,
        prefer_unbroken=True,
        no_stitch=False,
    )
    ids_fb = torch.load(Path(res_fb["dir"]) / "tokens.pt", weights_only=True)
    assert ids_fb.shape == (2, 32)
    assert tok.eos_token_id in ids_fb.tolist()[0]


class _ThinkingAwareTok:
    """Stub tokenizer simulating a thinking-capable chat_template with an enable_thinking switch."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        msgs,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        self.calls.append(
            {
                "roles": [m["role"] for m in msgs],
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
            }
        )
        parts = []
        if enable_thinking and (not msgs or msgs[0]["role"] != "system"):
            parts.append("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        for m in msgs:
            role = m["role"]
            content = m["content"]
            if role == "assistant":
                rc = m.get("reasoning_content", "")
                if rc:
                    parts.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)


def test_chat_template_enable_thinking_matches_reasoning_presence():
    tok = _ThinkingAwareTok()

    # 1. Non-reasoning messages MUST pass enable_thinking=False (no high-effort reasoning system prompt injected!)
    plain_chat = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
    }
    rendered_plain = ingest._render_record_text(plain_chat, tok)
    assert tok.calls[-1]["enable_thinking"] is False
    assert "Reasoning effort" not in rendered_plain
    assert rendered_plain.count("<|im_start|>system") == 0

    # 2. Record with reasoning_content MUST preserve reasoning_content and keep enable_thinking=True
    rc_chat = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "reasoning_content": "Two plus two equals four.", "content": "4"},
        ]
    }
    rendered_rc = ingest._render_record_text(rc_chat, tok)
    assert tok.calls[-1]["enable_thinking"] is True
    assert "Reasoning effort" in rendered_rc
    assert "Two plus two equals four." in rendered_rc

    # 3. Record with inline <think> tag MUST keep enable_thinking=True
    tag_chat = {
        "messages": [
            {"role": "user", "content": "What is 3+3?"},
            {"role": "assistant", "content": "<think>3+3=6</think>6"},
        ]
    }
    rendered_tag = ingest._render_record_text(tag_chat, tok)
    assert tok.calls[-1]["enable_thinking"] is True
    assert "<think>3+3=6</think>6" in rendered_tag

    # 4. Duplicate leading system messages are merged cleanly into a single system turn
    dup_sys = {
        "messages": [
            {"role": "system", "content": "Rule A."},
            {"role": "system", "content": "Rule B."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    }
    rendered_sys = ingest._render_record_text(dup_sys, tok)
    assert tok.calls[-1]["enable_thinking"] is False
    assert tok.calls[-1]["roles"] == ["system", "user", "assistant"]
    assert rendered_sys.count("<|im_start|>system") == 1
    assert "Rule A.\n\nRule B." in rendered_sys


def test_user_defined_txt_jsonl_tool_calls_diversity_and_sensitivity_priority(tmp_path: Path, capsys):
    """User-supplied .txt, tool-call JSONL, mixed-length docs, and quantize --no-stitch all avoid stitching & drop bugs."""
    import torch
    from fitq import quantize
    from fitq.budget import auto_sensitivity

    tok = _AsciiTok()

    # 1. User .txt with many paragraph breaks (\n\n): MUST stay continuous & unbroken (no paragraph shattering/shuffling!)
    txt_p = tmp_path / "book.txt"
    paras = [f"{chr(65 + i) * 18}" for i in range(12)]  # 12 paragraphs separated by \n\n (total > 230 chars)
    txt_p.write_text("\n\n".join(paras), encoding="utf-8")
    res_txt = ingest.ingest_calibration_text(
        [str(txt_p)],
        tmp_path,
        tmp_path / "out_txt",
        rows=4,
        seq_len=32,
        tokenizer=tok,
        no_stitch=True,
    )
    man_txt = res_txt["manifest"]
    assert man_txt["rows"] == 4
    assert man_txt["unbroken_rows"] == 4
    assert man_txt["stitched_rows"] == 0
    assert man_txt["base_unbroken_rows"] == 4
    assert man_txt["base_stitched_rows"] == 0
    assert man_txt["row_is_unbroken"] == [True, True, True, True]
    ids_txt = torch.load(Path(res_txt["dir"]) / "tokens.pt", weights_only=True)
    assert tok.eos_token_id not in set(ids_txt.flatten().tolist())

    # 2. Document-diverse unbroken packing: 1 giant doc + 3 normal docs with rows=4 -> ALL 4 distinct docs represented!
    div_p = tmp_path / "diverse.jsonl"
    div_records = [
        {"text": "G" * 200},  # 6 windows of 32
        {"text": "X" * 40},
        {"text": "Y" * 40},
        {"text": "Z" * 40},
    ]
    div_p.write_text("\n".join(json.dumps(r) for r in div_records) + "\n", encoding="utf-8")
    res_div = ingest.ingest_calibration_text(
        [str(div_p)],
        tmp_path,
        tmp_path / "out_div",
        rows=4,
        seq_len=32,
        tokenizer=tok,
        no_stitch=True,
    )
    ids_div = torch.load(Path(res_div["dir"]) / "tokens.pt", weights_only=True)
    row_tok_sets = [set(ids_div[r].tolist()) for r in range(4)]
    assert all(len(s) == 1 for s in row_tok_sets)
    represented = {next(iter(s)) for s in row_tok_sets}
    assert represented == {10 + (ord(c) % 200) for c in "GXYZ"}

    # 3. User JSONL with tool_calls (empty assistant content), thinking alias, and both text + messages fields
    tc_rec = {
        "text": "preview text that must not shadow structured messages",
        "messages": [
            {"role": "user", "content": "Check Sydney weather"},
            {
                "role": "assistant",
                "content": "",
                "thinking": "Need to call get_weather.",
                "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Sydney"}'}}],
            },
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1", "content": "22C sunny"},
            {"role": "assistant", "content": "It is 22C and sunny in Sydney."},
        ],
    }
    msgs_out, plain_out = ingest._extract_record_chat_or_text(tc_rec)
    assert plain_out == ""
    assert msgs_out is not None and len(msgs_out) == 4
    assert msgs_out[1]["role"] == "assistant"
    assert msgs_out[1]["reasoning_content"] == "Need to call get_weather."
    assert msgs_out[1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert msgs_out[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Sydney"}
    assert msgs_out[2]["name"] == "get_weather"
    assert msgs_out[2]["tool_call_id"] == "call_1"
    assert ingest._has_reasoning_trace(msgs_out) is True
    assert ingest._has_reasoning_trace([{"role": "assistant", "content": "<|begin_of_thought|>step 1<|end_of_thought|>42"}]) is True
    # Fallback plain tokenizer still preserves tool_calls JSON instead of blank assistant turn
    rendered_fb = ingest._render_record_text(tc_rec, _PlainTok())
    assert "get_weather" in rendered_fb
    assert "Need to call get_weather." in rendered_fb

    # 4. auto_sensitivity prioritizes unbroken rows ahead of stitched rows within each domain
    chosen = auto_sensitivity._stratified_row_indices(
        ["chat", "chat", "code", "code"],
        max_rows=2,
        is_unbroken=[False, True, False, True],
    )
    assert chosen == [1, 3]

    # 5. quantize _run_ingest_stage warns on stderr when user text forces stitching, and refuses under --no-stitch
    short_p = tmp_path / "short_user.jsonl"
    short_p.write_text("\n".join(json.dumps({"text": ch * 12}) for ch in "abcdefgh") + "\n", encoding="utf-8")
    stage_warn = {
        "config": {
            "specs": [str(short_p)],
            "model": str(tmp_path),
            "out": str(tmp_path / "q_warn_out"),
            "rows": 2,
            "extra_coverage_rows": 0,
            "seq_len": 32,
            "domain_weights": None,
            "no_stitch": False,
            "trust_remote_code": False,
        }
    }
    # Monkeypatch _load_tokenizer cleanly by passing tokenizer via direct call check + stage check via stub
    orig_load = ingest._load_tokenizer
    ingest._load_tokenizer = lambda *a, **kw: tok  # type: ignore[assignment]
    try:
        rc_w = quantize._run_ingest_stage(stage_warn)
        err_w = capsys.readouterr().err
        assert rc_w == 0
        assert "WARNING:" in err_w and "stitched" in err_w

        stage_refuse = {"config": {**stage_warn["config"], "out": str(tmp_path / "q_ref_out"), "no_stitch": True}}
        rc_r = quantize._run_ingest_stage(stage_refuse)
        err_r = capsys.readouterr().err
        assert rc_r == 2
        assert "no_stitch=True" in err_r
    finally:
        ingest._load_tokenizer = orig_load  # type: ignore[assignment]
