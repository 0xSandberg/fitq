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
