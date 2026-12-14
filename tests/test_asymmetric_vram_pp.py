# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for Issue #5: asymmetric per-card ``--vram`` and Pipeline-Parallel (PP) stage planning."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from fitq import plan as fq_plan
from fitq import quantize as fq_quantize
from fitq.budget import memory as mem


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_header_model(model_dir: Path, *, n_layers: int = 32, hidden: int = 4096, inter: int = 11008, vocab: int = 32768) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": hidden // 32,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
    }
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([vocab, hidden], "BF16"),
        "model.norm.weight": ([hidden], "BF16"),
        "lm_head.weight": ([vocab, hidden], "BF16"),
    }
    kv_dim = (hidden // 32) * 8
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([kv_dim, hidden], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([kv_dim, hidden], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([inter, hidden], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([inter, hidden], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([hidden, inter], "BF16")
        tensors[p + "input_layernorm.weight"] = ([hidden], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([hidden], "BF16")
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_st_header(model_dir / "model.safetensors", tensors)
    return model_dir


def test_parse_vram_spec_scalar_and_asymmetric_lists():
    assert mem.parse_vram_spec("24GB") == [24.0]
    assert mem.parse_vram_spec("32G,24G") == [32.0, 24.0]
    assert mem.parse_vram_spec("96G,64G,64G,64G,64G") == [96.0, 64.0, 64.0, 64.0, 64.0]
    assert mem.parse_vram_spec("48GiB, 24GiB, 24GiB") == [48.0, 24.0, 24.0]
    assert not mem.is_asymmetric_vram([24.0])
    assert not mem.is_asymmetric_vram([64.0, 64.0])
    assert mem.is_asymmetric_vram([32.0, 24.0])
    with pytest.raises(ValueError, match="empty card entry"):
        mem.parse_vram_spec("32G,,24G")
    with pytest.raises(ValueError, match="> 0"):
        mem.parse_vram_spec("32G,0G")


def test_plan_pp_stages_minimax_heterogeneous_96_and_4x64():
    kv_spec = {"kv_bytes_per_token": {"bf16": 262144.0, "q8": 131072.0}, "state_gib_per_seq": 0.0}
    pp = mem.plan_pp_stages(
        vram_per_card=[96.0, 64.0, 64.0, 64.0, 64.0],
        n_layers=48,
        total_layer_weights_gib=240.0,
        embed_gib=0.8,
        lm_head_gib=1.2,
        drafter_gib=1.3,
        kv_spec=kv_spec,
        context_tokens=65536,
        users=4,
        kv_dtype="q8",
        reserve_gib=2.0,
    )
    assert pp["fits"] is True
    assert sum(pp["pp_layer_partition"]) == 48
    assert len(pp["pp_layer_partition"]) == 5
    # 96 GiB stage 0 must hold strictly more layers than each 64 GiB stage
    assert pp["pp_layer_partition"][0] > pp["pp_layer_partition"][1]
    # Final stage holds lm_head + drafter so it gets <= middle 64 GiB stages
    assert pp["pp_layer_partition"][-1] <= pp["pp_layer_partition"][1]
    assert pp["vllm_pp_layer_partition"] == ",".join(str(x) for x in pp["pp_layer_partition"])
    # Embed placed only on stage 0; head+drafter placed only on final stage
    assert pp["stages"][0]["embed_vision_gib"] == pytest.approx(0.8, abs=1e-4)
    assert all(st["embed_vision_gib"] == 0.0 for st in pp["stages"][1:])
    assert pp["stages"][-1]["head_drafter_gib"] == pytest.approx(2.5, abs=1e-4)
    assert all(st["head_drafter_gib"] == 0.0 for st in pp["stages"][:-1])
    # KV splits across stages proportionally by layer count (sums to total, never replicated P times)
    assert sum(st["kv_gib"] for st in pp["stages"]) == pytest.approx(pp["kv_gib_total"], abs=1e-3)


def test_fitq_plan_asymmetric_vram_32g_24g_and_refusal_controls(tmp_path: Path):
    mdir = _make_header_model(tmp_path / "m_7b", n_layers=32, hidden=4096, inter=11008, vocab=32768)

    # 1. Mixed 32G,24G auto-selects PP, infers cards=2, sets tp_safe=1, fits every stage, prints VLLM_PP_LAYER_PARTITION
    a_pp = fq_plan.parser().parse_args([
        "--model", str(mdir), "--vram", "32G,24G", "--context", "32k", "--quality", "standard", "--allow-lowbit",
    ])
    opts_pp = fq_plan.parse_targeting_options(a_pp)
    assert opts_pp["parallel"] == "pp"
    assert opts_pp["cards"] == 2
    assert opts_pp["tp_safe"] == 1
    assert opts_pp["vram_per_card"] == [32.0, 24.0]

    plan_pp = fq_plan.compute_plan(mdir, opts_pp)
    s = plan_pp["summary"]
    assert s["parallel"] == "pp"
    assert s["tp_safe"] == 1
    assert sum(s["pp_layer_partition"]) == 32
    assert s["pp_layer_partition"][0] > s["pp_layer_partition"][1]
    assert s["serving_vram"]["fits"] is True
    assert all(st["fits"] for st in s["pp_stages"])
    table = fq_plan.format_plan_table(plan_pp)
    assert "Pipeline-Parallel (PP) Stage Plan" in table
    assert f"VLLM_PP_LAYER_PARTITION={s['vllm_pp_layer_partition']}" in table

    # 2. 5-card heterogeneous 96G,64G,64G,64G,64G on larger 64-layer model
    mdir_big = _make_header_model(tmp_path / "m_big", n_layers=64, hidden=6144, inter=16384, vocab=32768)
    a_5 = fq_plan.parser().parse_args([
        "--model", str(mdir_big), "--vram", "96G,64G,64G,64G,64G", "--context", "64k",
        "--users", "4", "--kv-dtype", "q8", "--quality", "standard", "--allow-lowbit",
    ])
    p_5 = fq_plan.compute_plan(mdir_big, fq_plan.parse_targeting_options(a_5))
    assert p_5["summary"]["parallel"] == "pp"
    assert len(p_5["summary"]["pp_stages"]) == 5
    assert sum(p_5["summary"]["pp_layer_partition"]) == 64
    assert p_5["summary"]["pp_layer_partition"][0] > p_5["summary"]["pp_layer_partition"][1]
    assert p_5["summary"]["serving_vram"]["fits"] is True

    # 3. Scalar --vram remains 100% unchanged (parallel=tp, no pp_stages, universal multi-node cap=128)
    a_sc = fq_plan.parser().parse_args([
        "--model", str(mdir), "--vram", "24GB", "--cards", "2", "--context", "32k", "--quality", "standard",
    ])
    opts_sc = fq_plan.parse_targeting_options(a_sc)
    assert opts_sc["parallel"] == "tp"
    assert opts_sc["cards"] == 2
    assert opts_sc["rot_in_sharded_max"] == 128
    assert opts_sc["vram_per_card"] is None
    p_sc = fq_plan.compute_plan(mdir, opts_sc)
    assert "pp_stages" not in p_sc["summary"]
    assert "VLLM_PP_LAYER_PARTITION" not in fq_plan.format_plan_table(p_sc)

    # 4. Refusal controls: mismatched --cards and asymmetric --vram with --parallel tp MUST fail loudly
    a_bad_cards = fq_plan.parser().parse_args([
        "--model", str(mdir), "--vram", "32G,24G", "--cards", "3", "--context", "32k",
    ])
    with pytest.raises(fq_plan.PlanError, match="--cards 3 does not match 2"):
        fq_plan.parse_targeting_options(a_bad_cards)

    a_bad_tp = fq_plan.parser().parse_args([
        "--model", str(mdir), "--vram", "32G,24G", "--parallel", "tp", "--context", "32k",
    ])
    with pytest.raises(fq_plan.PlanError, match="requires --parallel pp"):
        fq_plan.parse_targeting_options(a_bad_tp)

    # Impossible PP budget fails loudly
    a_tiny = fq_plan.parser().parse_args([
        "--model", str(mdir), "--vram", "4G,4G", "--context", "32k", "--quality", "standard", "--allow-lowbit",
    ])
    with pytest.raises(fq_plan.PlanError, match="cannot fit"):
        fq_plan.compute_plan(mdir, fq_plan.parse_targeting_options(a_tiny))

    # 5. Cross-command parity: fitq quantize accepts comma-separated --vram identically via shared parser
    q_args = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--vram", "32G,24G", "--context", "32k",
        "--out", str(tmp_path / "out_q"), "--quality", "standard", "--allow-lowbit", "--dry-run",
    ])
    q_plan, q_map = fq_quantize._build_plan_with_automap(q_args)
    assert q_map == plan_pp["width_map"]
    assert q_plan["auto_width_map"]["predicted_bpw"] == plan_pp["summary"]["predicted_bpw"]
