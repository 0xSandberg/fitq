# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests & planted-fault controls for ``fitq eval`` (fitq/eval.py)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch


def test_compute_logit_metrics_identity_perturbation_and_faults():
    from fitq.eval import EvalError, compute_logit_metrics

    torch.manual_seed(0)
    T, V = 64, 128
    orig = torch.randn(T, V, dtype=torch.float32) * 3.0
    targets = torch.randint(0, V, (T,), dtype=torch.long)

    # 1. Exact identity: KL=0, top1=100%, top5=100%, hc_flips=0, identical NLL
    m0 = compute_logit_metrics(orig, orig.clone(), targets)
    assert m0["n_tokens"] == T
    assert float(m0["kl_per_token"].mean()) == pytest.approx(0.0, abs=1e-6)
    assert m0["top1_hits"] == T
    assert m0["top5_hits"] == T
    assert m0["hc_flips"] == 0
    assert m0["nll_quant_sum"] == pytest.approx(m0["nll_orig_sum"], rel=1e-6)

    # 2. Controlled perturbation: positive KL, detectable top-1 & HC flips
    confident = torch.full((16, V), -10.0, dtype=torch.float32)
    confident[:, 7] = 10.0  # p(7) > 0.9999
    flipped = confident.clone()
    flipped[:4, 7] = -10.0
    flipped[:4, 9] = 10.0  # 4 of 16 high-confidence tokens flipped
    m1 = compute_logit_metrics(confident, flipped, torch.full((16,), 7, dtype=torch.long))
    assert m1["hc_total"] == 16
    assert m1["hc_flips"] == 4
    assert m1["top1_hits"] == 12
    assert float(m1["kl_per_token"].mean()) > 1.0

    # 3. Planted faults MUST go red
    bad_nan = orig.clone()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(EvalError, match="Non-finite"):
        compute_logit_metrics(orig, bad_nan, targets)

    bad_inf = orig.clone()
    bad_inf[3, 5] = float("inf")
    with pytest.raises(EvalError, match="Non-finite"):
        compute_logit_metrics(bad_inf, orig, targets)

    with pytest.raises(EvalError, match="shape mismatch"):
        compute_logit_metrics(orig, orig[:, :64], targets)


def _write_tiny_qwen3_ckpt(model_dir: Path, *, seed: int = 42) -> tuple[dict[str, torch.Tensor], dict]:
    """Create a tiny valid Qwen3 safetensors checkpoint on disk for CPU unit testing."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(model_dir)
    (model_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(model_dir / "model.safetensors"))
    return sd, json.loads((model_dir / "config.json").read_text())


def _write_fitq_from_sd(
    out_dir: Path,
    model_dir: Path,
    sd: dict[str, torch.Tensor],
    *,
    quantize_linears: bool,
    corrupt_noise: float = 0.0,
) -> Path:
    """Write a valid FITQ 1.0 container (exact or plain8-quantized linears) for eval tests."""
    from fitq.format.container import copy_source_files, source_files_meta, write as write_fitq
    from fitq.format.records import ExactTensor, Plain8Tensor

    records = []
    for name, w in sorted(sd.items()):
        is_lin = name.startswith("model.layers.") and name.endswith(".weight") and w.dim() == 2
        if is_lin and quantize_linears:
            t = w.float()
            if corrupt_noise > 0.0:
                g = torch.Generator().manual_seed(123)
                t = t + corrupt_noise * torch.randn(t.shape, generator=g)
            s_row = (t.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16)
            q = torch.round(t / s_row.float().unsqueeze(-1)).clamp(-128, 127)
            u8 = (q.to(torch.int32) + 128).to(torch.uint8)
            layer_idx = int(name.split(".")[2])
            records.append(
                Plain8Tensor(
                    name=name,
                    layer=layer_idx,
                    shape=tuple(w.shape),
                    u8=u8,
                    s_row=s_row,
                    sign_in=None,
                    rot_in=1,
                    out_neg=None,
                    rot_out=1,
                )
            )
        else:
            records.append(ExactTensor(name=name, tensor=w.to(torch.float32)))

    out_dir.mkdir(parents=True, exist_ok=True)
    sf = source_files_meta(model_dir)
    copy_source_files(model_dir, out_dir, sf)
    meta = {
        "snapshot": "1.0",
        "partial": None,
        "source_files": sf,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "source": {"model_type": "qwen3"},
    }
    fitq_path = out_dir / "model.fitq"
    write_fitq(fitq_path, records, meta)
    return fitq_path


def test_eval_end_to_end_exact_quantized_fault_and_overlap(tmp_path: Path):
    from fitq.eval import evaluate_checkpoint, format_eval_report

    orig_dir = tmp_path / "tiny_qwen3"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir)

    # Held-out token tensor [4, 32]
    torch.manual_seed(7)
    ids = torch.randint(0, 256, (4, 32), dtype=torch.int64)
    tok_path = tmp_path / "heldout.pt"
    torch.save(ids, tok_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    # 1. Exact copy in FITQ -> KL == 0.0, top1 == 100%, ppl identical
    q_exact = tmp_path / "fitq_exact"
    _write_fitq_from_sd(q_exact, orig_dir, sd, quantize_linears=False)
    rep_exact = evaluate_checkpoint(
        orig_dir, q_exact, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_exact["format"] == "fitq-eval/1"
    assert rep_exact["tokens_evaluated"] == 4 * 31
    assert rep_exact["metrics"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert rep_exact["metrics"]["top1_match"] == pytest.approx(1.0)
    assert rep_exact["metrics"]["ppl_quant"] == pytest.approx(rep_exact["metrics"]["ppl_orig"], rel=1e-5)
    assert rep_exact["in_sample_warning"] is False

    # 2. Clean plain8 quantized FITQ -> small finite positive KL, high top-1, tensors_applied > 0
    q_p8 = tmp_path / "fitq_plain8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True, corrupt_noise=0.0)
    rep_p8 = evaluate_checkpoint(
        orig_dir, q_p8, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_p8["tensors_applied"] > 0
    assert 0.0 < rep_p8["metrics"]["kl_mean"] < 0.05
    assert rep_p8["metrics"]["top1_match"] > 0.80
    assert math.isfinite(rep_p8["metrics"]["ppl_quant"])
    txt = format_eval_report(rep_p8)
    assert "FITQ Held-Out Evaluation Report" in txt

    # 3. Planted fault control: corrupted weights -> large KL and collapsed top-1
    q_bad = tmp_path / "fitq_corrupt"
    _write_fitq_from_sd(q_bad, orig_dir, sd, quantize_linears=True, corrupt_noise=0.5)
    rep_bad = evaluate_checkpoint(
        orig_dir, q_bad, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_bad["metrics"]["kl_mean"] > rep_p8["metrics"]["kl_mean"] * 10.0
    assert rep_bad["metrics"]["top1_match"] < 0.50

    # 4. In-sample overlap warning fires when fitq_stats.json records the same text SHA-256
    (q_p8 / "fitq_stats.json").write_text(
        json.dumps({"signature_inputs": {"text": {"sha256": tok_sha}}}), encoding="utf-8"
    )
    rep_overlap = evaluate_checkpoint(
        orig_dir, q_p8, [str(tok_path)], rows=4, seq_len=32, batch_size=2, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_overlap["in_sample_warning"] is True


def test_cli_eval_help_and_dispatch():
    from fitq.cli import main

    assert main(["--help"]) == 0
    assert main(["eval", "--help"]) == 0


def test_eval_by_domain_row_spread_and_position_buckets(tmp_path: Path):
    """Per-domain breakdown, row KL spread, auto batch capping, and long-context position buckets."""
    from fitq.eval import _effective_batch_size, _position_buckets, evaluate_checkpoint, format_eval_report

    # 1. Auto batch size caps tokens/step safely for long contexts while honoring explicit overrides
    assert _effective_batch_size(None, 512) == 4
    assert _effective_batch_size(None, 2048) == 4
    assert _effective_batch_size(None, 4096) == 2
    assert _effective_batch_size(None, 8192) == 1
    assert _effective_batch_size(None, 65536) == 1
    assert _effective_batch_size(3, 65536) == 3

    # 2. Position buckets activate only when pred_len > 2048
    assert _position_buckets(2047) == []
    assert _position_buckets(2048) == []
    assert _position_buckets(4095) == [("0-2K", 0, 2048), ("2K-8K", 2048, 4095)]
    assert _position_buckets(20000) == [
        ("0-2K", 0, 2048),
        ("2K-8K", 2048, 8192),
        ("8K-16K", 8192, 16384),
        ("16K-32K", 16384, 20000),
    ]

    # 3. End-to-end multi-domain eval from a packed directory with row_categories
    orig_dir = tmp_path / "tiny_qwen3"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=99)
    q_p8 = tmp_path / "fitq_plain8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    torch.manual_seed(11)
    ids = torch.randint(0, 256, (6, 32), dtype=torch.int64)
    cats = ["code", "math", "code", "chat", "math", "chat"]
    packed_dir = tmp_path / "packed_multi"
    packed_dir.mkdir()
    torch.save(ids, packed_dir / "tokens.pt")
    (packed_dir / "manifest.json").write_text(
        json.dumps({"format": "fitq-calib-ingest/1", "rows": 6, "seq_len": 32, "row_categories": cats}),
        encoding="utf-8",
    )

    rep = evaluate_checkpoint(
        orig_dir, q_p8, [str(packed_dir)], rows=6, seq_len=32, device="cpu", dtype="fp32", quiet=True
    )
    assert rep["batch_size"] == 4
    assert "by_domain" in rep
    assert sorted(rep["by_domain"].keys()) == ["chat", "code", "math"]
    assert sum(d["tokens_evaluated"] for d in rep["by_domain"].values()) == rep["tokens_evaluated"]
    assert all(d["rows"] == 2 for d in rep["by_domain"].values())
    assert all(d["low_sample_warning"] is True for d in rep["by_domain"].values())

    # Verify each domain's KL matches evaluating ONLY that domain's rows directly (exact!)
    for dom in ("chat", "code", "math"):
        dom_idx = [i for i, c in enumerate(cats) if c == dom]
        dom_pt = tmp_path / f"only_{dom}.pt"
        torch.save(ids[dom_idx], dom_pt)
        solo = evaluate_checkpoint(
            orig_dir, q_p8, [str(dom_pt)], rows=2, seq_len=32, device="cpu", dtype="fp32", quiet=True
        )
        assert rep["by_domain"][dom]["kl_mean"] == pytest.approx(solo["metrics"]["kl_mean"], rel=1e-6, abs=1e-8)
        assert rep["by_domain"][dom]["top1_match"] == pytest.approx(solo["metrics"]["top1_match"], abs=1e-9)
        assert rep["by_domain"][dom]["ppl_quant"] == pytest.approx(solo["metrics"]["ppl_quant"], rel=1e-6)

    # Row spread metrics present and ordered
    m = rep["metrics"]
    assert m["row_kl_min"] <= m["row_kl_median"] <= m["row_kl_max"]
    assert "by_position" not in rep  # seq_len=32 <= 2048

    txt = format_eval_report(rep)
    assert "By Domain:" in txt
    assert "Row KL spread:" in txt
    assert "low token count" in txt

    # 4. Long-context position buckets end-to-end (seq_len=2100 -> 0-2K and 2K-8K)
    orig_long = tmp_path / "tiny_qwen3_long"
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(55)
    cfg_l = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    ml = Qwen3ForCausalLM(cfg_l).eval()
    orig_long.mkdir()
    cfg_l.save_pretrained(orig_long)
    (orig_long / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_long / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd_l = {k: v.detach().to(torch.float32).contiguous() for k, v in ml.state_dict().items()}
    save_file(sd_l, str(orig_long / "model.safetensors"))
    q_long = tmp_path / "fitq_long"
    _write_fitq_from_sd(q_long, orig_long, sd_l, quantize_linears=True)

    long_pt = tmp_path / "long_2100.pt"
    torch.save(torch.randint(0, 128, (2, 2100), dtype=torch.int64), long_pt)
    rep_l = evaluate_checkpoint(
        orig_long, q_long, [str(long_pt)], rows=2, seq_len=2100, device="cpu", dtype="fp32", quiet=True
    )
    assert rep_l["batch_size"] == 3  # auto: 8192 // 2100 = 3
    assert "by_position" in rep_l
    assert list(rep_l["by_position"].keys()) == ["0-2K", "2K-8K"]
    b0, b1 = rep_l["by_position"]["0-2K"], rep_l["by_position"]["2K-8K"]
    assert b0["tokens_evaluated"] == 2 * 2048
    assert b1["tokens_evaluated"] == 2 * (2099 - 2048)
    weighted_kl = (b0["kl_mean"] * b0["tokens_evaluated"] + b1["kl_mean"] * b1["tokens_evaluated"]) / rep_l["tokens_evaluated"]
    assert weighted_kl == pytest.approx(rep_l["metrics"]["kl_mean"], rel=1e-9, abs=1e-12)
    assert "By Position Bucket:" in format_eval_report(rep_l)


def test_eval_a8_vs_a16_rotated_weights_and_planted_fault(tmp_path: Path):
    """FORMAT.md §9.2 A8 rotated INT8 activation route matches exact math and detects corrupted signs."""
    from fitq.eval import _weight_in_rotated, evaluate_checkpoint, format_eval_report, quantize_activation_a8
    from fitq.format.container import HxFile, copy_source_files, source_files_meta, write as write_fitq
    from fitq.format.hadamard import RHT, rotate_weight
    from fitq.format.records import ExactTensor, Plain8Tensor, SignVector

    orig_dir = tmp_path / "tiny_qwen3_rot"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=77)

    def _build_rotated_fitq(out_dir: Path, *, corrupt_sign: bool = False) -> Path:
        records = []
        signs_written: set[str] = set()
        for name, w in sorted(sd.items()):
            is_lin = (name.startswith("model.layers.") or name == "lm_head.weight") and name.endswith(".weight") and w.dim() == 2
            if is_lin and w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
                N, K = w.shape
                rot_in = min(64, K & -K)
                rot_out = 1 if name == "lm_head.weight" else min(64, N & -N)
                skey = f"HEAD.in.lm_head" if name == "lm_head.weight" else f"L{int(name.split('.')[2])}.in.{name}"
                U = RHT(K, seed=abs(hash(skey)) % 100000, max_block=rot_in)
                V = RHT(N, seed=abs(hash(name)) % 100000, max_block=rot_out) if rot_out > 1 else None
                Wr = rotate_weight(w.float(), U, V) if V is not None else U.fwd(w.double()).float()
                s_row = (Wr.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16)
                q = torch.round(Wr / s_row.float().unsqueeze(-1)).clamp(-127, 127)
                u8 = (q.to(torch.int32) + 128).to(torch.uint8)
                neg_in = (U.signs < 0).cpu()
                if corrupt_sign and name != "lm_head.weight":
                    neg_in = ~neg_in  # planted fault: invert stored sign vector vs rotated weight!
                if skey not in signs_written:
                    records.append(SignVector(key=skey, neg=neg_in, block=U.b))
                    signs_written.add(skey)
                layer_idx = -1 if name == "lm_head.weight" else int(name.split(".")[2])
                records.append(
                    Plain8Tensor(
                        name=name,
                        layer=layer_idx,
                        shape=(N, K),
                        u8=u8,
                        s_row=s_row,
                        sign_in=skey,
                        rot_in=U.b,
                        out_neg=(V.signs < 0).cpu() if V is not None else None,
                        rot_out=V.b if V is not None else 1,
                    )
                )
            else:
                records.append(ExactTensor(name=name, tensor=w.to(torch.float32)))

        out_dir.mkdir(parents=True, exist_ok=True)
        sf = source_files_meta(orig_dir)
        copy_source_files(orig_dir, out_dir, sf)
        meta = {
            "snapshot": "1.0",
            "partial": None,
            "source_files": sf,
            "names": {
                "layers": "model.layers.",
                "experts": "mlp.experts",
                "embedding": "model.embed_tokens.weight",
                "head": "lm_head.weight",
            },
            "source": {"model_type": "qwen3"},
        }
        p = out_dir / "model.fitq"
        write_fitq(p, records, meta)
        return p

    q_clean = tmp_path / "fitq_rot_clean"
    fitq_clean = _build_rotated_fitq(q_clean, corrupt_sign=False)

    # 1. Exact algebraic check: F.linear(U.fwd(x), W_c) == F.linear(x, W_orig)
    with HxFile(fitq_clean, device="cpu") as hx:
        tname = "model.layers.0.self_attn.q_proj.weight"
        e = hx.entry(tname)
        W_orig = hx.weight(tname)
        W_c = _weight_in_rotated(hx, tname)
        U = RHT.from_signs(hx.signs(e["sign_in"]), e["rot_in"])
        torch.manual_seed(3)
        x = torch.randn(5, W_orig.shape[1], dtype=torch.float32)
        y_ref = torch.nn.functional.linear(x, W_orig)
        y_rot = torch.nn.functional.linear(U.fwd(x), W_c)
        assert torch.allclose(y_rot, y_ref, atol=1e-4, rtol=1e-4)
        a, sc = quantize_activation_a8(x, U)
        assert float(a.abs().max()) <= 127.0
        assert torch.equal(a, torch.round(a))

    # 2. End-to-end A8 vs A16 on rotated checkpoint (includes lm_head)
    torch.manual_seed(19)
    tok_path = tmp_path / "rot_eval.pt"
    torch.save(torch.randint(0, 256, (4, 32), dtype=torch.int64), tok_path)

    rep_a8 = evaluate_checkpoint(
        orig_dir, q_clean, [str(tok_path)], rows=4, seq_len=32, activation="a8", device="cpu", dtype="fp32", quiet=True
    )
    rep_a16 = evaluate_checkpoint(
        orig_dir, q_clean, [str(tok_path)], rows=4, seq_len=32, activation="a16", device="cpu", dtype="fp32", quiet=True
    )
    assert rep_a8["activation_route"] == "a8"
    assert rep_a16["activation_route"] == "a16"
    assert rep_a8["a8_matrices"] == 15  # 2 layers x 7 linears + lm_head
    assert rep_a16["a8_matrices"] == 0
    assert 0.0 < rep_a8["metrics"]["kl_mean"] < 0.05
    assert rep_a8["metrics"]["top1_match"] > 0.80
    # A8 performs genuine INT8 activation rounding, so KL differs slightly from A16
    assert rep_a8["metrics"]["kl_mean"] != pytest.approx(rep_a16["metrics"]["kl_mean"], abs=1e-9)
    assert "A8 (FORMAT.md §9.2, 15 rotated matrices)" in format_eval_report(rep_a8)

    # 3. Planted fault control: corrupted sign vector explodes KL under A8
    q_bad = tmp_path / "fitq_rot_badsign"
    _build_rotated_fitq(q_bad, corrupt_sign=True)
    rep_bad = evaluate_checkpoint(
        orig_dir, q_bad, [str(tok_path)], rows=4, seq_len=32, activation="a8", device="cpu", dtype="fp32", quiet=True
    )
    assert rep_bad["metrics"]["kl_mean"] > rep_a8["metrics"]["kl_mean"] * 10.0
