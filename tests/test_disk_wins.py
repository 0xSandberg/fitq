# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for the three zero-tradeoff disk-usage improvements:
  1. Pre-assembly reclamation of finished scratch (streams, capture, internal hout).
  2. Tight-disk (< 1.25x planned model.fitq) delete-as-written with mandatory CLI warning.
  3. Compact has_history H_out scratch and accurate budget estimates for unlooped AttnRes (Inkling-2-Small).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from fitq import quantize as fq
from fitq.budget import automap, memory as mem
from fitq.convert import assembly, hout
from fitq.convert.families.inkling2 import Inkling2SmallArch
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.workers import Stream
from fitq.convert.sources import HoutSource, ids_sha256
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    WEIGHTS_NAME,
    Names,
    plan_sidecar_path,
    save_prepacked_source,
)
from fitq.format.records import Plain8Tensor
from fitq.format.tables import int8_rows
from fitq.verify import verify_target


# ----------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------
def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_minimal_hf_model_dir(root: Path, *, vocab: int = 32, hidden: int = 16, n_layers: int = 2) -> Path:
    """Create a tiny valid HF safetensors model directory for assemble_and_write tests."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": hidden,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": hidden // 2,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
    }
    for l in range(n_layers):
        tensors[f"model.layers.{l}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"model.layers.{l}.self_attn.q_proj.weight"] = torch.randn(hidden, hidden, dtype=torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


class _DummyClock:
    def __init__(self):
        self.d = {}

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def phase(self, _name):
        return self._Ctx()

    def progress(self, **_kw):
        pass

    def summary(self):
        return "clock: ok"


class _DummyQual:
    def summary(self):
        return {}


class _DummyCk:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._t = tensors
        self.map = {k: "model.safetensors" for k in tensors}

    def get(self, k: str) -> torch.Tensor:
        return self._t[k]


class _DummySettings:
    head_name = "lm_head.weight"
    embedding_name = "model.embed_tokens.weight"

    def record_names(self) -> dict:
        return {
            "embedding": self.embedding_name,
            "experts": "mlp.experts",
            "head": self.head_name,
            "layers": "model.layers.",
        }

    def value(self, _tc, _key, default=None):
        return default

    def classify(self, k: str) -> tuple[str, str]:
        if k == self.embedding_name:
            return "embedding", "int8row"
        if k == self.head_name:
            return "head", "plain8"
        if "q_proj.weight" in k:
            return "attn", "packed"
        return "norms", "exact"


def _run_synthetic_assembly(
    tmp_path: Path,
    *,
    write_procs: int,
    free_bytes_override: int | None,
    keep_work: bool = False,
    defer_work_cleanup: bool = True,
    hout_internal: bool = True,
    external_hout: bool = False,
) -> tuple[Path, Path, Path, list[str]]:
    model_dir = _make_minimal_hf_model_dir(tmp_path / "model", vocab=32, hidden=16, n_layers=2)
    work = tmp_path / "run.work"
    tdir = work
    folder = tmp_path / "out_model"
    out = folder / WEIGHTS_NAME
    (work / "layers").mkdir(parents=True, exist_ok=True)

    # Seed realistic scratch directories to verify Improvement #1 cleanup
    ids = torch.zeros((2, 8), dtype=torch.int64)
    streams = {"base": Stream(tdir / "streams", "base", ids, 16, torch.bfloat16)}
    capd = tdir / "capture"
    capd.mkdir(parents=True, exist_ok=True)
    (capd / "L000.calls.pt").write_bytes(b"C" * 4096)

    hdir = (tmp_path / "ext_hout") if external_hout else (work / "hout")
    hdir.mkdir(parents=True, exist_ok=True)
    (hdir / "manifest.json").write_text(json.dumps({"files": {"layer000.pt": "0" * 64}}), encoding="utf-8")
    (hdir / "layer000.pt").write_bytes(b"H" * 8192)
    hsrc = HoutSource(hdir, legacy=False)

    # Build synthetic ck + prepacked layer files L000.pt and L001.pt (+ .plan.json + .meta.json)
    g = torch.Generator().manual_seed(42)
    tensors = {
        "model.embed_tokens.weight": torch.randn(32, 16, generator=g, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(32, 16, generator=g, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16, generator=g, dtype=torch.bfloat16),
        "model.layers.1.input_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.1.self_attn.q_proj.weight": torch.randn(16, 16, generator=g, dtype=torch.bfloat16),
    }
    st = _DummySettings()
    names_hdr = Names.of(st.record_names())
    for l in (0, 1):
        rec = Plain8Tensor(
            name=f"model.layers.{l}.self_attn.q_proj.weight",
            layer=l,
            shape=(16, 16),
            u8=torch.full((16, 16), 128 + l, dtype=torch.uint8),
            s_row=torch.ones(16, dtype=torch.float16),
            sign_in=None,
            rot_in=1,
            out_neg=None,
            rot_out=1,
            role="attn",
        )
        lp = work / "layers" / f"L{l:03d}.pt"
        save_prepacked_source(lp, [rec], stats={}, names=names_hdr, write_sidecar=True)
        Path(str(lp) + ".meta.json").write_text(json.dumps({"layer": l}), encoding="utf-8")

    arch = SimpleNamespace(
        ck=_DummyCk(tensors),
        tc=SimpleNamespace(),
        has_mtp=False,
        tied=False,
        st=st,
        head_name="lm_head.weight",
        head_weight=lambda: tensors["lm_head.weight"],
    )
    emb_rec, _ = int8_rows("model.embed_tokens.weight", tensors["model.embed_tokens.weight"])
    a = SimpleNamespace(
        model=str(model_dir),
        text=None,
        text_legacy=None,
        coverage=None,
        hout=str(hdir) if external_hout else None,
        hout_legacy=None,
        hout_internal=(hout_internal and not external_hout),
        keep_work=keep_work,
        defer_work_cleanup=defer_work_cleanup,
        save_orig=False,
        fingerprint=False,
        stop_before_write=False,
        expert_workers=False,
        format="1.0",
        seed=0,
        hout_seed=0,
        rot_in_max=None,
        rot_out_max=128,
        tp_safe=1,
        with_ends=False,
        mtp="omit",
        vision="omit",
        table="exact",
        write_reuse=None,
        write_procs=write_procs,
        write_threads=1,
        pipeline=0,
        capture_spill=False,
        capture_shards=1,
        round_from=None,
        record_to=None,
        head_chunk=32,
        calib_bs=1,
        work_dir=str(work),
    )
    ctx = SimpleNamespace(device="cpu", damp=0.01, lazy=128)
    choice = CodeChoice("t4", "1x", "constrained", "generic")
    state = {"stats": {}, "inputs": {"test": True}, "hout": {"legacy": False, "manifest": None, "files_read": {}}}
    logs: list[str] = []

    from fitq.convert.cli_args import fp32_ieee

    prec = fp32_ieee()
    assembly.assemble_and_write(
        a=a,
        arch=arch,
        st=st,
        tables=[],
        tbl_unique_leaf=True,
        work=work,
        tdir=tdir,
        capd=capd,
        folder=folder,
        out=out,
        todo=[0, 1],
        partial=False,
        ends_too=True,
        par=0,
        streams=streams,
        ctx=ctx,
        choice=choice,
        rec={"bits": 4},
        role_choice={},
        width_choice={},
        mtp_choice=None,
        head_choice="int8row",
        prot=None,
        state=state,
        sig="0" * 64,
        model_id={"name": "tiny"},
        text={"kind": "test"},
        cov={"kind": "none"},
        model_sums=None,
        trim=None,
        precision=prec,
        hsrc=hsrc,
        qual=_DummyQual(),
        clock=_DummyClock(),
        dev="cpu",
        t0=0.0,
        chunk_store_cls=lambda *_a, **_k: None,
        shared_chunk_store_cls=lambda *_a, **_k: None,
        embedding_record=lambda: emb_rec,
        atomic_write_json=atomic_write_json,
        log=logs.append,
        verify_prepacked=True,
        hout_dir=hdir,
        hout_internal=(hout_internal and not external_hout),
        free_bytes_override=free_bytes_override,
        same_fs_override=True,
    )
    return folder, work, hdir, logs


# ----------------------------------------------------------------------------------------------------
# Improvement #1: Pre-assembly reclamation of finished scratch
# ----------------------------------------------------------------------------------------------------
def test_pre_assembly_reclaim_frees_streams_capture_and_internal_hout(tmp_path: Path):
    work = tmp_path / "job.work"
    tdir = tmp_path / "transient"
    folder = tmp_path / "out_model"
    model_dir = tmp_path / "hf_model"
    for d in (work / "layers", work / "hout", work / "hout_in", tdir / "capture", tdir / "hout_work", folder, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    ids = torch.zeros((2, 8), dtype=torch.int64)
    streams = {"base": Stream(tdir / "streams", "base", ids, 16, torch.bfloat16)}
    (tdir / "capture" / "L000.calls.pt").write_bytes(b"A" * 2048)
    (work / "hout" / "layer000.pt").write_bytes(b"B" * 4096)
    (work / "hout_in" / "ids.pt").write_bytes(b"C" * 512)
    (tdir / "hout_work" / "x001.bin").write_bytes(b"D" * 1024)
    (work / "layers" / "L000.pt").write_bytes(b"E" * 1024)

    closed = {"flag": False}

    class _FakeHsrc:
        def close(self):
            closed["flag"] = True

    logs: list[str] = []
    reclaimed = assembly._reclaim_pre_assembly_scratch(
        work=work,
        tdir=tdir,
        capd=tdir / "capture",
        folder=folder,
        model_dir=model_dir,
        streams=streams,
        hsrc=_FakeHsrc(),
        hout_dir=work / "hout",
        hout_internal=True,
        keep_work=False,
        partial=False,
        log=logs.append,
    )

    assert closed["flag"] is True
    assert streams == {}
    assert not (tdir / "streams").exists()
    assert not (tdir / "capture").exists()
    assert not (work / "hout").exists()
    assert not (work / "hout_in").exists()
    assert not (tdir / "hout_work").exists()
    # Finished layer checkpoint MUST stay intact for DirectWriter!
    assert (work / "layers" / "L000.pt").is_file()
    assert reclaimed >= (2048 + 4096 + 512 + 1024)
    assert any("pre-assembly cleanup: reclaimed" in ln for ln in logs)


def test_pre_assembly_reclaim_protects_external_hout_recordings_keep_work_and_partial(tmp_path: Path):
    work = tmp_path / "job.work"
    folder = tmp_path / "out_model"
    model_dir = tmp_path / "hf_model"
    ext_hout = tmp_path / "external_hout"
    rec_dir = tmp_path / "recorded_capture"
    for d in (work / "streams", work / "capture", work / "hout", ext_hout, rec_dir, folder, model_dir):
        d.mkdir(parents=True, exist_ok=True)
    (work / "streams" / "base.h0.bin").write_bytes(b"S" * 1024)
    (work / "capture" / "L000.calls.pt").write_bytes(b"C" * 1024)
    (work / "hout" / "layer000.pt").write_bytes(b"H" * 1024)
    (ext_hout / "layer000.pt").write_bytes(b"X" * 1024)
    (rec_dir / "recording.json").write_text("{}", encoding="utf-8")

    # 1. keep_work=True -> nothing deleted
    assert assembly._reclaim_pre_assembly_scratch(
        work=work, tdir=work, capd=work / "capture", folder=folder, model_dir=model_dir,
        streams={}, hout_dir=work / "hout", hout_internal=True, keep_work=True, partial=False, log=lambda _s: None,
    ) == 0
    assert (work / "streams").exists() and (work / "capture").exists() and (work / "hout").exists()

    # 2. partial=True -> nothing deleted
    assert assembly._reclaim_pre_assembly_scratch(
        work=work, tdir=work, capd=work / "capture", folder=folder, model_dir=model_dir,
        streams={}, hout_dir=work / "hout", hout_internal=True, keep_work=False, partial=True, log=lambda _s: None,
    ) == 0
    assert (work / "streams").exists() and (work / "capture").exists() and (work / "hout").exists()

    # 3. External hout (hout_internal=False) + round_from -> external hout and recording untouched!
    assembly._reclaim_pre_assembly_scratch(
        work=work, tdir=work, capd=rec_dir, folder=folder, model_dir=model_dir,
        streams={}, hout_dir=ext_hout, hout_internal=False, round_from=str(rec_dir),
        keep_work=False, partial=False, log=lambda _s: None,
    )
    assert (ext_hout / "layer000.pt").is_file()
    assert (rec_dir / "recording.json").is_file()
    assert (work / "capture" / "L000.calls.pt").is_file()
    assert not (work / "streams").exists()

    # 4. Even if hout_internal=True is mistakenly set on an external path outside work, safety guard refuses!
    assembly._reclaim_pre_assembly_scratch(
        work=work, tdir=work, capd=work / "capture", folder=folder, model_dir=model_dir,
        streams={}, hout_dir=ext_hout, hout_internal=True, keep_work=False, partial=False, log=lambda _s: None,
    )
    assert (ext_hout / "layer000.pt").is_file()


def test_quantize_plan_sets_hout_internal_and_defer_cleanup_flags_correctly(tmp_path: Path):
    m = _make_minimal_hf_model_dir(tmp_path / "m")
    ext_h = tmp_path / "ext_hout"
    ext_h.mkdir()

    # Default (no --keep-work, internal hout): --defer-work-cleanup + --hout-internal
    a_def = fq.parser().parse_args(["--model", str(m), "--bits", "4", "--out", str(tmp_path / "o1"), "--device", "cpu", "--dry-run"])
    p_def = fq.build_plan(a_def)
    conv_def = next(s["argv"] for s in p_def["stages"] if s["name"] == "convert")
    assert "--defer-work-cleanup" in conv_def
    assert "--keep-work" not in conv_def
    assert "--hout-internal" in conv_def

    # External --hout DIR: NO --hout-internal!
    a_ext = fq.parser().parse_args([
        "--model", str(m), "--bits", "4", "--out", str(tmp_path / "o2"), "--hout", str(ext_h), "--device", "cpu", "--dry-run",
    ])
    p_ext = fq.build_plan(a_ext)
    conv_ext = next(s["argv"] for s in p_ext["stages"] if s["name"] == "convert")
    assert "--hout-internal" not in conv_ext
    assert "--defer-work-cleanup" in conv_ext

    # Explicit --keep-work: passes --keep-work (never --defer-work-cleanup)
    a_kw = fq.parser().parse_args([
        "--model", str(m), "--bits", "4", "--out", str(tmp_path / "o3"), "--keep-work", "--device", "cpu", "--dry-run",
    ])
    p_kw = fq.build_plan(a_kw)
    conv_kw = next(s["argv"] for s in p_kw["stages"] if s["name"] == "convert")
    assert "--keep-work" in conv_kw
    assert "--defer-work-cleanup" not in conv_kw


# ----------------------------------------------------------------------------------------------------
# Improvement #2: Tight-disk auto delete-as-written (< 1.25x planned model.fitq) + mandatory warning
# ----------------------------------------------------------------------------------------------------
def test_should_delete_layers_as_written_decision_matrix(tmp_path: Path):
    layers_d = tmp_path / "layers"
    out_d = tmp_path / "out"
    layers_d.mkdir()
    out_d.mkdir()
    planned = 10_000_000_000  # 10 GB

    # Just below 1.25x -> True
    on, fb, sfs = assembly._should_delete_layers_as_written(
        layers_dir=layers_d, out_dir=out_d, planned_bytes=planned,
        keep_work=False, partial=False, save_orig=False, fingerprint=False,
        free_bytes_override=int(1.25 * planned) - 1, same_fs_override=True,
    )
    assert on is True and fb == int(1.25 * planned) - 1 and sfs is True

    # At exact 1.25x boundary -> False
    on, _, _ = assembly._should_delete_layers_as_written(
        layers_dir=layers_d, out_dir=out_d, planned_bytes=planned,
        keep_work=False, partial=False, save_orig=False, fingerprint=False,
        free_bytes_override=int(1.25 * planned), same_fs_override=True,
    )
    assert on is False

    # Different filesystem -> False even at 0.5x
    on, _, sfs = assembly._should_delete_layers_as_written(
        layers_dir=layers_d, out_dir=out_d, planned_bytes=planned,
        keep_work=False, partial=False, save_orig=False, fingerprint=False,
        free_bytes_override=int(0.5 * planned), same_fs_override=False,
    )
    assert on is False and sfs is False

    # Any opt-out flag -> False even at 0.5x
    for kw in (
        {"keep_work": True},
        {"partial": True},
        {"save_orig": True},
        {"fingerprint": True},
    ):
        opts = {"keep_work": False, "partial": False, "save_orig": False, "fingerprint": False, **kw}
        on, _, _ = assembly._should_delete_layers_as_written(
            layers_dir=layers_d, out_dir=out_d, planned_bytes=planned,
            free_bytes_override=int(0.5 * planned), same_fs_override=True, **opts,
        )
        assert on is False, f"expected False for {kw}"


@pytest.mark.parametrize("write_procs", [1, 2])
def test_assemble_and_write_delete_as_written_tight_vs_ample_disk(tmp_path: Path, write_procs: int):
    # 1. Tight-disk run (< 1.25x planned model.fitq): loud warning, L*.pt + sidecars deleted during put, valid model.fitq
    f_tight, w_tight, h_tight, logs_tight = _run_synthetic_assembly(
        tmp_path / f"tight_p{write_procs}",
        write_procs=write_procs,
        free_bytes_override=128,
        defer_work_cleanup=True,
        hout_internal=True,
    )
    joined_tight = "\n".join(logs_tight)
    assert "LOW FREE DISK DETECTED" in joined_tight
    assert "1.25x" in joined_tight
    assert "work/layers/*.pt" in joined_tight
    assert "Resuming from layer checkpoints will NOT be possible" in joined_tight
    assert "pre-assembly cleanup: reclaimed" in joined_tight
    # Pre-assembly scratch gone
    assert not (w_tight / "streams").exists()
    assert not (w_tight / "capture").exists()
    assert not h_tight.exists()
    # Layer files AND sidecars deleted during put!
    for l in (0, 1):
        lp = w_tight / "layers" / f"L{l:03d}.pt"
        assert not lp.exists()
        assert not plan_sidecar_path(lp).exists()
        assert not Path(str(lp) + ".meta.json").exists()
    # Final model.fitq passes full verification!
    rep_tight = verify_target(f_tight)
    assert rep_tight["ok"] is True

    # 2. Ample-disk run (>= 1.25x planned model.fitq): NO warning, L*.pt retained until post-verify, external hout untouched
    f_ample, w_ample, h_ext, logs_ample = _run_synthetic_assembly(
        tmp_path / f"ample_p{write_procs}",
        write_procs=write_procs,
        free_bytes_override=10 ** 12,
        defer_work_cleanup=True,
        external_hout=True,
    )
    joined_ample = "\n".join(logs_ample)
    assert "LOW FREE DISK" not in joined_ample
    assert "Resuming from layer checkpoints will NOT be possible" not in joined_ample
    assert h_ext.is_dir() and (h_ext / "layer000.pt").is_file()
    for l in (0, 1):
        lp = w_ample / "layers" / f"L{l:03d}.pt"
        assert lp.is_file()
        assert plan_sidecar_path(lp).is_file()
    rep_ample = verify_target(f_ample)
    assert rep_ample["ok"] is True

    # 3. Byte-for-byte identical model.fitq between tight-disk and ample-disk modes!
    assert _file_sha256(f_tight / WEIGHTS_NAME) == _file_sha256(f_ample / WEIGHTS_NAME)


# ----------------------------------------------------------------------------------------------------
# Improvement #3: Unlooped AttnRes H_out compact has_history (9x smaller on Inkling-2-Small)
# ----------------------------------------------------------------------------------------------------
class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class _TinyAttnRes(nn.Module):
    def __init__(self, d: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.query = nn.Parameter(torch.randn(d, generator=g) * 0.5)

    def forward(self, block_states: torch.Tensor, partial: torch.Tensor) -> tuple[torch.Tensor]:
        stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
        stacked = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        scores = torch.einsum("...kd,d->...k", stacked, self.query.float()) * (stacked.shape[-1] ** -0.5)
        weights = torch.softmax(scores, dim=-1)
        out = torch.einsum("...k,...kd->...d", weights, stacked)
        return (out,)


class _TinyInkling2LinearLayer(nn.Module):
    """Unlooped AttnRes layer with real nn.Linear modules so hout.build captures dense H_out Gram matrices."""

    def __init__(self, d: int, layer_idx: int, block: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_block_boundary = (layer_idx % block == 0)
        self.attn_res = _TinyAttnRes(d, seed=100 + layer_idx) if layer_idx > 0 else None
        self.mlp_res = _TinyAttnRes(d, seed=200 + layer_idx)
        self.attn_proj = nn.Linear(d, d, bias=False)
        self.mlp_proj = nn.Linear(d, d, bias=False)
        g = torch.Generator().manual_seed(300 + layer_idx)
        with torch.no_grad():
            self.attn_proj.weight.copy_(torch.randn(d, d, generator=g) * 0.15)
            self.mlp_proj.weight.copy_(torch.randn(d, d, generator=g) * 0.15)

    def forward(self, hidden_states: torch.Tensor, block_states: torch.Tensor, **_kw) -> torch.Tensor:
        dtype = hidden_states.dtype
        block_residual = hidden_states
        if self.attn_res is not None:
            hidden_states = self.attn_res(block_states, hidden_states)[0]
        attn_out = self.attn_proj(hidden_states.to(dtype)).float()
        if self.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            residual = hidden_states = attn_out
        else:
            residual = hidden_states = block_residual.float() + attn_out
        mlp_in = self.mlp_res(block_states, hidden_states)[0]
        mlp_out = self.mlp_proj(mlp_in.to(dtype)).float()
        return (residual + mlp_out).to(dtype)


class _DummyCtxMgr:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_hout_stub_inkling2_small(*, n_layers: int = 16, block: int = 2, d: int = 16, vocab: int = 32, unpadded: int = 28):
    """Build a synthetic Inkling2SmallArch with W = 9 * D (final_blocks = 8, matching Inkling-2-Small's 48/6 + 1 = 9)."""
    arch = Inkling2SmallArch.__new__(Inkling2SmallArch)
    arch.dev = "cpu"
    arch.dtype = torch.float32
    arch.n_layers = n_layers
    arch.D = d
    arch.block = block
    arch.final_blocks = (n_layers + block - 1) // block
    arch.slots = {"h": (0, 1), "blocks": (1, arch.final_blocks)}
    arch.W = d * (1 + arch.final_blocks)
    arch.unpadded = unpadded
    arch.moe = False
    arch.st = SimpleNamespace(code_file="inkling2.py")
    arch.tc = SimpleNamespace(
        num_hidden_layers=n_layers,
        hidden_size=d,
        n_layers_per_attn_res_block=block,
        final_logit_softcapping=30.0,
    )
    g = torch.Generator().manual_seed(7)
    arch.embed_w = torch.randn(vocab, d, generator=g) * 0.5
    arch.embed_norm = _TinyRMSNorm(d).eval().requires_grad_(False)
    arch.norm = _TinyRMSNorm(d).eval().requires_grad_(False)
    arch.final_input = _TinyAttnRes(d, seed=999).eval().requires_grad_(False)
    head_w = torch.randn(vocab, d, generator=torch.Generator().manual_seed(123)) * 0.25
    layers = [_TinyInkling2LinearLayer(d, l, block).eval().requires_grad_(False) for l in range(n_layers)]
    arch.layer_kwargs_for = lambda l, B, S: {}
    arch.identity = lambda: {"family": "inkling2_small_test", "n_layers": n_layers, "D": d, "W": arch.W}
    arch.read_layer = lambda l, pool=None: {}
    arch.build_layer = lambda l, raw=None: layers[l]
    arch.experts = lambda _mod: None
    arch.head_weight = lambda: head_w
    arch.ple_cache = lambda _ls, _ids: _DummyCtxMgr()
    return arch, layers


class _WideNoHistoryWrapper:
    """Delegate every Inkling2SmallArch attribute EXCEPT history_refs/history_pack/history_out
    to form the exact non-compact wide-state (CW = 9*D) reference path."""

    _HIDDEN = frozenset({"history_refs", "history_pack", "history_out"})

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name: str):
        if name in self._HIDDEN:
            raise AttributeError(name)
        return getattr(self._inner, name)


def test_inkling2_small_hout_compact_history_parity_9x_smaller_and_planted_fault(tmp_path: Path, monkeypatch):
    arch_compact, _ = _make_hout_stub_inkling2_small(n_layers=16, block=2, d=16, vocab=32, unpadded=28)
    assert arch_compact.W == 9 * arch_compact.D
    assert hout._is_looped(arch_compact) is False
    assert hout._has_history(arch_compact) is True

    arch_wide = _WideNoHistoryWrapper(arch_compact)
    assert hout._is_looped(arch_wide) is False
    assert hout._has_history(arch_wide) is False

    ids = torch.tensor(
        [
            [1, 4, 7, 11, 2, 6],
            [3, 8, 5, 0, 9, 12],
            [2, 10, 1, 14, 3, 4],
            [5, 6, 13, 2, 8, 7],
        ],
        dtype=torch.int64,
    )
    text_meta = {"text_id": "synth", "ids_sha256": ids_sha256(ids), "rows": int(ids.shape[0])}

    # Record created x*.bin file sizes on disk in both modes
    orig_rows_cls = hout._Rows
    created_sizes: dict[str, dict[str, int]] = {"compact": {}, "wide": {}}
    active_tag = {"tag": "compact"}

    class _SpyRows(orig_rows_cls):
        def __init__(self, path, shape, dtype, create, dev=None, *, drop=None):
            super().__init__(path, shape, dtype, create, dev=dev, drop=drop)
            if create and Path(path).name.startswith("x"):
                created_sizes[active_tag["tag"]][Path(path).name] = Path(path).stat().st_size

    monkeypatch.setattr(hout, "_Rows", _SpyRows)

    # 1. Compact has_history H_out build (unlooped Inkling-2-Small)
    out_compact = tmp_path / "hout_compact"
    active_tag["tag"] = "compact"
    hout.build(arch_compact, ids, out_compact, seed=0, text=text_meta, log=lambda _s: None)

    # 2. Wide-state reference H_out build (without history_refs/history_pack/history_out)
    out_wide = tmp_path / "hout_wide"
    active_tag["tag"] = "wide"
    hout.build(arch_wide, ids, out_wide, seed=0, text=text_meta, log=lambda _s: None)

    # 3. Verify exact numerical parity across EVERY layer & linear + sampled CE
    man_c = json.loads((out_compact / "manifest.json").read_text(encoding="utf-8"))
    man_w = json.loads((out_wide / "manifest.json").read_text(encoding="utf-8"))
    assert man_c["ce_sampled"] == man_w["ce_sampled"]
    max_abs_err = 0.0
    n_compared = 0
    for l in range(arch_compact.n_layers):
        dc = torch.load(out_compact / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)["dense"]
        dw = torch.load(out_wide / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)["dense"]
        assert sorted(dc) == sorted(dw) and len(dc) > 0
        for k in dc:
            err = float((dc[k] - dw[k]).abs().max().item())
            max_abs_err = max(max_abs_err, err)
            assert torch.equal(dc[k], dw[k]), f"layer {l} {k} mismatch: max_abs_err={err}"
            n_compared += 1
    assert n_compared == arch_compact.n_layers * 2
    assert max_abs_err == 0.0

    # 4. Verify measured boundary work-file bytes on disk are EXACTLY 9x smaller!
    compact_x_bytes = sum(created_sizes["compact"].values())
    wide_x_bytes = sum(created_sizes["wide"].values())
    assert len(created_sizes["compact"]) == arch_compact.n_layers
    assert len(created_sizes["wide"]) == arch_compact.n_layers
    assert compact_x_bytes == arch_compact.n_layers * ids.shape[0] * ids.shape[1] * arch_compact.D * 4
    assert wide_x_bytes == 9 * compact_x_bytes

    # 5. Verify row-chunking (row_chunk=2 on N=4) works cleanly and stays bit-exact on unlooped has_history!
    out_chunked = tmp_path / "hout_chunked"
    hout.build(arch_compact, ids, out_chunked, seed=0, text=text_meta, row_chunk=2, log=lambda _s: None)
    for l in range(arch_compact.n_layers):
        dc = torch.load(out_compact / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)["dense"]
        dk = torch.load(out_chunked / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)["dense"]
        for k in dc:
            assert torch.equal(dc[k], dk[k]), f"row-chunked mismatch on layer {l} {k}"

    # 6. Verify explicit --segment > 1 refusal and --segment auto -> 1, plus compact chunk_plan sizing
    with pytest.raises(hout.HoutError, match="segment 1"):
        hout.build(arch_compact, ids, tmp_path / "hout_bad_seg", seed=0, text=text_meta, segment=2, log=lambda _s: None)
    assert hout.segment_plan(SimpleNamespace(segment="auto"), arch_compact, None, 4, log=lambda _s: None) == 1

    # chunk_plan per_row for has_history should allow ~7x more rows than naive (L+3)*W formula!
    item = 4  # fp32 stub
    compact_per_row = (arch_compact.n_layers * arch_compact.D + 2 * arch_compact.W) * 6 * item
    wide_per_row = (arch_compact.n_layers + 3) * 6 * arch_compact.W * item
    assert compact_per_row < wide_per_row // 4
    # Give budget that fits 2 rows under compact formula, 0 rows under naive wide formula
    mid_gib = (2.5 * compact_per_row) / float(2 ** 30)
    a_cp = SimpleNamespace(
        row_chunk="auto", segment="1", chunk_mem_gib=mid_gib, mem_divisor=1,
        chunk_dir=str(tmp_path / "cdir"), work=str(tmp_path / "cw"), out=str(tmp_path / "co"),
    )
    rows_compact, _ = hout.chunk_plan(a_cp, arch_compact, n_rows=4, seq_len=6, log=lambda _s: None)
    assert rows_compact == 2
    with pytest.raises(hout.HoutError):
        hout.chunk_plan(a_cp, arch_wide, n_rows=4, seq_len=6, log=lambda _s: None)

    # 7. Planted-fault control (RED): corrupting history_out MUST visibly corrupt H_out!
    orig_history_out = arch_compact.history_out
    arch_compact.history_out = lambda x: orig_history_out(x) + 0.5
    out_bad = tmp_path / "hout_planted_fault"
    try:
        hout.build(arch_compact, ids, out_bad, seed=0, text=text_meta, log=lambda _s: None)
    finally:
        arch_compact.history_out = orig_history_out
    d_ok = torch.load(out_compact / "layer008.pt", map_location="cpu", weights_only=False)["dense"]["mlp_proj"]
    d_bad = torch.load(out_bad / "layer008.pt", map_location="cpu", weights_only=False)["dense"]["mlp_proj"]
    assert float((d_ok - d_bad).abs().max().item()) > 1e-2


def test_inkling2_small_automap_memory_and_quantize_scratch_estimates(tmp_path: Path):
    """Verify automap.inspect_model, memory.estimate_conversion_resources, and quantize scratch helpers on Inkling-2-Small."""
    m = tmp_path / "inkling2_small_hdr"
    m.mkdir()
    cfg = {
        "model_type": "inkling2",
        "text_config": {
            "num_hidden_layers": 48,
            "hidden_size": 4608,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "intermediate_size": 2304,
            "n_layers_per_attn_res_block": 6,
            "layer_types": ["full_attention" if (i % 6 == 5) else "sliding_attention" for i in range(48)],
            "sliding_window": 1024,
        },
    }
    (m / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    # Header-only safetensors cache (zero weight bytes needed)
    hdr_tensors = {
        "model.llm.embed.weight": {"shape": [131072, 4608], "dtype": "BF16"},
        "model.llm.unembed.weight": {"shape": [131072, 4608], "dtype": "BF16"},
        "model.llm.embed_norm.weight": {"shape": [4608], "dtype": "BF16"},
        "model.llm.norm.weight": {"shape": [4608], "dtype": "BF16"},
    }
    for l in range(48):
        p = f"model.llm.layers.{l}."
        hdr_tensors[f"{p}attn.wq_du.weight"] = {"shape": [4608, 4608], "dtype": "BF16"}
        hdr_tensors[f"{p}mlp.experts.w13_weight"] = {"shape": [384, 4608, 4608], "dtype": "BF16"}
        hdr_tensors[f"{p}mlp.experts.w2_weight"] = {"shape": [384, 4608, 2304], "dtype": "BF16"}
    (m / ".fitq_safetensors_headers.json").write_text(json.dumps({"tensors": hdr_tensors}), encoding="utf-8")

    info = automap.inspect_model(m)
    assert info["n_layers"] == 48
    assert info["n_apps"] == 48
    assert info["loop_passes"] == {}
    assert info["has_history"] is True
    assert info["carry_mult"] == 9  # 1 + ceil(48 / 6)

    # _estimate_hout_segment must return 1 for unlooped has_history
    assert fq._estimate_hout_segment(
        n_layers=48, hidden_size=4608, total_params=info["total_params"],
        is_looped=False, has_history=True, free_vram_bytes_override=80 * (1 << 30),
    ) == 1

    # _hout_scratch_per_row_bytes uses compact (48*D + 2*9*D + D) instead of naive (48+3)*9*D
    per_row = fq._hout_scratch_per_row_bytes(
        n_apps=48, seq_len=2048, hidden_size=4608, hc_mult=1,
        is_looped=False, has_history=True, carry_mult=9, segment=1,
    )
    want_compact = int(math.ceil((48 * 4608 + 2 * 9 * 4608 + 4608) * 2048 * 2 * 1.25))
    naive_wide = int(math.ceil((48 + 3) * (9 * 4608) * 2048 * 2 * 1.25))
    assert per_row == want_compact
    assert naive_wide / per_row > 6.5

    # memory.estimate_conversion_resources accurately accounts for has_history + carry_mult=9
    est = mem.estimate_conversion_resources(
        n_layers=48, hidden_size=4608, max_layer_params=info["max_layer_params"],
        max_linear_dim=info["max_linear_dim"], is_moe=True, quality="standard",
        calib_rows=128, seq_len=2048, total_params=info["total_params"],
        n_apps=48, hc_mult=1, carry_mult=9, has_history=True,
    )
    est_no_hist_wide = mem.estimate_conversion_resources(
        n_layers=48, hidden_size=4608, max_layer_params=info["max_layer_params"],
        max_linear_dim=info["max_linear_dim"], is_moe=True, quality="standard",
        calib_rows=128, seq_len=2048, total_params=info["total_params"],
        n_apps=48, hc_mult=9, carry_mult=9, has_history=False,
    )
    assert est["recommended_segment"] == "1"
    assert est["recommended_row_chunk"] == "auto"
    # Compact has_history saves > 1,100 GB of hout scratch vs naive wide 9*D files!
    assert est_no_hist_wide["estimated_scratch_disk_gb"] - est["estimated_scratch_disk_gb"] > 1000.0
