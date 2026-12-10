# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Subprocess orchestration, GPU probing, parallel shard merging, and streaming hash save utilities."""
from __future__ import annotations

from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal as _sig
import subprocess
import sys
from typing import Any

_PKG_ROOT = Path(__file__).resolve().parents[3]


class MergeMode(str, Enum):
    """Explicit merge strategy for multi-GPU sharded stages (hout / sensitivity)."""

    BATCH = "batch"
    FOLLOW_CONSUME = "follow_consume"


def detect_visible_gpus() -> list[str]:
    """Detect visible CUDA GPU IDs WITHOUT initializing CUDA in the parent process."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        raw = [tok.strip() for tok in cvd.split(",") if tok.strip()]
        return raw if raw else []
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            found = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if found:
                return found
    except OSError:
        pass
    return []


def parse_gpus(spec: str | None, *, error_cls: type[Exception] = ValueError) -> list[str]:
    """Parse ``--gpus`` spec (``0,1,2,3`` or ``auto``) into a deduplicated list of physical/visible GPU IDs."""
    if spec is None:
        return []
    s = str(spec).strip()
    if not s:
        return []

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        visible = list(dict.fromkeys(t.strip() for t in cvd.split(",") if t.strip()))
        if not visible:
            raise error_cls(
                f"--gpus {spec!r}: CUDA_VISIBLE_DEVICES is empty (no GPUs allocated to this process)"
            )
        if s.lower() == "auto":
            return list(visible)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if not parts:
            raise error_cls(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
        out: list[str] = []
        seen_logical: set[str] = set()
        seen_mapped: set[str] = set()
        for tok in parts:
            if not tok.isdigit():
                raise error_cls(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
            if tok in seen_logical:
                raise error_cls(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
            idx = int(tok)
            if idx < 0 or idx >= len(visible):
                raise error_cls(
                    f"--gpus {spec!r}: logical GPU index {idx} is out of range for "
                    f"CUDA_VISIBLE_DEVICES={cvd!r} (valid logical indices: 0..{len(visible) - 1})"
                )
            mapped = visible[idx]
            if mapped in seen_mapped:
                raise error_cls(f"--gpus {spec!r}: duplicate mapped GPU {mapped!r}")
            seen_logical.add(tok)
            seen_mapped.add(mapped)
            out.append(mapped)
        return out

    if s.lower() == "auto":
        gpus = detect_visible_gpus()
        if not gpus:
            raise error_cls("--gpus auto: no CUDA GPUs detected (pass explicit GPU IDs like --gpus 0,1 or omit --gpus)")
        return gpus
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise error_cls(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
    out = []
    seen: set[str] = set()
    for tok in parts:
        if not tok.isdigit():
            raise error_cls(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
        if tok in seen:
            raise error_cls(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
        seen.add(tok)
        out.append(tok)
    return out


def query_nvidia_smi_gpus() -> dict[str, tuple[int, tuple[int, int]]]:
    """Query physical GPU ``{index_str: (free_bytes, (cc_major, cc_minor))}`` via ``nvidia-smi`` without initializing CUDA."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode != 0:
            return {}
        out: dict[str, tuple[int, tuple[int, int]]] = {}
        for ln in r.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 3:
                continue
            idx_s = parts[0]
            try:
                free_mib = int(float(parts[1]))
                cc_parts = parts[2].split(".")
                cc = (int(cc_parts[0]), int(cc_parts[1]) if len(cc_parts) > 1 else 0)
            except ValueError:
                continue
            out[idx_s] = (free_mib * (1 << 20), cc)
        return out
    except OSError:
        return {}


def compute_row_ranges(total_rows: int, n_shards: int) -> list[tuple[int, int]]:
    """Evenly partition ``total_rows`` into up to ``n_shards`` contiguous half-open ``[r0, r1)`` slices."""
    n = max(1, int(total_rows))
    k = max(1, min(int(n_shards), n))
    return [(i * n // k, (i + 1) * n // k) for i in range(k)]


def subprocess_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean child-process environment preserving repo PYTHONPATH and merging ``extra_env``."""
    env = dict(os.environ)
    pp = [str(_PKG_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(_PKG_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if extra_env:
        env.update(extra_env)
    return env


def run_stage(modname: str, argv: list[str], *, extra_env: dict[str, str] | None = None) -> int:
    """Execute a pipeline stage module in a clean subprocess (prevents CUDA init contamination across stages)."""
    cmd = [sys.executable, "-m", modname, *argv]
    return int(subprocess.run(cmd, env=subprocess_env(extra_env)).returncode)


def spawn_stage(modname: str, argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.Popen:
    """Spawn a background child subprocess in its own process group for clean teardown of child worker pools."""
    cmd = [sys.executable, "-m", modname, *argv]
    kw = {"start_new_session": True} if os.name == "posix" else {}
    return subprocess.Popen(cmd, env=subprocess_env(extra_env), **kw)


def terminate_procs(procs: list[subprocess.Popen]) -> None:
    """Gracefully SIGTERM then SIGKILL child subprocesses (and their POSIX process groups)."""
    def _sig_proc(p: subprocess.Popen, sig: int) -> None:
        if os.name == "posix":
            try:
                os.killpg(p.pid, sig)
                return
            except ProcessLookupError:
                return
            except OSError:
                pass
        try:
            if sig == _sig.SIGKILL:
                p.kill()
            else:
                p.terminate()
        except OSError:
            pass

    for p in procs:
        if p.poll() is None:
            _sig_proc(p, _sig.SIGTERM)
    for p in procs:
        if p.poll() is None:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _sig_proc(p, _sig.SIGKILL)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        elif os.name == "posix":
            _sig_proc(p, _sig.SIGKILL)


def free_disk_bytes(path: Path) -> int | None:
    """Return free bytes on the filesystem backing ``path`` (walking up to the nearest existing parent)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return None


def is_safe_work_dir(
    work_dir: Path,
    out_dir: Path,
    protected_paths: list[Path | str] | None = None,
) -> bool:
    """Refuse to rmtree ``work_dir`` if ``out_dir`` or any input path equals or is nested inside ``work_dir`` (or root)."""
    try:
        w = work_dir.resolve()
        checks = [out_dir.resolve()]
        for p in (protected_paths or ()):
            if p is not None:
                checks.append(Path(p).resolve())
    except OSError:
        return False
    if w == w.parent:
        return False
    for target in checks:
        if w == target or w in target.parents:
            return False
    return True


def has_valid_hout_manifest(out_dir: Path | None) -> bool:
    """Return True iff ``out_dir/manifest.json`` exists on disk and parses as a JSON object."""
    if out_dir is None:
        return False
    man_p = out_dir / "manifest.json"
    if not man_p.is_file():
        return False
    try:
        data = json.loads(man_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict)


def run_parallel_shard_merge(
    stage: dict[str, Any], *, extra_env: dict[str, str] | None = None,
    keep_work: bool = False, error_cls: type[Exception] = ValueError,
    run_stage_fn=None, spawn_stage_fn=None, terminate_procs_fn=None,
) -> int:
    """Run shard subprocesses in parallel (supporting sequential disk-bounded waves for ``hout``), then run merge."""
    _run = run_stage if run_stage_fn is None else run_stage_fn
    _spawn = spawn_stage if spawn_stage_fn is None else spawn_stage_fn
    _term = terminate_procs if terminate_procs_fn is None else terminate_procs_fn

    mg, mod = stage["multi_gpu"], stage["module"]
    waves: list[list[dict]] = mg["waves"] if "waves" in mg else [mg["shards"]]
    is_hout = stage.get("name") == "hout"

    if mg.get("clean_argv") and mg.get("clean_cache_dir") and not (Path(mg["clean_cache_dir"]) / "clean_meta.json").is_file():
        lead_gpu = str((mg.get("gpus") or ["0"])[0])
        print(f"[fitq quantize] stage={stage['name']} building shared clean cache on GPU {lead_gpu}", flush=True)
        rc_clean = _run(mod, list(mg["clean_argv"]), extra_env={**(extra_env or {}), "CUDA_VISIBLE_DEVICES": lead_gpu})
        if rc_clean != 0:
            return rc_clean

    merge_argv = list(mg.get("merge_argv") or [])
    merge_out_dir = (
        Path(merge_argv[merge_argv.index("--out") + 1])
        if ("--out" in merge_argv and merge_argv.index("--out") + 1 < len(merge_argv))
        else None
    )
    has_follow_state = bool(is_hout and merge_out_dir is not None and (merge_out_dir / "follow.json").is_file())
    merge_mode = (
        MergeMode.FOLLOW_CONSUME
        if (has_follow_state or (is_hout and len(waves) == 1 and len(waves[0]) > 1 and not keep_work
                                 and "--merge" in merge_argv and all(sh.get("out") for sh in waves[0])))
        else MergeMode.BATCH
    )
    follow_proc: subprocess.Popen | None = None

    for w_idx, wave_shards in enumerate(waves):
        if len(waves) > 1:
            print(f"[fitq quantize] stage={stage['name']} wave={w_idx + 1}/{len(waves)} shards={len(wave_shards)}", flush=True)
        procs: list[tuple[str, dict, subprocess.Popen]] = []
        try:
            for sh in wave_shards:
                s_out = sh.get("out")
                if is_hout and s_out and (man_p := Path(s_out) / "manifest.json").is_file():
                    try:
                        man = json.loads(man_p.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as e:
                        raise error_cls(f"hout shard {s_out}: unreadable manifest.json ({e})") from None
                    if not isinstance(man, dict):
                        raise error_cls(f"hout shard {s_out}: manifest.json must be a JSON object")
                    rr = sh.get("row_range")
                    if rr and ":" in str(rr):
                        try:
                            want_r0, want_r1 = (int(x) for x in str(rr).split(":", 1))
                            got_r0, got_rows = int(man.get("row0", 0)), int(man.get("rows", -1))
                        except (TypeError, ValueError) as e:
                            raise error_cls(f"hout shard {s_out}: malformed row0/rows in manifest.json ({e})") from None
                        if got_r0 != want_r0 or got_rows != (want_r1 - want_r0):
                            raise error_cls(
                                f"hout shard {s_out}: existing manifest covers row0={got_r0} rows={got_rows} "
                                f"but wave plan expects {want_r0}:{want_r1}; use a fresh --work directory"
                            )
                    continue
                if not is_hout and s_out and sh.get("shard") and "/" in str(sh["shard"]):
                    si_s, sn_s = str(sh["shard"]).split("/", 1)
                    if (sf_p := Path(s_out) / f"shard_{si_s}_of_{sn_s}.json").is_file():
                        try:
                            json.loads(sf_p.read_text(encoding="utf-8"))
                            continue
                        except (OSError, json.JSONDecodeError):
                            pass
                env_i = dict(extra_env or {})
                gid = sh.get("gpu")
                if gid is not None:
                    env_i["CUDA_VISIBLE_DEVICES"] = str(gid)
                procs.append((str(gid) if gid is not None else "cpu/default", sh, _spawn(mod, sh["argv"], extra_env=env_i or None)))
            if merge_mode == MergeMode.FOLLOW_CONSUME and procs:
                follow_proc = _spawn(mod, [*merge_argv, "--follow", "--consume", "--poll-sec", "15", "--max-minutes", "0"], extra_env=extra_env)
            bad_rc = 0
            for lbl, _sh, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    print(f"[fitq quantize] stage={stage['name']} gpu={lbl} exited with code {rc}", file=sys.stderr)
                    bad_rc = bad_rc or rc
                    _term([p for _, _, p in procs if p is not proc] + ([follow_proc] if follow_proc else []))
            if bad_rc != 0:
                return bad_rc
        except BaseException:
            _term([p for _, _, p in procs] + ([follow_proc] if follow_proc else []))
            raise
        if is_hout:
            for sh in wave_shards:
                if (s_out := sh.get("out")) and (Path(s_out) / "work").is_dir() and (Path(s_out) / "manifest.json").is_file():
                    shutil.rmtree(Path(s_out) / "work", ignore_errors=True)

    if follow_proc is not None:
        try:
            merge_rc = int(follow_proc.wait())
        except BaseException:
            _term([follow_proc])
            raise
    elif merge_mode == MergeMode.FOLLOW_CONSUME:
        merge_rc = _run(mod, [*merge_argv, "--follow", "--consume", "--poll-sec", "5", "--max-minutes", "0"], extra_env=extra_env)
    else:
        merge_rc = _run(mod, merge_argv, extra_env=extra_env)

    if merge_rc == 0 and is_hout and has_valid_hout_manifest(merge_out_dir):
        assert merge_out_dir is not None
        merged_res, removed = merge_out_dir.resolve(), 0
        for wave_shards in waves:
            for sh in wave_shards:
                if not sh.get("out") or not (s_path := Path(sh["out"])).is_dir():
                    continue
                s_res = s_path.resolve()
                if s_res != merged_res and s_res not in merged_res.parents:
                    shutil.rmtree(s_path, ignore_errors=True)
                    removed += 1
        if removed:
            print(f"[fitq quantize] cleaned up {removed} merged hout shard dir(s) after verifying {merge_out_dir / 'manifest.json'}", flush=True)
    if merge_rc == 0 and stage.get("name") == "sensitivity" and merge_out_dir is not None:
        sens_p = merge_out_dir / "sensitivity.json"
        sens_ok = False
        if sens_p.is_file():
            try:
                sens_doc = json.loads(sens_p.read_text(encoding="utf-8"))
                sens_ok = isinstance(sens_doc, dict) and bool(sens_doc.get("units"))
            except (OSError, json.JSONDecodeError):
                sens_ok = False
        if sens_ok:
            merged_res, removed = merge_out_dir.resolve(), 0
            to_clean: list[Path] = []
            if mg.get("clean_cache_dir"):
                to_clean.append(Path(mg["clean_cache_dir"]))
            for wave_shards in waves:
                for sh in wave_shards:
                    if sh.get("out"):
                        to_clean.append(Path(sh["out"]))
            for c_path in to_clean:
                if not c_path.is_dir():
                    continue
                c_res = c_path.resolve()
                if c_res != merged_res and c_res not in merged_res.parents:
                    shutil.rmtree(c_path, ignore_errors=True)
                    removed += 1
            if removed:
                print(f"[fitq quantize] cleaned up {removed} sensitivity transient dir(s) after verifying {sens_p}", flush=True)
    return merge_rc


def atomic_hash_torch_save(obj: Any, dst_path: Path, *, tmp_path: Path | None = None) -> str:
    """Save ``obj`` via ``torch.save`` while hashing bytes in-memory, then atomically replace ``dst_path``."""
    import torch

    dst = Path(dst_path)
    tmp = Path(tmp_path) if tmp_path is not None else dst.with_name(dst.name + ".tmp")
    h = hashlib.sha256()

    class _HashWriter:
        def __init__(self, fh):
            self._f = fh
        def write(self, b):
            h.update(b)
            return self._f.write(b)
        def flush(self):
            return self._f.flush()
        def tell(self):
            return self._f.tell()

    with open(tmp, "wb") as fh:
        torch.save(obj, _HashWriter(fh))
    os.replace(tmp, dst)
    return h.hexdigest()
