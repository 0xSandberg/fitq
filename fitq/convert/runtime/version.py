# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Which converter made an output (review gap 7). Torch-free: converter/deploy.sh runs it on the Mac.

A deployed copy has no git: `converter/deploy.sh` writes `COMMIT` beside `fitq/` as JSON {commit, deployed,
package_sha256}; a git checkout (the repo) answers from git. Every output records `version()`: the .fitq file
(meta.converter = commit + dirty; no time, so identical inputs still give identical files), the work directory's
run.json (the whole COMMIT record) and the output statistics' manifest (commit).

dirty: in a deployed copy, the package on disk differs from the one deployed (an edit after deployment); in a git
checkout, uncommitted changes under converter/.

Converter and sampletext deploy TOGETHER (corpus-builder's package reads the converter's model settings files,
the converter imports corpus-builder's checker; an old sampletext beside new settings files fails). converter/deploy.sh
copies the same commit's sampletext/ into `sampletext_pkg/sampletext/` beside fitq/ (its own COMMIT = the commit) and
records `sampletext_commit` in COMMIT; sampletext_root() makes that copy the default and check_sampletext() refuses a
deployed converter any other sampletext commit. A git checkout is not checked (one tree).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
ROOT = HERE.parent
COMMIT_FILE = ROOT / "COMMIT"
SAMPLETEXT_DIR = ROOT / "sampletext_pkg"   # deploy.sh: the same commit's sampletext package (sampletext_pkg/sampletext)


def package_hashes(pkg: Path = HERE) -> dict:
    """sha256 of every .py / .cu file of the package and of the model settings files (models/*.json: they decide roles,
    groups and per-model recipe defaults), built extensions and caches excluded, keyed by the path relative to the
    package root."""
    out = {}
    for p in sorted(pkg.rglob("*")):
        code = p.suffix in (".py", ".cu") or (p.suffix == ".json" and p.parent.name == "models")
        if p.is_file() and code and "torch_ext" not in p.parts and "__pycache__" not in p.parts:
            out[str(p.relative_to(pkg.parent))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def package_digest(pkg: Path = HERE) -> str:
    return hashlib.sha256(json.dumps(package_hashes(pkg), sort_keys=True).encode()).hexdigest()


def deploy_record() -> dict | None:
    """The COMMIT record of a deployed copy, None in a git checkout."""
    if not COMMIT_FILE.exists():
        return None
    try:
        d = json.loads(COMMIT_FILE.read_text())
    except json.JSONDecodeError:
        raise RuntimeError(f"{COMMIT_FILE} is not a deploy record (deploy with converter/deploy.sh, never by hand)")
    if not isinstance(d, dict) or not {"commit", "deployed", "package_sha256"} <= set(d):
        raise RuntimeError(f"{COMMIT_FILE} lacks commit / deployed / package_sha256 (deploy with converter/deploy.sh)")
    return d


def version() -> dict:
    """{commit, dirty} of this converter: deploy record (COMMIT), else git checkout, else installed package version."""
    d = deploy_record()
    if d is not None:
        return {"commit": d["commit"], "dirty": package_digest() != d["package_sha256"]}
    if (ROOT / ".git").exists():
        try:
            c = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
            s = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "."], capture_output=True, text=True,
                               check=True)
            return {"commit": c.stdout.strip(), "dirty": bool(s.stdout.strip())}
        except (OSError, subprocess.CalledProcessError):
            pass
    try:
        import importlib.metadata
        pkg_ver = importlib.metadata.version("fitq")
        return {"commit": f"v{pkg_ver}", "dirty": False}
    except Exception:
        return {"commit": f"pkg-{package_digest()[:12]}", "dirty": False}


def sampletext_root(given=None) -> Path | None:
    """The directory holding the ``sampletext`` / ``fitq.text`` package for this converter:
    ``given`` (--sampletext-root), else the deployed copy (SAMPLETEXT_DIR), else the installed
    ``fitq`` package root when ``fitq.text.corpus.check`` is importable, else None."""
    if given is not None:
        return Path(given)
    if (SAMPLETEXT_DIR / "sampletext").is_dir():
        return SAMPLETEXT_DIR
    try:
        import fitq.text.corpus.check as _chk
        return Path(_chk.__file__).resolve().parents[3]
    except ImportError:
        return None


def check_sampletext(root) -> None:
    """A deployed converter runs only with the sampletext of its own commit (the deploy record's sampletext_commit =
    <root>/sampletext/COMMIT); RuntimeError otherwise. A git checkout: no check."""
    d = deploy_record()
    if d is None:
        return
    need = d.get("sampletext_commit")
    if not need:
        raise RuntimeError(f"{COMMIT_FILE}: this converter copy was deployed without its sampletext (deploy record "
                           f"has no sampletext_commit); redeploy with converter/deploy.sh, which carries sampletext_pkg")
    f = Path(root) / "sampletext" / "COMMIT"
    have = f.read_text().strip() if f.exists() else None
    if have != need:
        raise RuntimeError(f"converter {d['commit'][:12]} runs only with sampletext {need[:12]} (deployed with it in "
                           f"{SAMPLETEXT_DIR}); {f} holds {have or 'no commit record'}: converter and sampletext are "
                           f"deployed together (converter/deploy.sh)")


if __name__ == "__main__":   # python3 -m fitq.convert.runtime.version digest DIR
    import sys
    if sys.argv[1:2] == ["digest"]:
        print(package_digest(Path(sys.argv[2]).resolve() / "fitq"))
    else:
        print(json.dumps(dict(version(), deploy=deploy_record())))
