# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Guarded switch of a running conversion to a newer converter whose only changes are reviewed bit-search kernels
proven to give identical output, plus this switch mechanism itself.

A work directory written by an earlier tree is accepted (accept) only if its signature inputs differ from this
tree's in `package` (fitq source sha256 per file) and / or `kernels` (CUDA kernel source sha256 per kernel) alone,
and every differing file is named by an entry of the reviewed record (specs/search_swap.json) with `from` = the run's
own sha (its state.json inputs) and `to` = this tree's sha; every entry used carries its proof (kind 'kernel': proof
paths and states-equal counts on real tiles and on one whole real layer, equal = total > 0; kind 'mechanism': proof
paths). Every other signature input must be equal, except the kernel plan inside a code description (which search
kernel runs it), allowed to change only for a code named by a used kernel entry. The run keeps its original
signature; the switch is recorded in state.json and the file's meta ('search_swap').

A resume (lead or worker) additionally needs a switch-over proof on THIS run's own data (check_proof): tools
swap_check.py re-rounds finished parts of a layer still open at the pause with this tree (fitq.convert.driver --swap-verify)
and compares them with the run's saved parts; the proof names the run's signature and this tree's hashes, and covers
at least one code of every kernel entry used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

RECORD = Path(__file__).resolve().parents[2] / "format" / "specs" / "search_swap.json"
FORMAT, PROOF_FORMAT = "fitq-search-swap/1", "fitq-swap-proof/1"
SWAPPABLE = ("package", "kernels")


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def load_record(path=None) -> dict:
    r = json.loads(Path(path or RECORD).read_text())
    if r.get("format") != FORMAT:
        raise SystemExit(f"{path or RECORD}: format {r.get('format')!r}, expected {FORMAT}")
    return r


def proof_ok(entry: dict) -> list:
    """reasons an entry's own proof is not complete ([] = complete)"""
    p, why = entry.get("proof") or {}, []
    if not p.get("paths"):
        why.append("no proof paths")
    if entry.get("kind") == "kernel":
        for k in ("tiles", "layer"):
            c = p.get(k) or {}
            if not (isinstance(c.get("equal"), int) and c.get("equal") == c.get("total") and c["equal"] > 0):
                why.append(f"proof {k}: states equal {c.get('equal')} of {c.get('total')}")
        if not entry.get("codes"):
            why.append("no codes named (the switch-over check needs them)")
    elif entry.get("kind") != "mechanism":
        why.append(f"kind {entry.get('kind')!r} (kernel | mechanism)")
    return why


def _code(c):
    """a code name in its registered (new) spelling: the reviewed record (specs/search_swap.json) names codes by their
    old names, a run's code descriptions carry either (codes.PUBLIC_NAME)"""
    from fitq.format.codes import PUBLIC_NAME
    return PUBLIC_NAME.get(c, c)


def plans(x, out=None) -> dict:
    """{code@keep: set of kernel plans} of every code description (CodeChoice.describe: 'code', 'keep',
    'kernel_plan') inside x: the recipe's width-map choices, the run's code, role / drafting / head codes"""
    out = {} if out is None else out
    if isinstance(x, dict):
        if "code" in x and "kernel_plan" in x:
            out.setdefault(f"{_code(x['code'])}@{x.get('keep')}", set()).add(_canon(x["kernel_plan"]))
        for v in x.values():
            plans(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            plans(v, out)
    return out


def strip_plans(x):
    """x without the kernel plan of its code descriptions (the plan names the search kernel: what a swap changes)"""
    if isinstance(x, dict):
        return {k: strip_plans(v) for k, v in x.items() if not (k == "kernel_plan" and "code" in x)}
    if isinstance(x, list):
        return [strip_plans(v) for v in x]
    return x


def accept(old_inputs: dict, new_inputs: dict, record: dict) -> dict:
    """{ok, used: [entry names], files: {key: [from, to]}, plans: [code@keep], why: [...]}: may a run whose signature
    inputs are old_inputs continue on a tree whose inputs are new_inputs, under the record. A code description's kernel
    plan (e.g. a kernel swap inside recipe.width_map.choices)
    may differ only for a code named by a kernel entry that is used (its files differ); everything else compares with
    the plans removed."""
    why = [f"signature input {k} differs (only {' / '.join(SWAPPABLE)} may)" for k in sorted(set(old_inputs) | set(new_inputs))
           if k not in SWAPPABLE and _canon(strip_plans(old_inputs.get(k))) != _canon(strip_plans(new_inputs.get(k)))]
    files = {}
    for k in SWAPPABLE:
        o, n = old_inputs.get(k) or {}, new_inputs.get(k) or {}
        for f in sorted(set(o) | set(n)):
            if o.get(f) != n.get(f):
                files[f"{k}/{f}"] = [o.get(f), n.get(f)]
    used = []
    for key, (o, n) in files.items():
        hit = [e for e in record.get("swaps", []) if key in e.get("files", {})
               and e["files"][key].get("from") == o and e["files"][key].get("to") == n]
        if not hit:
            why.append(f"{key}: {o and o[:12]} -> {n and n[:12]} is not named by the record with these hashes")
        for e in hit:
            if e["name"] not in used:
                used.append(e["name"])
    for e in record.get("swaps", []):
        if e["name"] in used:
            why += [f"{e['name']}: {w}" for w in proof_ok(e)]
    po, pn = plans(old_inputs), plans(new_inputs)
    moved = sorted(k for k in set(po) | set(pn) if po.get(k) != pn.get(k))
    named = {_code(c) for e in record.get("swaps", []) if e["name"] in used and e.get("kind") == "kernel"
             for c in e.get("codes", [])}
    why += [f"kernel plan of {k} changes, but no used kernel entry names code {k.split('@')[0]}" for k in moved
            if k.split("@")[0] not in named]
    return dict(ok=not why and bool(files), used=used, files=files, plans=moved,
                why=why or ([] if files else ["nothing differs"]))


def tree_id(new_inputs: dict) -> dict:
    """this tree's identity in a switch-over proof: its package and kernel hashes (digests)"""
    return {k: hashlib.sha256(_canon(new_inputs.get(k)).encode()).hexdigest() for k in SWAPPABLE}


def check_proof(proof: dict, run_sig: str, new_inputs: dict, record: dict, used: list) -> list:
    """reasons a switch-over proof does not license this resume ([] = it does)"""
    why = []
    if proof.get("format") != PROOF_FORMAT:
        why.append(f"proof format {proof.get('format')!r}")
    if not proof.get("ok"):
        why.append("the switch-over check did not pass (a part differs or none was compared)")
    if proof.get("run_sig") != run_sig:
        why.append("the proof is for another run (signature differs)")
    if proof.get("tree") != tree_id(new_inputs):
        why.append("the proof was made with another tree (package / kernel hashes differ)")
    got = {_code(c) for c in proof.get("codes_equal") or []}
    for e in record.get("swaps", []):
        if e["name"] in used and e.get("kind") == "kernel" and not got & {_code(c) for c in e.get("codes", [])}:
            why.append(f"{e['name']}: no part with its codes {e['codes']} was re-rounded equal on this run's data")
    return why


def entry(record: dict, name: str) -> dict:
    return next(e for e in record["swaps"] if e["name"] == name)
