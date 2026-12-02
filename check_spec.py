#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ specification conformance checker (S2): extracts the C99 reference decoder
from FORMAT.md, compiles it with -std=c99 -O2 -Wall -Wextra -Werror, and verifies
all 19 test vectors (§6.8), the all-zero invariant, unknown-code refusal, and
planted pad-bit / ring-width fault controls.

Usage:
  python3 check_spec.py [FORMAT.md]
  python3 check_spec.py --plant-fault [FORMAT.md]   # planted 1-bit fault (must exit 1)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_SPEC = Path(__file__).resolve().parent / "FORMAT.md"
CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")
MADE_UP = ("t7", "t1", "T3", "t3 ", "unknown", "")
RULE_FAIL = {
    9: "an unknown code name was not refused by code_type_by_name",
    11: "all-zero invariant failed",
    12: "planted pad-bit or ring-width fault was not rejected by check_pad_bits",
}


def block(text: str, tag: str) -> str:
    m = re.search(rf"<!-- {tag}:begin -->\s*```[a-z]*\n(.*?)```\s*<!-- {tag}:end -->", text, re.S)
    if not m:
        sys.exit(f"FORMAT.md: block {tag} not found")
    return m.group(1)


def parse_vectors(txt: str) -> list[dict]:
    out, cur = [], None
    for line in txt.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "code":
            cur = dict(code=p[1], ring=int(p[3]) if len(p) > 3 and p[2] == "ring" else 256)
            out.append(cur)
        elif p[0] == "unit":
            cur["unit"] = p[1]
        elif p[0] == "srow":
            cur["srow"] = int(p[1], 16)
        elif p[0] == "words":
            cur.setdefault("words", []).extend(int(x, 16) for x in p[1:])
        elif p[0] in ("q[0:64]", "q[0:32]"):
            cur.setdefault("q", []).extend(int(x) for x in p[1:])
        elif p[0] == "sum":
            cur["sum"] = int(p[1])
        elif p[0] == "check":
            cur["check"] = int(p[1], 16)
        elif p[0] == "w[0:8]":
            cur["w"] = [int(x, 16) for x in p[1:]]
        else:
            sys.exit(f"vector line not understood: {line}")
    return out


def unit_c(u: str) -> str:
    kind, hx = u.split(":")
    if kind != "f32":
        sys.exit(f"unit {u}: expected f32:<hex>")
    return f"(double)u32f(0x{hx}u)"


def invariant_checks() -> list[str]:
    """C statements (exit 9, 11, 12) testing unknown-name refusal, all-zero invariant, and pad-bit faults."""
    out = []
    for bad_name in MADE_UP:
        out.append(f'  if (code_type_by_name("{bad_name}")) return 9;')
    for sc in CODES:
        out.append(
            f'  {{ static const uint32_t z[48] = {{0}}; c = code_type_by_name("{sc}"); decode_tile(c, z, q); '
            f'for (int i = 0; i < 256; i++) if (q[i] != 0) return 11; }}'
        )
    out += [
        '  { uint32_t bad[3] = {0}; bad[2] = 1u; if (check_pad_bits(code_type_by_name("t2p5"), bad, 32) == 0) return 12; }',
        '  { uint32_t bad[4] = {0}; bad[1] = 1u; if (check_pad_bits(code_type_by_name("t3p5"), bad, 32) == 0) return 12; }',
        '  { uint32_t bad[18] = {0}; bad[7] = 1u; if (check_pad_bits(code_type_by_name("t3p5"), bad, 160) == 0) return 12; }',
        '  { uint32_t bad[4] = {0}; if (check_pad_bits(code_type_by_name("t5"), bad, 16) == 0) return 12; }',
    ]
    return out


def check(spec_path: Path, plant_fault: bool = False) -> int:
    text = spec_path.read_text(encoding="utf-8")
    csrc = block(text, "spec-c")
    vecs = parse_vectors(block(text, "vectors"))
    if plant_fault:
        for v in vecs:
            if v["code"] == "t4" and v.get("ring") == 256:
                v["words"][0] ^= 1
                break
    tiles = sorted(v["code"] for v in vecs if v.get("ring") == 256)
    want_tiles = sorted(CODES)
    if tiles != want_tiles or not any(v.get("ring", 256) != 256 for v in vecs):
        sys.exit(f"vectors incomplete: tiles {tiles}, want {want_tiles}")

    main = [
        "#include <stdio.h>",
        "static float u32f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }",
        "int main(void) { uint8_t q[256]; const code_type *c; float x; uint32_t b;",
    ]
    for v in vecs:
        ws = ", ".join(f"0x{x:08X}u" for x in v["words"])
        n, nw = v["ring"], len(v["words"])
        main += [
            f'  c = code_type_by_name("{v["code"]}"); if (!c) return 2;',
            f"  if ({n} == 256 && {nw} != c->W) return 3;",
            f"  if ({n} % 32 || {nw} != ({n} / c->V * c->kS + 31) / 32) return 4;",
            f"  {{ static const uint32_t ww[{nw}] = {{{ws}}}; "
            f"if (check_pad_bits(c, ww, {n}) != 0) return 5; "
            + ("decode_tile(c, ww, q); }" if n == 256 else f"decode_ring(c, ww, {n}, q); }}"),
            f'  printf("{v["code"]}/{n}");',
            f"  for (int i = 0; i < {n}; i++) printf(\" %d\", q[i]);",
            '  printf(" |");',
        ]
        if "w" in v:
            main.append(
                f"  for (int i = 0; i < 8; i++) {{ x = packed_weight(c, q[i], {unit_c(v['unit'])}, "
                f"0x{v['srow']:04X}); memcpy(&b, &x, 4); printf(\" %08X\", b); }}"
            )
        main.append('  printf("\\n");')
    main += invariant_checks()
    main.append("  return 0; }")

    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / "spec.c", Path(d) / "spec"
        src.write_text(csrc + "\n" + "\n".join(main) + "\n", encoding="utf-8")
        r = subprocess.run(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(src)],
            capture_output=True,
            text=True,
        )
        if r.returncode:
            sys.exit(f"compile failed:\n{r.stderr}")
        res = subprocess.run([str(exe)], capture_output=True, text=True)
        if res.returncode in RULE_FAIL:
            print(f"S2 FAIL (rule {res.returncode}: {RULE_FAIL[res.returncode]})")
            return 1
        if res.returncode:
            sys.exit(f"vector shape check failed in the compiled program (exit {res.returncode})")
        lines = res.stdout.splitlines()

    if len(lines) != len(vecs):
        sys.exit(f"{len(lines)} result lines for {len(vecs)} vectors")

    fails = 0
    for v, line in zip(vecs, lines):
        name, rest = line.split(" ", 1)
        qs, ws = rest.split("|")
        q = [int(x) for x in qs.split()]
        w = [int(x, 16) for x in ws.split()]
        chk = sum((i + 1) * x for i, x in enumerate(q)) & 0xFFFFFFFF
        nq = min(64, len(q))
        ok = {f"q{nq}": q[:nq] == v["q"], "sum": sum(q) == v["sum"], "check": chk == v["check"]}
        if "w" in v:
            ok["w8"] = w == v["w"]
        fails += not all(ok.values())
        print(f"{name:22s} " + " ".join(f"{k}={'ok' if b else 'FAIL'}" for k, b in ok.items()))
    print("S2 PASS" if not fails else f"S2 FAIL ({fails} vectors)")
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify C99 reference decoder and test vectors in FORMAT.md")
    ap.add_argument("spec", nargs="?", type=Path, default=None, help="path to FORMAT.md (default: ./FORMAT.md)")
    ap.add_argument("--doc", type=Path, default=None, help="override spec markdown path")
    ap.add_argument("--plant-fault", action="store_true", help="plant 1-bit fault in t4 vector (must exit 1)")
    ap.add_argument("--public-10", action="store_true", help="no-op compatibility flag (public mode is default)")
    a = ap.parse_args()
    spec_path = a.doc or a.spec or DEFAULT_SPEC
    sys.exit(check(spec_path, plant_fault=a.plant_fault))
