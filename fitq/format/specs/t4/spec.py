# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""t4: unified zero-dp4a V=4 split-trellis 4.0-bit code (Q3 coarse + 2-bit planar fine).

Specification (K_FITQ10 shared constant table):
  - Coarse sub-stream: L=32, kS_c=8 bits/step, tail-biting MSB-first (W_c=16 words/tile),
    Q3 SWAR kernel: A = x * K0[t & 3], B = x * K1[t & 3],
    c = (A & 0x0F0F0F0F) + ((A>>4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)  (0..45)
  - Fine sub-stream: f_bits=2 uncoded planar bits/weight (W_f=16 words/tile, 4 steps/word),
    f = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303  (0..3)
  - Value word: r = 1 * c + 4 * f  (0..57, exact byte-lane, zero cross-byte carry; all-zero stream -> all-zero q)
  - Total stream: V=4, kS = kS_c + 4*f_bits = 16 bits/step, W = 32 words/tile (exact W_c + W_f).
  - Exact uniform centre = 28.5 (7296/256), sd_exact = 9.151502608861563, a_opt = 1.10,
    unit_f32 = 0.12019883841276169 (0x3DF62ACF). Standard e=1 keep = 1024 (1.0088x of k=2048 on FN448).
"""
NAME = "t4"
RATES = (4.0,)
EFFORTS = {
    "1x": (1024, 1.1),
    "2x": (2048, 1.1),
    "e1": (1024, 1.1),
}
DEFAULT_EFFORT = "1x"
MU = 28.5
SD = 9.151502608861563
UNIT_F32 = 0.12019883841276169   # fp32 0x3DF62ACF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
SPLIT = {
    4.0: dict(L=32, kS_c=8, f_bits=2, kS=16, V=4, is_q2=0, sc=1, delta=4, K0=K0, K1=K1),
}


def _cfg(rate):
    h = SPLIT[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.1 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
