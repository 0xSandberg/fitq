# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""t3p5 (FITQ 1.0 Option 2): unified zero-dp4a V=4 split-trellis 3.5-bit code (Q2 coarse + 2-bit planar fine).

Locked in FITQ 1.0 Option 2 (K_FITQ10 shared constant table; zero Q4 anywhere):
  - Coarse sub-stream: L=24, kS_c=6 bits/step, tail-biting MSB-first (W_c=12 words/tile),
    Q2 SWAR kernel (1 mul, zero K1): A = x * K0[t & 3],
    c = (A & 0x0F0F0F0F) + ((A>>4) & 0x0F0F0F0F)  (0..30)
  - Fine sub-stream: f_bits=2 uncoded planar bits/weight (W_f=16 words/tile, 4 steps/word),
    f = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303  (0..3)
  - Value word: r = 1 * c + 4 * f  (0..42, exact byte-lane, zero cross-byte carry; all-zero stream -> all-zero q)
  - Total stream: V=4, kS = kS_c + 4*f_bits = 14 bits/step, W = 28 words/tile (exact W_c + W_f).
  - Exact uniform centre = 21.0 (5376/256), sd_exact = 7.905694150420948, a_opt = 1.15,
    unit_f32 = 0.14546477794647217 (0x3E14F4B8). Standard e=1 keep = 1024.
"""
NAME = "t3p5"
RATES = (3.5,)
EFFORTS = {
    "1x": (1024, 1.15),
    "2x": (2048, 1.15),
    "e1": (1024, 1.15),
}
DEFAULT_EFFORT = "1x"
MU = 21.0
SD = 7.905694150420948
UNIT_F32 = 0.14546477794647217   # fp32 0x3E14F4B8
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
SPLIT = {
    3.5: dict(L=24, kS_c=6, f_bits=2, kS=14, V=4, is_q2=1, sc=1, delta=4, K0=K0, K1=K1),
}


def _cfg(rate):
    h = SPLIT[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.15 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
