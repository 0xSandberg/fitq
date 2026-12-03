# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""t5 (FITQ 1.0 Option 2): unified zero-dp4a V=4 split-trellis 5.0-bit code (Q3 coarse + 3-bit planar fine).

Locked in FITQ 1.0 Option 2 (K_FITQ10 shared constant table; zero Q4 anywhere):
  - Coarse sub-stream: L=32, kS_c=8 bits/step, tail-biting MSB-first (W_c=16 words/tile),
    Q3 SWAR kernel (2 muls): A = x * K0[t & 3], B = x * K1[t & 3],
    c = (A & 0x0F0F0F0F) + ((A>>4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)  (0..45)
  - Fine sub-stream: f_bits=3 uncoded planar bits/weight (W_f=24 words/tile, 8 steps per 3 words),
    f in 0..7 per byte lane.
  - Value word: r = 4 * c + 7 * f  (0..229, exact byte-lane, zero cross-byte carry; all-zero stream -> all-zero q)
  - Total stream: V=4, kS = kS_c + 4*f_bits = 20 bits/step, W = 40 words/tile (exact W_c + W_f).
  - Exact uniform centre = 114.5 (29312/256), sd_exact = 35.738634557016866, a_opt = 1.18,
    unit_f32 = 0.033017490059137344 (0x3D073D59). Standard e=1 keep = 1024.
"""
NAME = "t5"
RATES = (5.0,)
EFFORTS = {
    "1x": (1024, 1.18),
    "2x": (2048, 1.18),
    "e1": (1024, 1.18),
}
DEFAULT_EFFORT = "1x"
MU = 114.5
SD = 35.738634557016866
UNIT_F32 = 0.033017490059137344   # fp32 0x3D073D59
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
SPLIT = {
    5.0: dict(L=32, kS_c=8, f_bits=3, kS=20, V=4, is_q2=0, sc=4, delta=7, K0=K0, K1=K1),
}


def _cfg(rate):
    h = SPLIT[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.18 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
