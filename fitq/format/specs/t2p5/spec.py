# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""t2p5: unified V=4 low-bit SyAv 2.5-bit code (shared K_T2 constant table).

Specification:
  - Shares t2's exact 4-constant table K_T2 = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED),
    exact 3-op SyAv formula: r1 = x * K_T2[t & 3]; r = (r1 & 0x87878787) * 0x11 + r1,
    and exact centre = 32347 / 256 = 126.35546875.
  - Geometry: V=4, L=32, kS=10, W=20 words/tile (phase period 4).
  - Unit: a_opt = 1.14, SD = 55.50307062459885, unit_f32 = 0.020539404824376106 (0x3CA84241).
  - Efforts: 1x = keep 512, 2x = keep 1024, 4x = keep 2048.
  - Dispatched in converter directly on pmfast32.cu kernel MODE 6 (ES5 ADD='r1', M1=0x87878787, C2=M2=R=0).
"""
NAME = "t2p5"
RATES = (2.5,)
EFFORTS = {
    "1x": (512, 1.14),
    "2x": (1024, 1.14),
    "4x": (2048, 1.14),
    "e1": (512, 1.14),
}
DEFAULT_EFFORT = "1x"
MU = 126.35544550418854
SD = 55.50307062459885
UNIT_F32 = 0.020539404824376106   # fp32 0x3CA84241
ES5 = {
    2.5: dict(L=32, kS=10, K=(0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED), C2=0, M1=0x87878787, M2=0, R=0,
              ADD="r1"),
}


def _cfg(rate):
    return dict(kS=ES5[float(rate)]["kS"], V=4)


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.14 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
