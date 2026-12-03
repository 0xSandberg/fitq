# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""t2: unified V=4 low-bit SyAv 2.0-bit code (shared K_T2 constant table).

Specification:
  - Shares K_T2 = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED),
    exact 3-op SyAv formula: r1 = x * K_T2[t & 3]; r = (r1 & 0x87878787) * 0x11 + r1,
    and exact centre = 32347 / 256 = 126.35546875.
  - Geometry: V=4, L=32, kS=8, W=16 words/tile (phase period 4).
  - Unit: a_opt = 1.0428, SD = 55.50307227852216, unit = a_opt / SD.
  - Efforts: 1x = e1 = keep 2048 (also supports keep<N> overrides).
"""
NAME = "t2"
RATES = (2.0,)
EFFORTS = {
    "1x": (2048, 1.0428),
    "e1": (2048, 1.0428),
}
DEFAULT_EFFORT = "1x"
MU = 126.35544550418854
SD = 55.50307227852216
ES5 = {
    2.0: dict(L=32, kS=8, K=(0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED), C2=0, M1=0x87878787, M2=0, R=0,
              ADD="r1"),
}


def _cfg(rate):
    return dict(kS=ES5[float(rate)]["kS"], V=4)


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    return dict(signed=False, centre=round(256 * MU) / 256, unit=a / SD, keep=keep, scale="row")
