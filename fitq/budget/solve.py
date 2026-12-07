# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Width assignment under a byte budget.

  dp()        exact multiple-choice knapsack: minimise sum D[u][w] subject to fixed + sum bytes(u, w) <= budget,
              one width per unit from its allowed set (floors and fixed widths applied by the caller through the
              allowed sets). Costs above each unit's cheapest width are rounded UP to `quantum` bytes, so the result
              never exceeds the budget; with ~10^3 units and ~10^5 quanta it runs in seconds (numpy).
  greedy()    marginal damage per byte on each unit's lower convex hull (Lagrangian; the cross-check).
  exl3_rule() EXL3's promotion rule on our ladder: every unit starts at its base width; steps are taken one at a time
              in passes over the units ordered by (-priority, distance to the nearer end of the stack, layer); a
              priority tier is passed only once every unit above it is at the top of its ladder (this reproduces
              the published 3.18bpw_h6_ng8 pattern: all dense to the top first, then routed experts from the ends).
  uniform()   every unit at one width (or the nearest allowed).
"""
from __future__ import annotations

import numpy as np

# Width ladder ordering from narrowest to exact (matches fitq.budget.rules.OPTION2_LADDER)
ORDER: list[str] = ["2", "2.5", "3", "3.5", "4", "5", "6", "6p", "8", "exact"]
_ORDER_BITS: dict[str, float] = {
    "2": 2.0, "2.5": 2.5, "3": 3.0, "3.5": 3.5, "4": 4.0, "5": 5.0, "6": 6.0, "6p": 6.0, "8": 8.0, "exact": 16.0,
}


def _width_sort_key(w: str) -> tuple[float, int, str]:
    if w in _ORDER_BITS:
        return (_ORDER_BITS[w], ORDER.index(w), w)
    try:
        return (float(w), 50, w)
    except ValueError:
        return (99.0, 99, w)


def _ladder(allowed) -> list:
    in_ord = [w for w in ORDER if w in allowed]
    if len(in_ord) == len(allowed):
        return in_ord
    return sorted(allowed, key=_width_sort_key)


def dp(units: list, D: dict, cost, allowed: dict, budget: int, fixed: int, quantum: int | None = None) -> dict:
    """{uid: width} minimising sum D within the budget; cost(uid, w) -> bytes."""
    ids = [u.id for u in units]
    base = {i: min(cost(i, w) for w in allowed[i]) for i in ids}
    slack = budget - fixed - sum(base.values())
    if slack < 0:
        raise ValueError(f"budget {budget} below the cheapest assignment {fixed + sum(base.values())} "
                         f"(by {-slack} bytes)")
    if quantum is None:
        quantum = max(1, slack // 200_000)
    M = int(slack // quantum)
    INF = np.inf
    f = np.full(M + 1, INF)
    f[0] = 0.0
    choice = np.zeros((len(ids), M + 1), dtype=np.int8)
    opts = []
    for k, i in enumerate(ids):
        ws = _ladder(allowed[i])
        opts.append(ws)
        g = np.full(M + 1, INF)
        for j, w in enumerate(ws):
            q = -(-(cost(i, w) - base[i]) // quantum)
            if q > M:
                continue
            cand = np.full(M + 1, INF)
            cand[q:] = f[:M + 1 - q] + D[i][w]
            better = cand < g
            g[better] = cand[better]
            choice[k][better] = j
        f = g
    jbest = int(np.argmin(f))
    if not np.isfinite(f[jbest]):
        raise ValueError("no feasible assignment")
    out = {}
    j = jbest
    for k in range(len(ids) - 1, -1, -1):
        i = ids[k]
        w = opts[k][choice[k][j]]
        out[i] = w
        j -= -(-(cost(i, w) - base[i]) // quantum)
    assert j == 0, j
    return out


def greedy(units: list, D: dict, cost, allowed: dict, budget: int, fixed: int) -> dict:
    """start at the cheapest width; repeatedly take the hull step with the best damage drop per byte that fits"""
    cur, hull = {}, {}
    for u in units:
        ws = sorted(_ladder(allowed[u.id]), key=lambda w: (cost(u.id, w), D[u.id][w]))
        pts = []
        for w in ws:                       # lower convex hull of (bytes, damage), damage decreasing
            c, d = cost(u.id, w), D[u.id][w]
            if pts and d >= pts[-1][2]:
                continue
            while len(pts) >= 2:
                (c1, _, d1), (c2, _, d2) = pts[-2], pts[-1]
                if (d1 - d2) * (c - c2) <= (d2 - d) * (c2 - c1):
                    pts.pop()
                else:
                    break
            pts.append((c, w, d))
        hull[u.id] = pts
        cur[u.id] = 0
    used = fixed + sum(hull[i][0][0] for i in hull)
    while True:
        best, bi = 0.0, None
        for i, pts in hull.items():
            k = cur[i]
            if k + 1 < len(pts):
                dc = pts[k + 1][0] - pts[k][0]
                if used + dc <= budget:
                    gain = (pts[k][2] - pts[k + 1][2]) / max(dc, 1)
                    if gain > best:
                        best, bi = gain, i
        if bi is None:
            break
        k = cur[bi]
        used += hull[bi][k + 1][0] - hull[bi][k][0]
        cur[bi] = k + 1
    return {i: hull[i][cur[i]][1] for i in hull}


def exl3_rule(units: list, cost, allowed: dict, budget: int, fixed: int, base: dict, priority: dict,
              n_layers: int, top: dict | None = None) -> dict:
    """EXL3-style promotion (see module doc). base[uid] = start width; top[uid] = highest width the rule may use
    (default: the highest allowed packed width, never exact)."""
    lad = {u.id: [w for w in _ladder(allowed[u.id]) if w != "exact"] for u in units}
    for u in units:            # a unit fixed outside the ladder (e.g. exact by decision) stays where it is
        if base[u.id] not in lad[u.id]:
            lad[u.id] = [base[u.id]]
    cur = {u.id: lad[u.id].index(base[u.id]) for u in units}
    tops = {u.id: lad[u.id].index((top or {}).get(u.id, lad[u.id][-1])) for u in units}
    used = fixed + sum(cost(u.id, lad[u.id][cur[u.id]]) for u in units)
    if used > budget:
        raise ValueError(f"base assignment {used} exceeds the budget {budget}")

    def dist(u):
        return min(u.layer, n_layers - 1 - u.layer)

    tiers = sorted({priority[u.role] for u in units}, reverse=True)
    for t in tiers:
        tier = sorted([u for u in units if priority[u.role] == t], key=lambda u: (dist(u), u.layer, u.id))
        while True:
            moved = False
            for u in tier:
                k = cur[u.id]
                if k >= tops[u.id]:
                    continue
                dc = cost(u.id, lad[u.id][k + 1]) - cost(u.id, lad[u.id][k])
                if used + dc <= budget:
                    cur[u.id] = k + 1
                    used += dc
                    moved = True
            if not moved:
                break
    return {u.id: lad[u.id][cur[u.id]] for u in units}


def uniform(units: list, allowed: dict, width: str) -> dict:
    out = {}
    for u in units:
        lad = _ladder(allowed[u.id])
        out[u.id] = width if width in lad else min(lad, key=lambda w: abs(ORDER.index(w) - ORDER.index(width)))
    return out


def predicted(D: dict, a: dict) -> float:
    """The plan's predicted damage. A unit at a width its table has no row for is refused, never priced 0
    (a missing row is an unavailable option until measured)."""
    miss = [(u, w) for u, w in a.items() if w not in D[u]]
    if miss:
        raise ValueError(f"no damage row (never priced 0): {len(miss)} unit(s) at a width without a row, e.g. "
                         + ", ".join(f"{u}@{w}" for u, w in miss[:5]))
    return float(sum(D[u][w] for u, w in a.items()))
