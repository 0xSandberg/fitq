# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tail-biting bitshift-trellis codes on 16 x 16 tiles: the tile quantiser shared by every packed code (the pm codes of
enc/pmvit.py plug into it).

A row whose fp16 RMS scale is 0 or not finite is a hard error naming the tensor; the encoder's states of every tile are
kept (`last_states`) so the file writer stores the exact searched path.

Trellis: state s in [0, 2^L); each step shifts in kS bits, s' = ((s << kS) | c) mod 2^L; a 16 x 16 tile, flattened
row-major, is n = 256 / V steps of V weights; tail-biting (QTIP Alg. 4): pass 1 on the sequence rolled by
n/2 fixes the overlap group, pass 2 constrains start = end to it.
"""
from __future__ import annotations

import torch

from fitq.convert.runtime.clock import packing_timer
from fitq.convert.quantizers import BitCount, Quantizer, fp16_round


class _TileTrellisQuantizer(Quantizer):
    """16 x 16 tiles (row-major flattened, n * V = 256) = one tail-biting trellis sequence each = one lane stream of
    the file; LDLQ block = 16 input columns; fp16 RMS scale per row (one group = the whole row).

    After every quantize() call `last_states` holds the states [ntiles, n] (int64) of the tiles of that call in the
    order of `_tiles` (row-block major), and `s` the row scales used."""

    multi_block = True
    tr = tc = 16
    block_cols = 16
    group = "row"
    row_separable = True

    def __init__(self, tensor_name: str = "?"):
        self.code = None
        self.tensor_name = tensor_name
        self.last_states = None

    def batch_key(self):
        """Canonical value-equality key for lockstep batching across quantizer instances."""
        bk = getattr(self, "_batch_key", None)
        if bk is not None:
            return bk
        code = getattr(self, "code", None)
        if code is not None and all(
            hasattr(code, attr) for attr in ("L", "kS", "V", "mode", "keep", "unit", "centre", "end", "kernel")
        ):
            pm = code
            return (
                "fitq_pm",
                int(pm.L),
                int(pm.kS),
                int(pm.V),
                pm.mode,
                int(pm.keep),
                float(pm.unit),
                float(pm.centre),
                pm.end,
                pm.kernel,
            )
        return type(self)

    def _make_code(self, device):
        raise NotImplementedError

    def fit(self, W, H):
        n_out, n_in = W.shape
        if n_out % self.tr or n_in % self.tc:
            raise ValueError(f"{self.tensor_name}: shape {tuple(W.shape)} is not a multiple of 16 x 16 "
                             f"(no padding, no tail shapes)")
        self.code = self._make_code(W.device)
        assert (self.tr * self.tc) % self.code.V == 0
        self.n = self.tr * self.tc // self.code.V

    def fit_group(self, Wg, g0, *, scale_segments: list[tuple[str, int]] | None = None):
        from fitq.convert.enc import pmvit
        from fitq.format.tables import SCALE_FLOOR

        rms = Wg.pow(2).mean(1, keepdim=True).sqrt()
        s_raw = fp16_round(rms)
        nz = (Wg != 0).any(dim=1, keepdim=True)
        floored_nz = (s_raw == 0) & nz
        s = torch.where(s_raw == 0, torch.full_like(s_raw, SCALE_FLOOR), s_raw)
        bad = ~torch.isfinite(s) | (s <= 0)
        ctx = pmvit.current_deferred_status()
        if ctx is not None:
            if scale_segments is not None:
                ctx.record_scale_many(scale_segments, bad)
            else:
                ctx.record_scale(self.tensor_name, bad)
            self._has_floored_nz = None
        else:
            if bool(bad.any()):
                if scale_segments is not None:
                    o = 0
                    for tname, nrows in scale_segments:
                        sub = bad[o:o + nrows]
                        o += nrows
                        if bool(sub.any()):
                            r = sub.flatten().nonzero().flatten()[:8].tolist()
                            raise ValueError(
                                f"{tname}: row scale not representable in fp16 (overflow or non-finite) for "
                                f"{int(sub.sum())} row(s), first rows {r} of this call"
                            )
                r = bad.flatten().nonzero().flatten()[:8].tolist()
                raise ValueError(f"{self.tensor_name}: row scale not representable in fp16 (overflow or non-finite) for "
                                 f"{int(bad.sum())} row(s), first rows {r} of this call")
            self._has_floored_nz = bool(floored_nz.any())
        self.s = s
        self._floored_nz = floored_nz

    def _tiles(self, Wb):  # [out, cols] (cols multiple of tc) -> [ntiles, n, V]
        n_out, c = Wb.shape
        t = Wb.reshape(n_out // self.tr, self.tr, c // self.tc, self.tc).permute(0, 2, 1, 3)
        return t.reshape(-1, self.n, self.code.V)

    def _untile(self, X, n_out, c):
        t = X.reshape(n_out // self.tr, c // self.tc, self.tr, self.tc).permute(0, 2, 1, 3)
        return t.reshape(n_out, c)

    def quantize(self, Wb, b0):
        return type(self).quantize_many([self], [Wb], [b0])[0]

    @classmethod
    def quantize_many(cls, qs, Wbs, b0s):
        """quantize() of blocks of several matrices (quantisers of this class = one code) in one encoder call over
        all their tiles: each tile is its own sequence, so every block gets the tiles quantize() alone gives it
        (lockstep one-sided LDLQ). Sets every quantiser's last_states."""
        Xs = [q._tiles(Wb / q.s) for q, Wb in zip(qs, Wbs)]
        X = torch.cat(Xs) if len(Xs) > 1 else Xs[0]
        code, n = qs[0].code, qs[0].n
        out = torch.empty_like(X)
        sts = torch.empty(X.shape[0], X.shape[1], dtype=torch.int64, device=X.device)
        # sequences per Viterbi call: as many as fit 2 GiB of back-pointers (does not change the result)
        bs = max(1, (2 << 30) // code.bp_bytes_per_seq(n))
        for i in range(0, X.shape[0], bs):
            with packing_timer(X.device):   # the conversion clock's 'packing' phase
                st = code.encode(X[i:i + bs], True)
            sts[i:i + bs] = st
            out[i:i + bs] = code.decode(st)
        from fitq.convert.enc import pmvit
        from fitq.format.tables import SCALE_FLOOR

        ctx = pmvit.current_deferred_status()
        fnz_list = []
        for q in qs:
            fnz = getattr(q, "_floored_nz", None)
            fnz_list.append(fnz if (fnz is not None and fnz.shape == q.s.shape) else None)
        res, o = [], 0
        for q, Wb, Xq in zip(qs, Wbs, Xs):
            t = Xq.shape[0]
            q.last_states = sts[o:o + t]
            res.append(q._untile(out[o:o + t], *Wb.shape) * q.s)
            o += t
        if ctx is not None:
            # Deferred path: NEVER sync host per block/wavefront; evaluate amp on GPU and defer to ctx.flush().
            chk = [
                (q, Wb, q_out, fnz)
                for q, Wb, q_out, fnz in zip(qs, Wbs, res, fnz_list)
                if fnz is not None and getattr(q, "_has_floored_nz", None) is not False
            ]
            if chk:
                if len(chk) == 1:
                    q0, wb0, qo0, fnz0 = chk[0]
                    w64 = wb0.double()
                    q64 = qo0.double()
                    ref_sq = w64.pow(2).sum(dim=1, keepdim=True)
                    err_sq = (q64 - w64).pow(2).sum(dim=1, keepdim=True)
                    amp = fnz0 & (ref_sq > 0) & (err_sq > ref_sq)
                    ctx.record_scale_floor_amp(q0.tensor_name, amp)
                elif all(x[1].shape[1] == chk[0][1].shape[1] for x in chk):
                    wb_all = torch.cat([x[1] for x in chk], dim=0)
                    qo_all = torch.cat([x[2] for x in chk], dim=0)
                    fnz_all = torch.cat([x[3] for x in chk], dim=0)
                    w64 = wb_all.double()
                    q64 = qo_all.double()
                    ref_sq = w64.pow(2).sum(dim=1, keepdim=True)
                    err_sq = (q64 - w64).pow(2).sum(dim=1, keepdim=True)
                    amp_all = fnz_all & (ref_sq > 0) & (err_sq > ref_sq)
                    ctx.record_scale_floor_amp_many([(x[0].tensor_name, x[1].shape[0]) for x in chk], amp_all)
                else:
                    for q, Wb, q_out, fnz in chk:
                        w64 = Wb.double()
                        q64 = q_out.double()
                        ref_sq = w64.pow(2).sum(dim=1, keepdim=True)
                        err_sq = (q64 - w64).pow(2).sum(dim=1, keepdim=True)
                        amp = fnz & (ref_sq > 0) & (err_sq > ref_sq)
                        ctx.record_scale_floor_amp(q.tensor_name, amp)
        else:
            for q, Wb, q_out, fnz in zip(qs, Wbs, res, fnz_list):
                if fnz is None:
                    continue
                has_fnz = getattr(q, "_has_floored_nz", None)
                if has_fnz is False:
                    continue
                if has_fnz is None and not bool(fnz.any()):
                    continue
                w64 = Wb.double()
                q64 = q_out.double()
                ref_sq = w64.pow(2).sum(dim=1, keepdim=True)
                err_sq = (q64 - w64).pow(2).sum(dim=1, keepdim=True)
                amp = fnz & (ref_sq > 0) & (err_sq > ref_sq)
                if bool(amp.any()):
                    rows = amp.flatten().nonzero().flatten()[:8].tolist()
                    raise ValueError(
                        f"{q.tensor_name}: fp16 scale-floor (SCALE_FLOOR={SCALE_FLOOR:g}) amplified tiny non-zero "
                        f"row(s) to relative L2 error > 1.0 for {int(amp.sum())} row(s), first rows {rows} of this call"
                    )
        return res

    def bits(self, n_out, n_in):
        """Stored bits: the streams (kS bits per step) + one fp16 scale per row (signs are counted by the caller)."""
        return BitCount(n_out * n_in * self.code.kS // self.code.V, 16 * n_out)
