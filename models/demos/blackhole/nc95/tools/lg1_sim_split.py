# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LG1 (simulator-sized, TP2): where does a continuation prefill leave the cold prefill? A block subset with real
weights; the prompt is the corpus 'long' head. Arms: cold (one prefill of P tokens) and, per split a, a prefill of
[0, a) then the continuation to P on the same state (the prefix cache's own-lane path). Every block's mixer and FFN
output (as the model hands it on: TP partials when folded) and the final readout rows are recorded per pass with
the pass's start, and the rows at positions >= a are compared with cold's rows at the same positions: bitwise, or
the first differing (block, part) in block order with max |diff|.

The nc95 replay (post3b) shows continuations bitwise exactly when the start is a multiple of 64; GDP alone
(lg1_gdp_split) and DSA alone (lg1_dsa_split, host top-k) are bitwise at starts 32 / 64 / 96 / 128 on the simulator.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/lg1_sim_split.py --blocks 0 3 4 --p 160 --splits 96 128 100 --out x.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0, 3, 4])
    ap.add_argument("--p", type=int, default=160)
    ap.add_argument("--splits", type=int, nargs="*", default=[96, 128, 100])
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--device-topk", action="store_true", help="keep the device topk_large_indices (cards)")
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"][: a.p]
    out = {"args": vars(a), "load_start": load_avg(), "arms": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M

    if getattr(mesh, "nc95_mode", None) == "sim" and not a.device_topk:
        from models.demos.blackhole.nc95.tools.n7_dsa_prefill_check import host_topk

        ttnn.experimental.topk_large_indices = host_topk(ttnn, mesh)
    rec, cur = [], {}
    orig_block, orig_fused, orig_fwd = M.NC95Device.block, M.NC95Device._fused_block, M.NC95Device.forward_x

    def note(bi, pos, rows):
        cur["pos"], cur["bi"] = int(pos), bi
        cur["n"] = int(getattr(pos, "nreal", 0)) or rows

    def blk(self, bi, S, st, pos, *args, **kw):  # a block subset runs block() (no fused resid)
        note(bi, pos, int(tuple(S.shape)[-2]))
        return orig_block(self, bi, S, st, pos, *args, **kw)

    def fblk(self, bi, S, outs, st, pos, *args, **kw):
        note(bi, pos, int(tuple(S.shape)[-2]))
        return orig_fused(self, bi, S, outs, st, pos, *args, **kw)

    def fwd(self, x, st, pos, *args, **kw):
        note(None, pos, int(tuple(x.shape)[-2]))
        h = orig_fwd(self, x, st, pos, *args, **kw)
        rec.append(("out", None, int(pos), cur["n"], torch.stack(R.card_tensors(h))))
        return h

    class wrap:  # a recording proxy: calls are recorded, every attribute (new_state, ...) goes to the module
        def __init__(self, mod, part):
            self.__dict__["_m"], self.__dict__["_p"] = mod, part

        def __call__(self, *args, **kw):
            y = self._m(*args, **kw)
            rec.append((self._p, cur["bi"], cur["pos"], cur["n"], torch.stack(R.card_tensors(y))))
            return y

        def __getattr__(self, k):
            return getattr(self._m, k)

        def __setattr__(self, k, v):
            setattr(self._m, k, v)

    M.NC95Device.block, M.NC95Device._fused_block, M.NC95Device.forward_x = blk, fblk, fwd
    t_start = time.time()
    try:
        m = M.NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=False, load_head=True)
        for bi, L in m.layers.items():
            L["mixer"] = wrap(L["mixer"], "mixer")
            if L["ffn"] != "none":
                L["ffn_mod"] = wrap(L["ffn_mod"], "ffn")
        st = m.new_state()

        def run(arm, starts):
            rec.clear()
            m.reset_state(st)
            t0 = time.time()
            for b in starts + [a.p]:
                tok, _ = m.prefill(toks[:b], st)
            rows = {}  # (part, bi) -> {position: row tensor [cards, D]}
            for part, bi, p0, n, y in rec:
                y = y.reshape(y.shape[0], -1, y.shape[-1])
                d = rows.setdefault((part, bi), {})
                for r in range(n):
                    d[p0 + r] = y[:, r]
            print(arm, "passes", sorted({(p0, n) for _, _, p0, n, _ in rec}), "t0", tok, f"{time.time() - t0:.0f} s", flush=True)
            return rows, tok

        cold, t_cold = run("cold", [])
        order = sorted(cold, key=lambda k: (-1 if k[1] is None else k[1], k[0] != "mixer") if k[0] != "out" else (10**6, 0))
        for sp in a.splits:
            arm, t_arm = run(f"split{sp}", [sp])
            res = {"split": sp, "mod64": sp % 64, "front": sp % 32, "t0_equal": t_cold == t_arm, "parts": []}
            first = None
            for k in order:
                if k not in arm:
                    continue
                pos = [p for p in sorted(arm[k]) if p >= sp and p < a.p]
                A = torch.stack([cold[k][p] for p in pos])
                B = torch.stack([arm[k][p] for p in pos])
                diff = (A != B).reshape(len(pos), -1).any(-1)
                e = {"part": k[0], "block": k[1], "bitwise": not bool(diff.any())}
                if diff.any():
                    e.update(first_pos=pos[int(diff.nonzero()[0])], rows_differ=int(diff.sum()),
                             maxdiff=float((A - B).abs().max()), rel=float((A - B).abs().max() / A.abs().max()))
                    first = first or e
                res["parts"].append(e)
            res["first_diverging"] = first
            out["arms"][str(sp)] = res
            print(json.dumps({k: v for k, v in res.items() if k != "parts"}), flush=True)
            for e in res["parts"]:
                print("   ", json.dumps(e), flush=True)
    finally:
        out["wall_s"] = round(time.time() - t_start, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
