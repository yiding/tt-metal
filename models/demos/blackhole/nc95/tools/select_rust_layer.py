# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dsa_select's own selection (tt/fused/dsa_select/rust.pool_rows) in the attention layer (DSALayer.attend_selected and lanes_attend_rows, paged,
with random keys): scores, selection and attention, against the same without the kernel, as for a form that it refuses, where the top-k's ids
come from the host, in the order that the kernel has to give for these scores. So the attention's output has to be the same bit for bit, on each
card. Above 65,536 positions blocks may order equal scores in another way, so there it takes positions below, or --unsorted.

The ids that the attention gets are compared too, and that their marks are one tail, which sparse_sdpa needs: it looks for the
first mark by bisection. Without the sort the marks of a row with less than 2048 keys are anywhere, so --unsorted moves these
rows to 2047 and on. (select_rust_check.py has the short rows.)

The control: with two lanes' page views swapped the output has to differ.

Simulator: --unsorted (it can't sort: both sides then have the first chunk's numbers).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 QWEN38_TP=1 \
        python models/demos/blackhole/nc95/tools/select_rust_layer.py --unsorted --out r.json
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.select_rust_check import unsorted
from models.demos.blackhole.nc95.tt import runtime as RT

HD, IHD, HQ, S = 256, 128, 4, 262144
# rows, the lanes' first positions. one: attend_selected
CASES = {
    "one1": (1, [9000]),
    "one3": (3, [2046]),
    "l2": (3, [8111, 1000]),
    "l3": (3, [30000, 2045, 8190]),
    "l4": (3, [2545, 33000, 100, 8000]),
    "e4": (1, [2047, 5000, 10, 16384]),
    "deep": (3, [70000, 1000]),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--unsorted", action="store_true", help="for the simulator")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if not a.unsorted and "deep" in a.cases:
        a.cases.remove("deep")
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
    from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA
    from models.demos.blackhole.nc95.tt.fused.dsa_select import deal as D
    from models.demos.blackhole.nc95.tt.fused.dsa_select import rust as SR
    from models.demos.blackhole.nc95.tt.ops import Ops

    SR.helper()
    res = {"args": vars(a), "load": load_avg(), "cases": [], "error": None}
    mesh = RT.open_mesh(a.tp)
    real_run, real_topk, real_rows = SR.run, DS.topk, SR.pool_rows
    if a.unsorted:
        SR.run = functools.partial(real_run, defines=[("unsorted", "1")])
    rep = ttnn.ReplicateTensorToMesh(mesh)
    g = torch.Generator().manual_seed(a.seed)

    def up(x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, device=mesh, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    asked = []  # the positions of the next calls of the top-k

    def topk_host(scores, bound):
        p = asked.pop(0)
        x = ttnn.to_torch(ttnn.get_device_tensors(scores)[0]).view(torch.int16)[0, 0]
        same = torch.arange(D.K * D.BLOCK * 4 // D.K)  # no page table yet: that is page_rows.translate's
        ids = torch.stack([unsorted(x[r], p + r, same) if a.unsorted else D.in_order(x[r], p + r) for r in range(len(x))])
        return up(ids.view(1, 1, len(x), D.K), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    DS.topk = topk_host
    given, real_attend, real_lanes = [], SA.attend, SA.attend_lanes  # the ids of each call of the attention, all cards

    def ids_of(idxs):
        given.append([torch.cat([ttnn.to_torch(ttnn.get_device_tensors(i)[c]).to(torch.int64).view(-1, D.K) & D.NONE for i in idxs]) for c in range(a.tp)])

    def attend(q, idx, *x):
        ids_of([idx])
        return real_attend(q, idx, *x)

    def attend_lanes(q, idxs, *x):
        ids_of(idxs)
        return real_lanes(q, idxs, *x)

    SA.attend, SA.attend_lanes = attend, attend_lanes

    class _Ops:
        bf16 = staticmethod(Ops.bf16)
        f32 = staticmethod(Ops.f32)

    layer = DSA.DSALayer.__new__(DSA.DSALayer)
    layer.ops, layer.topk, layer.Hq, layer.hd = _Ops, 2048, HQ, HD
    try:
        for name in a.cases:
            R, pos = CASES[name]
            if a.unsorted:
                pos = [max(p, D.K - 1) for p in pos]
            B, t0 = len(pos), time.perf_counter()
            pool = P.BlockPool(sum((p + R - 1) // D.K + 1 for p in pos) + 3, D.K, order=a.seed)
            for l, p in enumerate(pos):
                pool.assign(l, ((p + R - 1) // D.K + 1) * D.K)
            n, width = pool.nblocks * D.K, P.table_width(S // D.K)
            tab = torch.tensor(pool.table_rows(width), dtype=torch.int32).view(1, 1, P.TABLE_ROWS, width)
            table = up(tab, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            kvp = up(torch.randn(1, 1, n, 2 * HD, generator=g).bfloat16(), lay=ttnn.ROW_MAJOR_LAYOUT)
            ik = up(torch.randn(1, 1, n, IHD, generator=g).bfloat16())
            q, qi = up(torch.randn(1, 1, B * R, HQ * HD, generator=g)), up(torch.randn(1, 1, B * R, 512, generator=g))
            wts = up(torch.rand(1, 1, B * R, 4, generator=g) * 0.1, ttnn.float32)
            sts, dps = [], []
            for l, p in enumerate(pos):
                sts.append({"kvp": kvp, "ik": ik, "pv": P.PageView(table, l, D.K, S, width, pool)})
                f = up(torch.arange(p, p + R, dtype=torch.float32).view(1, 1, R, 1), ttnn.float32)
                dps.append(DSA.DevPos([up(torch.tensor([p + r], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT) for r in range(R)], None, S, pos_f=f, rt=(f, R, S)))
            lp = DSA.LanePos(dps, R)

            def out(select, views=sts):
                SR.pool_rows = select
                asked[:] = pos
                o = layer.attend_selected(q, qi, wts, views[0], dps[0]) if B == 1 else layer.lanes_attend_rows(q, qi, wts, views, lp)
                got = [ttnn.to_torch(x)[:, :, : B * R].contiguous().view(torch.int16) for x in ttnn.get_device_tensors(o)]
                ttnn.deallocate(o)
                return got, len(asked)

            given.clear()
            (on, left_on), (off, left_off) = out(real_rows), out(lambda *x: None)
            c = {"case": name, "rows": R, "positions": pos,
                 "equal": [torch.equal(x, y) for x, y in zip(on, off)], "topk_calls": [B - left_on, B - left_off],
                 "ids_equal": [torch.equal(x, y) for x, y in zip(*given[:2])],
                 "marks_at_the_end": all(bool(((x == D.NONE).int().diff(dim=1) >= 0).all()) for side in given[:2] for x in side)}
            if B > 1:
                same = lambda x, y: all(torch.equal(i, j) for i, j in zip(x, y))  # noqa: E731
                # Only the selection has the wrong pages
                c["swapped_differs"] = not same(out(lambda sc, i32, views, calls: real_rows(sc, i32, [views[1], views[0], *views[2:]], calls))[0], off)
            c["ok"] = all(c["equal"] + c["ids_equal"]) and len(c["equal"]) == len(c["ids_equal"]) == a.tp and c["marks_at_the_end"] and len(given) == (3 if B > 1 else 2) and c["topk_calls"] == [0, B] and c.get("swapped_differs", True)
            c["s"] = round(time.perf_counter() - t0, 1)
            res["cases"].append(c)
            print("LAYER", json.dumps(c), flush=True)
            for t in (table, kvp, ik, q, qi, wts):
                ttnn.deallocate(t)
    except Exception as e:  # noqa: BLE001 (recorded; exit 3)
        import traceback

        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        SR.run, DS.topk, SR.pool_rows, SA.attend, SA.attend_lanes = real_run, real_topk, real_rows, real_attend, real_lanes
        RT.close_mesh(mesh)
    res["ok"] = res["error"] is None and len(res["cases"]) == len(a.cases) and all(c["ok"] for c in res["cases"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("select_rust_layer ok", res["ok"], flush=True)
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
