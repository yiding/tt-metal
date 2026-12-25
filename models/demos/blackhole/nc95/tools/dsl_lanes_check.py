# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSL lanes check (simulator x2 or a card): the lanes step's DSA select path on the shared paged pool, the new form
(DSALayer.lanes_attend_rows: score rows by offset, one q pack / o unpack for every call, lane pairs through
sparse_sdpa with DSL2) against today's per-lane form (slices of q / qi / wts, attend_selected per lane, concat),
bitwise on every live row, per card.

Lanes sit in one pool with PERMUTED, interleaved blocks (BlockPool order = seed), each at its own position and key
bucket (N52 run-time width), row offsets l * R not tile aligned. Cases (lanes x rows, lane contexts):
  b2 / b3 / b4: 2-4 lanes x 3 verify rows; d4: 4 lanes x 1 row (the MTP draft / chain form);
  long: a lane at ~250k keys beside one at ~1k (--long; ~0.3 GB of pool per card).
Every lane's score output (search length + the scores below it) is also compared between the two forms. DS3 cases
(s2 / s3 / s4 / e4 / slong / slong4: lanes of one max context) run every lane's score in one program
(dsa_select.score_lanes) in the new form; the old form's per-lane score calls are the reference. A lane's pool holds
only the blocks its keys reach (max(2048, position + rows) rounded up), so the 262k lanes fit the simulator. --fake-topk (the simulator:
ttsim lacks topk_large_indices, tensix_sfpconfig instr_mod1=8): the top-k returns host-made ids per lane (random
logical rows below the lane's position, a sentinel tail), the same for both forms; the cards run the real top-k.
Controls: every lane's rows differ from every other lane's (the comparison can fail), and the new form with lanes
1 and 0 swapped in the page views differs.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python .../dsl_lanes_check.py --out r.json [--cases b2 b3 b4 d4 long] [--pairs 0|1]
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as RT

HD, IHD, HQ = 256, 128, 4

# case -> (rows per lane, [(lane rows (max context), first row position)])
CASES = {  # lane rows > 2048 (the select path needs a run-time width above the top-k)
    "b2": (3, [(2560, 1500), (4096, 4096 - 3)]),
    "b3": (3, [(4096, 2900), (2560, 900), (3072, 3072 - 3)]),
    "b4": (3, [(2560, 2545), (4096, 2100), (2560, 1000), (3072, 3000)]),
    "d4": (1, [(2560, 2047), (4096, 3000), (2560, 10), (3072, 2049)]),
    "long": (3, [(262144, 249000), (2560, 1000)]),
    # DS3 (one score program for every lane): lanes of one max context (one smax), so score_lanes applies
    "s2": (3, [(8192, 3000), (8192, 8189)]),
    "s3": (3, [(8192, 7000), (8192, 2100), (8192, 100)]),
    "s4": (3, [(8192, 2545), (8192, 4100), (8192, 1000), (8192, 8000)]),
    "e4": (1, [(8192, 2047), (8192, 5000), (8192, 10), (8192, 2049)]),
    "slong": (3, [(262144, 249000), (262144, 1000)]),
    "slong4": (3, [(262144, 8400), (262144, 33000), (262144, 122900), (262144, 249900)]),
    # DS3 A (live-row score compute): more rows per lane (every live SFPU vector pair of faces 0 and 1)
    "r5": (5, [(8192, 100), (8192, 7000), (8192, 2500)]),
    "r6": (6, [(8192, 3000), (8192, 6100)]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="*", default=["b2", "b3", "b4", "d4"])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=95)
    ap.add_argument("--pairs", type=int, default=None, help="force DSL2 lane pairs on (1) / off (0); default: as set")
    ap.add_argument("--fake-topk", action="store_true", help="host ids instead of topk_large_indices (simulator)")
    ap.add_argument("--old-live", type=int, default=None,
                    help="DS3 A: the old (per-lane) form's score compute: 0 = the full-tile path (NC95_DSA_SCORE_LIVE=0), "
                         "so the new form (as set) is checked against it; also zeroes 1/16 of the index keys and a head "
                         "of some query rows (exact +-0 raw products through relu)")
    a = ap.parse_args()
    out = {"args": vars(a), "load_start": load_avg(), "cases": []}
    mesh = RT.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
    from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA
    from models.demos.blackhole.nc95.tt.ops import Ops

    rec = {"scores": [], "ids": [], "lanes_calls": 0}
    real_score, real_topk = DS.score, DS.topk
    real_score_lanes = getattr(DS, "score_lanes", None)

    def keep(sc, bd):
        per = []
        for x, y in zip(ttnn.get_device_tensors(sc), ttnn.get_device_tensors(bd)):
            n = int(ttnn.to_torch(y).reshape(-1)[0])  # the search length: columns past it are not written (N52 rt)
            per.append(torch.cat([torch.tensor([n]), ttnn.to_torch(x)[..., :n].reshape(-1).view(torch.int16).to(torch.int64)]))
        rec["scores"].append(per)

    def score_rec(*args, **kw):
        sc, bd = real_score(*args, **kw)
        keep(sc, bd)
        return sc, bd

    def score_lanes_rec(*args, **kw):
        res = real_score_lanes(*args, **kw)
        rec["lanes_calls"] += 1
        for sc, bd in res:
            keep(sc, bd)
        return res

    def topk_fake(scores, bound):
        ids = rec["ids"][rec["k"] % len(rec["ids"])]
        rec["k"] += 1
        return ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)

    DS.score = score_rec
    if real_score_lanes is not None:
        DS.score_lanes = score_lanes_rec
    if a.fake_topk:
        DS.topk = topk_fake

    if a.pairs is not None and hasattr(SA, "LANE_PAIRS"):
        SA.LANE_PAIRS = bool(a.pairs)
    out["lane_pairs"] = getattr(SA, "LANE_PAIRS", None)

    class _Ops:
        bf16 = staticmethod(Ops.bf16)
        f32 = staticmethod(Ops.f32)

    layer = D.DSALayer.__new__(D.DSALayer)
    layer.ops, layer.topk, layer.Hq, layer.hd = _Ops, 2048, HQ, HD
    rep = ttnn.ReplicateTensorToMesh(mesh)
    g = torch.Generator().manual_seed(a.seed)
    ok_all = True
    t0 = time.time()

    def up(x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, device=mesh, mesh_mapper=rep,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def cards(t, rows):
        return [ttnn.to_torch(x)[:, :, :rows].contiguous().view(torch.int16) for x in ttnn.get_device_tensors(t)]

    try:
        for name in a.cases:
            R, lanes = CASES[name]
            B = len(lanes)
            ts = time.time()
            held = [min(S, -(-max(2048, p0 + R) // a.bs) * a.bs) for S, p0 in lanes]
            if max(S for S, _ in lanes) * B <= 65536:  # small: every lane holds its whole context (the swap control)
                held = [S for S, _ in lanes]
            pool = P.BlockPool(sum(h // a.bs for h in held) + 3, a.bs, order=a.seed)
            for l, h in enumerate(held):
                pool.assign(l, h)
            NBr = pool.nblocks * a.bs
            width = P.table_width(max(-(-S // a.bs) for S, _ in lanes))
            tab = torch.tensor(pool.table_rows(width), dtype=torch.int32).view(1, 1, P.TABLE_ROWS, width)
            table = up(tab, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            swapped = tab.clone()
            swapped[0, 0, [0, 1]] = swapped[0, 0, [1, 0]]
            table_sw = up(swapped, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            kvp = up(torch.randn(1, 1, NBr, 2 * HD, generator=g).bfloat16(), lay=ttnn.ROW_MAJOR_LAYOUT)
            ik_h = torch.randn(1, 1, NBr, IHD, generator=g)
            qi_h = torch.randn(1, 1, B * R, 512, generator=g)
            if a.old_live is not None:  # exact zeros: zero keys and a zero head (raw +-0 through relu, mul and the sum)
                ik_h[0, 0, torch.randperm(NBr, generator=g)[: NBr // 16]] = 0.0
                ik_h[0, 0, torch.randperm(NBr, generator=g)[: NBr // 64]] = -0.0
                qi_h[0, 0, ::2, 128:256] = 0.0
            ik = up(ik_h.bfloat16())
            q = up(torch.randn(1, 1, B * R, HQ * HD, generator=g))
            qi = up(qi_h)
            wts = up(torch.rand(1, 1, B * R, 4, generator=g) * 0.1, ttnn.float32)

            def states(tt):
                sts, dps = [], []
                for l, (S, p0) in enumerate(lanes):
                    pv = P.PageView(tt, l, a.bs, S, width, pool)
                    sts.append({"kvp": kvp, "ik": ik, "pv": pv})
                    pos_f = up(torch.arange(p0, p0 + R, dtype=torch.float32).clamp(max=S - 1).view(1, 1, R, 1), ttnn.float32)
                    dps.append(D.DevPos(None, None, S, pos_f=pos_f, rt=(pos_f, R, S)))
                return sts, D.LanePos(dps, R)

            rec["ids"], rec["k"] = [], 0
            for S, p0 in lanes:
                ids = torch.full((1, 1, R, 2048), 0xFFFFFFFF, dtype=torch.int64)
                for r in range(R):
                    live = min(2048, p0 + r + 1)
                    ids[0, 0, r, :live] = torch.randperm(min(S, p0 + r + 1), generator=g)[:live]
                rec["ids"].append(ids)
            sts, lp = states(table)
            applies = D.lane_rows_applies(sts, lp, layer.topk)
            one_score = bool(getattr(D, "score_lanes_applies", lambda *_: False)(sts, lp))
            rec["scores"], rec["lanes_calls"] = [], 0
            new = layer.lanes_attend_rows(q, qi, wts, sts, lp)
            sc_new, rec["scores"], rec["k"] = rec["scores"], [], 0
            lanes_calls = rec["lanes_calls"]
            outs = []
            live_new = DS.SCORE_LIVE if hasattr(DS, "SCORE_LIVE") else None
            if a.old_live is not None:
                DS.SCORE_LIVE = bool(a.old_live)
            for l, (s, dp) in enumerate(zip(sts, lp.lanes)):
                sl = lambda t: ttnn.slice(t, [0, 0, l * R, 0], [1, 1, (l + 1) * R, int(tuple(t.shape)[-1])])  # noqa: E731
                outs.append(layer.attend_selected(sl(q), sl(qi), sl(wts), s, dp))
            old = ttnn.concat(outs, dim=2)
            if live_new is not None:
                DS.SCORE_LIVE = live_new
            sc_old = rec["scores"]
            scores_equal = len(sc_new) == len(sc_old) == B and all(
                torch.equal(x, y) for a_, b_ in zip(sc_new, sc_old) for x, y in zip(a_, b_))
            rec["k"] = 0
            n_c, o_c = cards(new, B * R), cards(old, B * R)
            eq = [bool(torch.equal(x, y)) for x, y in zip(n_c, o_c)]
            per_lane = [[bool(torch.equal(x[:, :, l * R:(l + 1) * R], y[:, :, l * R:(l + 1) * R])) for x, y in zip(n_c, o_c)]
                        for l in range(B)]
            distinct = all(not torch.equal(n_c[0][:, :, i * R:(i + 1) * R], n_c[0][:, :, j * R:(j + 1) * R])
                           for i in range(B) for j in range(i + 1, B))
            neg = None
            neg_differs = None  # lanes 0 and 1 hold different block counts: a swapped table would read unheld blocks
            if held[0] == held[1]:
                sts_sw, lp_sw = states(table_sw)
                neg = layer.lanes_attend_rows(q, qi, wts, sts_sw, lp_sw)
                neg_differs = not all(torch.equal(x, y) for x, y in zip(cards(neg, B * R), n_c))
            c = {"case": name, "lanes": B, "rows": R, "contexts": lanes, "applies": applies, "equal": eq,
                 "per_lane": per_lane, "scores_equal": scores_equal, "score_lanes": one_score,
                 "score_lanes_calls": lanes_calls, "fake_topk": a.fake_topk, "live": [live_new, a.old_live], "lanes_distinct": distinct, "swapped_differs": neg_differs,
                 "s": round(time.time() - ts, 1)}
            c["ok"] = (applies and all(eq) and scores_equal and distinct and neg_differs is not False
                       and lanes_calls == (1 if one_score else 0) and (one_score or not name.startswith(("s", "e", "r"))))
            ok_all &= c["ok"]
            out["cases"].append(c)
            print(json.dumps(c), flush=True)
            for t in [new, old] + ([neg] if neg is not None else []) + [q, qi, wts, kvp, ik, table, table_sw] + outs:
                ttnn.deallocate(t)
    finally:
        DS.score, DS.topk = real_score, real_topk
        if real_score_lanes is not None:
            DS.score_lanes = real_score_lanes
        RT.close_mesh(mesh)
    out.update(ok=ok_all, wall_s=round(time.time() - t0, 1), load_end=load_avg())
    json.dump(out, open(a.out, "w"), indent=1)
    print("DSL lanes check:", "PASS" if ok_all else "FAIL", flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
