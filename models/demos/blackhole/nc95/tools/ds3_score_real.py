# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DS3 score check on REAL data (cards): the target configuration opened as DP14 opens it (tools/n38_target_run
.open_target), real prompts loaded at T1's contexts (tools/dp14_profile's Driver and points), and at each point a few
speculative steps run EAGERLY (the decoders' units outside their recordings, tt/serving._Eager) so every DSA score
call is a Python call on the step's real index queries, weights, index-key pool, page tables and positions. Each call
(the new path as set: score_lanes for the lanes, the live-row compute) is compared, per lane and card, with the old
path on the same inputs: one dsa_select.score call per lane with the full-tile compute (SCORE_LIVE off). Compared:
the search length, and the score row of every row the lane owns up to it (the columns past the search length are not
written by either path and nothing reads them: N52's run-time width).

Points: dp14_profile's (default ctx:1 ctx:2 ctx:3 ctx:4 solo:4: 1-4 streams at 8k / 33k / 123k / 250k, then one
stream alone at 250k). Per point: --warm traced steps (the expert cache settles), then --checks eager steps.
Program-cache misses are allowed after the open (the old path's programs compile on first use; this is a check, not
a serving run). PASS: every point compared at least one call and every comparison is equal; a lanes point (2-4
streams) compared at least one score_lanes call.

    run_py.sh ds3_score_real --prompts t/prompts.json --out r.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback

from models.demos.blackhole.nc95.tools.common import load_avg


def main(argv=None) -> int:
    from models.demos.blackhole.nc95.tools import dp14_profile as DP

    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="tools/n38_target_prompts output (t8k t32k t120k t250k)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", nargs="*", default=["ctx:1", "ctx:2", "ctx:3", "ctx:4", "solo:4"])
    ap.add_argument("--warm", type=int, default=4, help="traced steps before a point's eager steps")
    ap.add_argument("--checks", type=int, default=1, help="eager (compared) steps per point")
    ap.add_argument("--seed", type=int, default=1225)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--pool", type=int, default=524_288)
    ap.add_argument("--trace-mb", type=int, default=192)
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fit-check", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    pts = DP.plan_points(a.points)
    if any(arm == "near8k" for arm, _ in pts):
        ap.error("near8k points are not offered here (ctx / solo)")
    a.near_prompts = None
    prompts = DP.load_prompts(a)

    import torch
    import ttnn

    from models.demos.blackhole.nc95.tools import n38_target_run as TR
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    out = {"args": vars(a), "load_start": load_avg(), "live": DS.SCORE_LIVE, "lanes_on": DS.SCORE_LANES, "points": [],
           "error": None}
    real_score, real_lanes = DS.score, DS.score_lanes
    live0 = DS.SCORE_LIVE
    box = {"on": False, "calls": []}

    def cards(sc, bd):
        res = []
        for x, y in zip(ttnn.get_device_tensors(sc), ttnn.get_device_tensors(bd)):
            n = int(ttnn.to_torch(y).reshape(-1)[0])
            res.append((n, ttnn.to_torch(x)[..., :n].contiguous().view(torch.int16)))
        return res

    def old(qi, wts, ik, pos_f, Sp, rt, pv, row0, rows):
        DS.SCORE_LIVE = False
        try:
            sc, bd = real_score(qi, wts, ik, pos_f, Sp, rt=rt, pv=pv, row0=row0, rows=rows)
        finally:
            DS.SCORE_LIVE = live0
        r = cards(sc, bd)
        ttnn.deallocate(sc)
        ttnn.deallocate(bd)
        return r

    def cmp(new, ref):
        return [bool(n0 == n1 and torch.equal(x, y)) for (n0, x), (n1, y) in zip(new, ref)]

    def score_w(qi, wts, ik, pos_f, Sp, cores=None, rt=None, pv=None, row0=0, rows=None):
        sc, bd = real_score(qi, wts, ik, pos_f, Sp, cores=cores, rt=rt, pv=pv, row0=row0, rows=rows)
        if box["on"]:
            R = int(tuple(qi.shape)[-2]) if rows is None else int(rows)
            new = cards(sc, bd)
            eq = cmp(new, old(qi, wts, ik, pos_f, Sp, rt, pv, row0, R))
            box["calls"].append({"kind": "score", "rows": R, "paged": pv is not None, "rt": rt is not None,
                                 "n": [n for n, _ in new], "equal": eq})
        return sc, bd

    def lanes_w(qi, wts, ik, lanes, cores=None):
        res = real_lanes(qi, wts, ik, lanes, cores=cores)
        if box["on"]:
            eqs, ns = [], []
            for (sc, bd), (pos_f, rt, pv, row0, rows) in zip(res, lanes):
                new = cards(sc, bd)
                eqs.append(cmp(new, old(qi, wts, ik, pos_f, rt[2], rt, pv, row0, rows)))
                ns.append([n for n, _ in new])
            box["calls"].append({"kind": "score_lanes", "lanes": len(lanes), "rows": lanes[0][4], "n": ns, "equal": eqs})
        return res

    mesh = m = be = None
    t0 = time.time()
    ok = True
    try:
        mesh, m, be, info = TR.open_target(a)
        out["open"] = {k: info.get(k) for k in ("mesh_s", "model_s", "backend_s", "max_model_len", "seg", "packed")}
        out["open_total_s"] = round(time.time() - t0, 2)
        mesh.set_program_cache_misses_allowed(True)
        DS.score, DS.score_lanes = score_w, lanes_w
        decs = [d for d in list(getattr(be, "one", None) or []) + list((getattr(be, "multi_n", None) or {}).values())
                + [getattr(be, "multi", None)] if d is not None]
        decs = list({id(d): d for d in decs}.values())
        drv = DP.Driver(a, m, be, prompts)
        c_all = TR.counters(m, be)
        for arm, n in pts:
            ids = (DP.CTX_IDS[n - 1],) if arm == "solo" else DP.CTX_IDS[:n]
            while drv.lanes and [s["id"] for s in drv.lanes] != list(ids[: len(drv.lanes)]):
                drv.release_top()
            while len(drv.lanes) < len(ids):
                drv.admit(ids[len(drv.lanes)])
            for _ in range(a.warm):
                drv.step()
            rec = {"point": f"{arm}:{n}", "ids": list(ids), "pos": drv.positions(), "steps": []}
            for _ in range(a.checks):
                box["calls"] = []
                ctx = [SV._Eager(d) for d in decs]
                for c in ctx:
                    c.__enter__()
                box["on"] = True
                tb = time.time()
                try:
                    em = drv.step()
                finally:
                    box["on"] = False
                    for c in ctx:
                        c.__exit__(None, None, None)
                calls = box["calls"]
                flat = [e for c in calls for e in (c["equal"] if c["kind"] == "score" else [x for l in c["equal"] for x in l])]
                rec["steps"].append({"emitted": em, "s": round(time.time() - tb, 2), "calls": calls,
                                     "compared": len(flat), "equal": all(flat)})
            lanes_calls = sum(c["kind"] == "score_lanes" for s in rec["steps"] for c in s["calls"])
            rec["ok"] = (all(s["compared"] > 0 and s["equal"] for s in rec["steps"])
                         and (len(ids) < 2 or not DS.SCORE_LANES or lanes_calls > 0))
            rec["score_lanes_calls"] = lanes_calls
            rec["load"] = load_avg()
            ok &= rec["ok"]
            out["points"].append(rec)
            print("ds3 point", rec["point"], "ok", rec["ok"], "pos", rec["pos"], "compared",
                  [s["compared"] for s in rec["steps"]], "score_lanes calls", lanes_calls,
                  "rows", sorted({c["rows"] for s in rec["steps"] for c in s["calls"]}), "load", rec["load"], flush=True)
        out["totals"] = TR.delta(c_all, TR.counters(m, be))
    except Exception as e:  # noqa: BLE001 (recorded; exit 3)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        ok = False
    finally:
        DS.score, DS.score_lanes, DS.SCORE_LIVE = real_score, real_lanes, live0
        out["load_end"] = load_avg()
        out["wall_s"] = round(time.time() - t0, 2)
        out["ok"] = bool(ok and len(out["points"]) == len(pts))
        json.dump(out, open(a.out, "w"))
        print("ds3 wrote", a.out, "error", out["error"], flush=True)
        if mesh is not None:
            TR.close_target(mesh, m, be)
    print("DS3 score real:", "PASS" if out["ok"] else "FAIL", flush=True)
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
