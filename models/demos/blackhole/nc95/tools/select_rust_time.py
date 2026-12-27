# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DSA selection's time with today's ops (per lane topk_large_indices and page_rows.translate) and with the Rust kernel,
one card, random scores.

For each number of lanes and rows every arm is recorded once, and that recording is replayed at all depths: only the
contents of the scores, the positions and the search lengths change. So this also shows that one recording serves them all.
Each arm is there twice (ops, ops2, rust, rust2); the difference of the two is the noise. us per call: median and the 10th
and 90th percentile over the replays. At each depth the replayed rows are compared: the kernel's with the host's (deal.judge)
and with those of the ops, which may differ only among equal scores.

The time of a level between blocks, alone: one lane and row at 65535 and at 131071. Both have one chunk on each core, and the
second one has one level between blocks more.

    tt-hw -n rs-select-time python models/demos/blackhole/nc95/tools/select_rust_time.py --out t.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from types import SimpleNamespace

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.select_rust_check import BLOCKS, TABLE, back, scores, unsorted
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt.fused.dsa_select import deal as D

WIDTH = 262144
# lanes, rows: the positions of the lanes' first rows
FORMS = {
    (1, 1): [[65535], [131071], [262143]],
    (1, 3): [[1800], [8100], [9000], [32740], [65533], [120000], [131069], [250000]],
    (2, 3): [[8100] * 2, [120000] * 2],
    (3, 3): [[8100] * 3],
    (4, 3): [[8100] * 4, [32740] * 4, [2000, 8100, 32740, 120000], [120000] * 4, [250000] * 4],
    (4, 1): [[8100] * 4, [250000] * 4],
}


def bucket(position):
    """today's search length"""
    b = 2048
    while b <= position:
        b *= 4
    return min(b, WIDTH)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--forms", nargs="+", default=[f"{l}x{r}" for l, r in FORMS], help="lanes x rows")
    ap.add_argument("--calls", type=int, default=20, help="calls in a trace")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--unsorted", action="store_true", help="for the simulator: only the kernel, without its sort")
    a = ap.parse_args(argv)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
    from models.demos.blackhole.nc95.tt.fused.dsa_select import rust as SR

    SR.helper()
    kinds = ["rust"] if a.unsorted else ["ops", "rust"]
    arms = [*kinds, *(k + "2" for k in kinds)]
    res = {"args": vars(a), "load": load_avg(), "runs": [], "error": None}
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    from models.demos.blackhole.nc95.tt.fused import page_rows  # after the opening: it loads the contracts, which read the number of cards
    host = lambda x, t: ttnn.from_torch(x, dtype=t, layout=ttnn.ROW_MAJOR_LAYOUT)  # noqa: E731
    rm = lambda x, t: ttnn.from_torch(x, dtype=t, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)  # noqa: E731
    at = lambda x, p: round(sorted(x)[min(len(x) - 1, int(p * len(x)))], 2)  # noqa: E731
    ids_of = lambda t: ttnn.to_torch(t).to(torch.int64).view(-1, D.K) & D.NONE  # noqa: E731
    try:
        for form in a.forms:
            lanes, rows = map(int, form.split("x"))
            g = torch.Generator().manual_seed(lanes * 10 + rows)
            table = torch.stack([torch.randperm(BLOCKS, generator=g)[:TABLE] for _ in range(lanes)])
            tt = rm(table.view(1, 1, lanes, TABLE).int(), ttnn.int32)
            views = [SimpleNamespace(table=tt, lane=l, width=TABLE, page_bytes=TABLE * 4, args=lambda l=l: [tt.buffer_address(), l, TABLE * 4, 11]) for l in range(lanes)]
            pos = [rm(torch.zeros(1, dtype=torch.int32), ttnn.int32) for _ in range(lanes)]
            bound = [rm(torch.full((1, 1, 1, 1), 2048, dtype=torch.int32), ttnn.uint32) for _ in range(lanes)]
            sc = [rm(torch.zeros(1, 1, rows, WIDTH).bfloat16(), ttnn.bfloat16) for _ in range(lanes)]

            def call(kind):
                if kind == "ops":
                    return [page_rows.translate(DS.topk(s, b), v) for s, b, v in zip(sc, bound, views)]
                outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, D.K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG) for _ in range(lanes)]
                SR.run([(*x, 0) for x in zip(sc, pos, views, outs)], mesh=mesh, defines=[("unsorted", "1")] if a.unsorted else [])
                return outs

            for k in kinds:
                for t in call(k):
                    ttnn.deallocate(t)
            tids, last, entries = {}, {}, mesh.num_program_cache_entries()
            for n in arms:
                tids[n] = ttnn.begin_trace_capture(mesh, cq_id=0)
                for i in range(a.calls):
                    last[n] = call(n.rstrip("2"))
                    if i + 1 < a.calls:
                        for t in last[n]:
                            ttnn.deallocate(t)
                ttnn.end_trace_capture(mesh, tids[n], cq_id=0)
            for ps in FORMS[lanes, rows]:
                ps = [min(p, WIDTH - rows) for p in ps]
                x = [torch.stack([scores(p + i, WIDTH, "many" if i % 2 == 0 else "few", g) for i in range(rows)]) for p in ps]
                for l, p in enumerate(ps):
                    # The ops search up to the bucket, so the scores after the row's position are minus infinity here, as the score program leaves them.
                    for i in range(rows):
                        x[l][i, p + i + 1 :] = -float("inf")
                    ttnn.copy_host_to_device_tensor(host(torch.tensor([p], dtype=torch.int32), ttnn.int32), pos[l])
                    ttnn.copy_host_to_device_tensor(host(torch.tensor([bucket(p + rows - 1)], dtype=torch.int32).view(1, 1, 1, 1), ttnn.uint32), bound[l])
                    ttnn.copy_host_to_device_tensor(host(x[l].view(1, 1, rows, WIDTH), ttnn.bfloat16), sc[l])
                us, load = {n: [] for n in arms}, load_avg()
                for rep in range(a.reps + 1):  # the first round does not count
                    for n in arms:
                        t0 = time.perf_counter()
                        ttnn.execute_trace(mesh, tids[n], cq_id=0, blocking=True)
                        if rep:
                            us[n].append((time.perf_counter() - t0) * 1e6 / a.calls)
                wrong, other, order = [], 0, 0
                got = {n: [ids_of(t) for t in last[n]] for n in arms}
                for l, p in enumerate(ps):
                    for i in range(rows):
                        bits = x[l][i].view(torch.int16)
                        for n in arms:
                            row = got[n][l][i]
                            if a.unsorted:
                                why = None if torch.equal(row, unsorted(bits, p + i, table[l])) else "differs"
                            elif (ids := back(row, table[l])) is None:
                                why = "a row of another lane's block"
                            else:
                                if n == "rust":
                                    why = D.judge(ids, bits, p + i)
                                else:  # the same scores place by place, no position twice
                                    want = D.in_order(bits, p + i)
                                    v = want != D.NONE
                                    why = None if torch.equal(ids != D.NONE, v) and len(ids[v].unique()) == int(v.sum()) and torch.equal(bits[ids[v]], bits[want[v]]) else "other scores"
                            if why:
                                wrong.append([n, l, i, why])
                        if not torch.equal(got["rust"][l][i], got["rust2"][l][i]):
                            wrong.append(["rust2", l, i, "not the first one's row"])
                        if not a.unsorted:  # these differ only among equal scores, if nothing is wrong
                            order += not torch.equal(got["rust"][l][i], got["ops"][l][i])
                            other += not torch.equal(got["rust"][l][i].sort().values, got["ops"][l][i].sort().values)
                m = {n: at(v, 0.5) for n, v in us.items()}
                r = {"lanes": lanes, "rows": rows, "positions": ps, "load": load, "us": {n: {"median": m[n], "p10": at(v, 0.1), "p90": at(v, 0.9)} for n, v in us.items()},
                     "wrong": wrong, "rows_in_another_order": order, "rows_with_other_positions": other}
                if not a.unsorted:
                    r |= {"rust_minus_ops": round((m["rust"] + m["rust2"] - m["ops"] - m["ops2"]) / 2, 2), "noise": round(max(abs(m[k] - m[k + "2"]) for k in kinds), 2)}
                res["runs"].append(r)
                print("TIME", json.dumps(r), flush=True)
            res["runs"][-1]["new_programs"] = mesh.num_program_cache_entries() - entries
            for t in tids.values():
                ttnn.release_trace(mesh, t)
    except Exception as e:  # noqa: BLE001 (recorded; exit 3)
        import traceback

        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        R.close_mesh(mesh)
    res["ok"] = res["error"] is None and not any(r["wrong"] or r.get("new_programs") for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("select_rust_time ok", res["ok"], flush=True)
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
