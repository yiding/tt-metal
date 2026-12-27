# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The small data-movement kernels in Rust (NC95_SMALL_RUST, tt/fused/small_rust.py) against the C++ ones, one device, simulator or card.

Made up tensors of any bits, NaN too. Each case has what it should give, made on the host, and both arms are compared with that, all of
it: what a kernel changes, and what it has to leave.
- attend: q_rows and o_rows for the calls of one to four streams. The memory of the outputs has other bits before, different ones for
  each arm, so a place that a kernel doesn't write is noticed.
- kv: the rows of one to four lanes, with one position each, that cross tiles, blocks of the pool and the end of the small caches; flat
  caches, the packed cache, and the pools behind a page table, with blocks that no lane has. All rows of all caches are compared.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/small_rust_check.py --out x.json

With TT_METAL_RUST_FLAGS=--wrong each kernel puts something to a place beside the right one: then this has to fail, with the C++ arm still equal.
"""

import argparse
import json
import os
import time

import numpy as np

HQ, HD, HEADS = 4, 256, 32
# Rows of the attention calls: a stream's draft and verify, pairs of lanes, four lanes' drafts in one call, and more than a face
CALLS = [[1], [3], [6], [16], [2], [3, 3], [6, 3], [6, 6], [4], [3, 3, 3, 3], [1, 5, 2, 6]]
# name: rows of the small caches (None: caches of all rows, no packed one), rows of a block (None: flat), rows of a lane
KV = {"old": (None, None, 256), "flat": (64, None, 256), "paged": (64, 64, 256), "blocks": (64, 32, 512)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["attend", "kv"])
    ap.add_argument("--calls", type=int, nargs="*", default=list(range(len(CALLS))))
    ap.add_argument("--kv", nargs="*", default=list(KV))
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--big", action="store_true", help="kv: the server's sizes, 2048 rows of the small caches and of a block, 64 blocks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import kv_write, small_rust, sparse_attend

    mesh = R.open_mesh(1)
    res, t0 = {"args": vars(a), "ok": False, "results": []}, time.time()
    g = np.random.default_rng(a.seed)
    bits = lambda *shape: g.integers(0, 1 << 16, shape, np.uint16)  # noqa: E731
    TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

    def up(x, layout=TILE):
        return ttnn.from_torch(torch.from_numpy(x.view(np.int16).copy()).view(torch.bfloat16), dtype=ttnn.bfloat16, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def ints(x):
        return ttnn.from_torch(torch.tensor(x, dtype=torch.int32), dtype=ttnn.int32, layout=RM, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def down(t):
        full = ttnn.Shape(list(t.padded_shape))
        return ttnn.to_torch(ttnn.reshape(t, full, full) if t.layout == TILE else t).contiguous().view(torch.int16).numpy().view(np.uint16)

    def arms(part, run):
        """run(old bits of the memory) for both kernels: what it returns, by name"""
        got = {}
        for who, switch, old in (("cpp", "0", 0x1234), ("rust", part, 0xABCD)):
            os.environ[small_rust.SWITCH] = switch
            got[who] = run(old)
        return got

    def used(shapes, old):
        """Give memory for these tensors that has other bits already: the next ones of these shapes come to the same places"""
        for t in [up(np.full(s, old, np.uint16), layout) for s, layout in shapes]:
            ttnn.deallocate(t)

    def done(case, cpp, rust):
        res["results"].append({**case, "cpp": bool(cpp), "rust": bool(rust)})
        print("CASE", res["results"][-1], f"{time.time() - t0:.0f}s", flush=True)

    def attend(rows):
        T, first = sum(rows), np.cumsum([0, *rows])
        calls = [(int(f), r) for f, r in zip(first, rows)]
        forms = [("lanes", calls)] + ([("one", None)] if len(rows) == 1 else [])
        x = bits(1, 1, 32, HQ * HD)
        q = ttnn.reshape(up(x), ttnn.Shape([1, 1, T, HQ * HD]), ttnn.Shape([1, 1, 32, HQ * HD]))
        want_q = []
        for f, r in calls:
            w = np.zeros((1, HEADS, r, 2 * HD), np.uint16)
            w[0, :HQ, :, HD:] = x[0, 0, f : f + r].reshape(r, HQ, HD).transpose(1, 0, 2)
            want_q.append(w)
        ys = [bits(1, HEADS, r, HD) for r in rows]
        os_ = [up(y, RM) for y in ys]
        want_o = np.zeros((1, 1, 32, HQ * HD), np.uint16)
        want_o[0, 0, :T] = np.concatenate([y[0, :HQ].transpose(1, 0, 2).reshape(-1, HQ * HD) for y in ys])
        for form, c in forms:
            def q_rows(old):
                used([(w.shape, RM) for w in want_q], old)
                outs = [sparse_attend.q_rows(q, HQ)] if c is None else sparse_attend.q_rows_lanes(q, HQ, c)
                got = [down(o) for o in outs]
                for o in outs:
                    ttnn.deallocate(o)
                return len(got) == len(want_q) and all(np.array_equal(*p) for p in zip(got, want_q))

            def o_rows(old):
                used([(want_o.shape, TILE)], old)
                out = sparse_attend.o_rows(os_[0], HQ) if c is None else sparse_attend.o_rows_lanes(os_, HQ, c)
                assert tuple(out.shape) == (1, 1, T, HQ * HD), out.shape
                got = down(out)
                ttnn.deallocate(out)
                return np.array_equal(got, want_o)

            done({"part": "q_rows", "form": form, "rows": rows}, **arms("attend", q_rows))
            done({"part": "o_rows", "form": form, "rows": rows}, **arms("attend", o_rows))
        for t in (q, *os_):
            ttnn.deallocate(t)

    def kv(name, lanes, rows):
        small, bs, S = KV[name]
        if a.big:
            small, bs, S = small and 2048, bs and 2048, 8192
        TX = lanes * rows
        widths = dict(k=HD, v=HD, ik=128)
        pools = P.BlockPool(lanes * (S // bs) + 3, bs, order=a.seed + 7) if bs else None
        width = P.table_width(S // bs) if bs else 0
        for l in range(lanes if bs else 0):
            pools.assign(l, S)
        place = lambda l, r: pools.row(l, r) if bs else r  # noqa: E731
        total = pools.nblocks * bs if bs else S
        table = ints(torch.tensor(pools.table_rows(width), dtype=torch.int32).view(1, 1, P.TABLE_ROWS, width).tolist()) if bs else None
        xs = {n: bits(1, 1, 32, w) for n, w in widths.items()}
        xt = {n: ttnn.reshape(up(x), ttnn.Shape([1, 1, TX, widths[n]]), ttnn.Shape([1, 1, 32, widths[n]])) for n, x in xs.items()}
        # First rows: over a tile and a block, over the end of the small caches, behind it, at the end of the lane
        edge = small or 128
        for turn, starts in enumerate(([bs or 32, edge, edge + 96, S], [edge, S, 1, (bs or 32) + 33], [edge + 40, 3, S, edge])):
            at = [max(0, min(S - rows, s - (l + turn) % 2 - (rows > 1))) for l, s in enumerate(starts[:lanes])]
            # Caches that lanes share, by name; all others by (name, lane)
            before, want = {}, {}
            for l in range(lanes):
                for n in ("k", "v"):
                    before[n, l] = bits(1, 1, small or S, HD)
                if small is None or not bs:
                    before["ik", l] = bits(1, 1, S, 128)
                if small and not bs:
                    before["kvp", l] = bits(1, 1, S, 2 * HD)
            if bs:
                before["ik", None], before["kvp", None] = bits(1, 1, total, 128), bits(1, 1, total, 2 * HD)
            key = lambda n, l: (n, None) if bs and n in ("ik", "kvp") else (n, l)  # noqa: E731
            want = {c: x.copy() for c, x in before.items()}
            for l in range(lanes):
                for r in range(rows):
                    row, x = at[l] + r, {n: v[0, 0, l * rows + r] for n, v in xs.items()}
                    for n in ("k", "v"):
                        if row < (small or S):
                            want[n, l][0, 0, row] = x[n]
                    want[key("ik", l)][0, 0, place(l, row)] = x["ik"]
                    if small:
                        want[key("kvp", l)][0, 0, place(l, row)] = np.concatenate([x["v"], x["k"]])
            pos = [ints([p]) for p in at]

            def run(_):
                caches = {c: up(x, RM if c[0] == "kvp" else TILE) for c, x in before.items()}
                form = []
                for l in range(lanes):
                    pv = P.PageView(table, l, bs, S, width, pools) if bs else None
                    c, more = (lambda n: caches[key(n, l)]), ((pv,) if bs else ())  # noqa: E731,B023
                    pairs = [(xt["k"], c("k")), (xt["v"], c("v")), (xt["ik"], c("ik"), *((None, pv) if bs else ()))]
                    pairs += [(xt["v"], c("kvp"), 0, *more), (xt["k"], c("kvp"), 2 * HD, *more)] if small else []
                    form.append((pairs, pos[l], l * rows))
                kv_write.run_lanes(form, rows)
                same = all([np.array_equal(down(t), want[c]) for c, t in caches.items()])
                for t in caches.values():
                    ttnn.deallocate(t)
                return same

            done({"part": "kv", "form": name, "lanes": lanes, "rows": rows, "at": at}, **arms("kv", run))
            for t in pos:
                ttnn.deallocate(t)
        for t in (*xt.values(), *([table] if bs else [])):
            ttnn.deallocate(t)

    try:
        if "attend" in a.parts:
            for i in a.calls:
                attend(CALLS[i])
        if "kv" in a.parts:
            for name in a.kv:
                for lanes in a.lanes:
                    for rows in a.rows:
                        kv(name, lanes, rows)
        ran = small_rust.RAN
        n = {p: sum((r["part"] == "kv") == (p == "kv") for r in res["results"]) for p in small_rust.PARTS}
        res["ok"] = len(res["results"]) > 0 and all(r["cpp"] and r["rust"] for r in res["results"]) and all((ran[p]["rust"], ran[p]["cpp"]) == (n[p], n[p]) for p in n)
    finally:
        R.close_mesh(mesh)
        res["ran"] = small_rust.RAN
        res["cpp_ok"] = all(r["cpp"] for r in res["results"])
        res["noticed"] = sorted({r["part"] for r in res["results"] if not r["rust"]})
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", len(res["results"]), "cases, different:", res["noticed"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
