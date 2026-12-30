# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The small data-movement kernels against the host, one device, simulator or card.

Made up tensors of any bits, NaN too. Each case has what it should give, made on the host, and what the kernel gives is compared with that, all of
it: what a kernel changes, and what it has to leave.
- attend: q_rows and o_rows for the calls of one to four streams. The memory of the outputs has other bits before, so a place that a kernel doesn't write is noticed.
- kv: the rows of one to four lanes, with one position each, that cross tiles, blocks of the pool and the end of the small caches; flat
  caches, the packed cache, and the pools behind a page table, with blocks that no lane has. All rows of all caches are compared.

- slots: copies from staging tensors to slots of the cached layers, and back. All bytes of all tensors are compared: the slots that are
  not a target, of all layers, and the staging places. --wrong-item gives the kernel a list with one wrong tensor number: then this
  has to fail, too.
- prompt: chunk_rows, tile_rows and keep_front, with parts that begin and end inside a tile, for a lane's own caches and for pools behind a
  page table. All rows of both tensors are compared.
- pick: any row, first and last ones of tiles and of their faces. The other rows of the output's tiles are 0.
- chosen: a row for each of one to four lanes, said by tensors, with and without the head's shards. The memory of the outputs, the rows of
  the inputs that don't exist and, once, the choice of a lane without one are checked too.
- commit: states of several lanes, each with its own row, given by the host or by a tensor, there also with all rows accepted. S, the
  window with the rows behind its three, the snapshots and the history are compared.
- prefix: groups of rows between caches and a staging place, one job, several, and more than a launch takes. All rows of all caches.
- layout: both matrices of the experts, compared with the layout that the host works out. Tiles behind the last unit aren't compared:
  the kernel doesn't write them.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/small_rust_check.py --out x.json

With TT_METAL_RUST_FLAGS=--wrong each kernel puts something to a place beside the right one: then this has to fail.
"""

import argparse
import json
import time

import numpy as np

HQ, HD, HEADS = 4, 256, 32
# Rows of the attention calls: a stream's draft and verify, pairs of lanes, four lanes' drafts in one call, and more than a face
CALLS = [[1], [3], [6], [16], [2], [3, 3], [6, 3], [6, 6], [4], [3, 3, 3, 3], [1, 5, 2, 6]]
# name: rows of the small caches (None: caches of all rows, no packed one), rows of a block (None: flat), rows of a lane
KV = {"old": (None, None, 256), "flat": (64, None, 256), "paged": (64, 64, 256), "blocks": (64, 32, 512)}

PARTS = ("attend", "kv", "slots", "prompt", "pick", "chosen", "commit", "prefix", "layout")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=list(PARTS), choices=PARTS)
    ap.add_argument("--calls", type=int, nargs="*", default=list(range(len(CALLS))))
    ap.add_argument("--kv", nargs="*", default=list(KV))
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--big", action="store_true", help="kv, prompt, commit, prefix: the server's sizes; caches of 2048 rows, blocks of 2048, a part of 8192 rows")
    ap.add_argument("--layers", type=int, default=2, help="slots: cached layers")
    ap.add_argument("--slots", type=int, default=3, help="slots: of a layer")
    ap.add_argument("--staged", type=int, default=2, help="slots: staging places")
    ap.add_argument("--divide", type=int, default=1, help="slots, layout: the experts' hidden size by this")
    ap.add_argument("--wrong-item", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt import banked_host as BH
    from models.demos.blackhole.nc95.tt.fused import gdp_commit, kv_rows, kv_write, row_pick, sparse_attend
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    mesh = R.open_mesh(1)
    res, t0 = {"args": vars(a), "ok": False, "results": []}, time.time()
    g = np.random.default_rng(a.seed)
    bits = lambda *shape: g.integers(0, 1 << 16, shape, np.uint16)  # noqa: E731
    TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

    def up(x, layout=TILE):
        """bf16 of 16 bits, fp32 of 32"""
        x, ty, dt = (torch.from_numpy(x.view(np.int16).copy()), torch.bfloat16, ttnn.bfloat16) if x.dtype == np.uint16 else (torch.from_numpy(x.view(np.int32).copy()), torch.float32, ttnn.float32)
        return ttnn.from_torch(x.view(ty), dtype=dt, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def ints(x):
        return ttnn.from_torch(torch.tensor(x, dtype=torch.int32), dtype=ttnn.int32, layout=RM, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def down(t):
        full = ttnn.Shape(list(t.padded_shape))
        x = ttnn.to_torch(ttnn.reshape(t, full, full) if t.layout == TILE else t).contiguous()
        return x.view(torch.int16).numpy().view(np.uint16) if t.dtype == ttnn.bfloat16 else x.view(torch.int32).numpy().view(np.uint32)

    def arms(run):
        """run(old bits of the memory): whether the kernel gives what it should"""
        return {"rust": bool(run(0xABCD))}

    def used(shapes, old):
        """Give memory for these tensors that has other bits already: the next ones of these shapes come to the same places"""
        for t in [up(np.full(s, old, np.uint16), layout) for s, layout in shapes]:
            ttnn.deallocate(t)

    def all_same(got):
        """[(tensor, what it should have)]; frees the tensors"""
        same = True
        for i, (t, want) in enumerate(got):
            x = down(t)
            if not np.array_equal(x, want):
                rows = np.unique(np.nonzero(x != want)[2])
                print(f"DIFFERENT: tensor {i} of the case, {len(rows)} rows, {rows[0]} to {rows[-1]}", flush=True)
                same = False
            ttnn.deallocate(t)
        return same

    def done(case, **right):
        res["results"].append({**case, **right})
        print("CASE", res["results"][-1], f"{time.time() - t0:.0f}s", flush=True)

    def attend(rows):
        T, first = sum(rows), np.cumsum([0, *rows])
        calls = [(int(f), r) for f, r in zip(first, rows)]
        forms = ([("lanes", calls)] if max(rows) <= sparse_attend.ROWS_MAX else []) + ([("one", None)] if len(rows) == 1 else [])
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

            done({"part": "q_rows", "form": form, "rows": rows}, **arms(q_rows))
            done({"part": "o_rows", "form": form, "rows": rows}, **arms(o_rows))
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

            done({"part": "kv", "form": name, "lanes": lanes, "rows": rows, "at": at}, **arms(run))
            for t in pos:
                ttnn.deallocate(t)
        for t in (*xt.values(), *([table] if bs else [])):
            ttnn.deallocate(t)

    def matrix(kind, E):
        """The banked layout of half of w1 or w2, with the hidden size by --divide"""
        b = BH.half_layout(kind, E)
        return BH.Layout(E, b.KT // (a.divide if kind == "w2" else 1), b.NT // (a.divide if kind == "w1" else 1), b.BW, b.KS, b.order)

    def slots():
        lay = {k: {e: XL.Layout(b.E, b.KT, b.NT, b.BW, b.KS, b.order) for e in (2, a.slots) for b in (matrix(k, e),)} for k in ("w1", "w2")}
        run = XC.expert_run(lay["w1"][2])
        places = [("staging", j, k) for j in range(a.staged) for k in lay] + [("slots", l, k) for l in range(a.layers) for k in lay]
        twins = {p: XC.banked_twin(mesh, 1, lay[p[2]][2 if p[0] == "staging" else a.slots]) for p in places}
        first = {p: g.integers(0, 256, (8, t.views[0].size // 8), np.uint8) for p, t in twins.items()}
        # As the manager does it: each staged expert to a slot, w1 and w2; one of each layer; one alone; then a slot back to a staging place
        both = lambda *x: [(("staging", j // 2, k), j % 2, ("slots", l, k), s) for j, l, s in x for k in lay]  # noqa: E731
        n = min(2 * a.staged, a.layers * a.slots)
        turns = [both(*((j, j % a.layers, j // a.layers) for j in range(n))), both((0, a.layers - 1, a.slots - 1)),
                 [(("slots", 0, k), a.slots - 1, ("staging", 1, k), 0) for k in lay], both((1, 0, 0))]

        def run_all(old):
            for p, t in twins.items():
                t.views[0][:] = first[p].reshape(-1)
                t.write()
            want, same = {p: x.copy() for p, x in first.items()}, []
            copier = XC.SlotCopier(mesh, 1, run, capacity=4 * a.staged)
            copier.know(*([twins[p].banked for p in places if p[0] == part] for part in ("staging", "slots")))
            if a.wrong_item:
                real, count = copier.rust.place, iter(range(1 << 30))
                copier.rust.place = lambda b, e: real(b, e) + ((1 << 16) if next(count) == 1 else 0)
            for turn in turns:
                copier.copy([(twins[p].banked, e, twins[q].banked, s) for p, e, q, s in turn])
                for p, e, q, s in turn:
                    want[q][:, s * run : (s + 1) * run] = want[p][:, e * run : (e + 1) * run]
                got = {p: XC._writable(ttnn.from_device(t.banked.t), 0).reshape(8, -1) for p, t in twins.items()}
                same.append(sorted(str(p) for p in places if not np.array_equal(got[p], want[p])))
            copier.close()
            if any(same):
                print("different after each turn:", same, flush=True)
            return not any(same)

        done({"part": "slots", "layers": a.layers, "slots": a.slots, "staged": a.staged, "turns": len(turns)}, **arms(run_all))
        for t in twins.values():
            t.deallocate()

    def pool(S, bs):
        """(where a row of lane 1 is, all rows of the cache, its view) for a cache of S rows for a lane; bs None: the lane's own"""
        if not bs:
            return (lambda r: r), S, None
        pools = P.BlockPool(2 * (S // bs) + 3, bs, order=a.seed + 7)
        width = P.table_width(S // bs)
        for l in range(2):
            pools.assign(l, S)
        table = ints(torch.tensor(pools.table_rows(width), dtype=torch.int32).view(1, 1, P.TABLE_ROWS, width).tolist())
        return (lambda r: pools.row(1, r)), pools.nblocks * bs, P.PageView(table, 1, bs, S, width, pools)

    def prompt():
        for bs in (None, 32, 64) if not a.big else (None, 2048):
            Tp, S = (8192, 32768) if a.big else (96, 256)
            place, total, pv = pool(S, bs)
            more, at = {} if pv is None else {"pv": pv}, lambda n: [place(r) for r in n]  # noqa: B023
            k, v, before = bits(1, 1, Tp, HD), bits(1, 1, Tp, HD), bits(1, 1, total, 2 * HD)
            for T, lo, pos in ((Tp, 0, 0), (Tp - 26, 0, S // 2), (Tp - 1, 5, 32), (45, 33, S - Tp), (3, 2, 64)):
                want = before.copy()
                want[0, 0, at(range(pos + lo, pos + T))] = np.concatenate([v, k], axis=3)[0, 0, lo:T]

                def chunk(_):
                    x = [up(v), up(k), up(before, RM)]
                    kv_write.chunk_rows(x[1], x[0], x[2], pos, T, lo=lo, **more)  # noqa: B023
                    return all_same(list(zip(x, (v, k, want))))  # noqa: B023

                done({"part": "chunk_rows", "block": bs, "T": T, "lo": lo, "pos": pos}, **arms(chunk))
            for W in (HD, 128):
                x, before = bits(1, 1, Tp, W), bits(1, 1, total, W)
                for rows, pos in ((Tp, 0), (Tp, S - Tp), (32, 64), (64, 32)):
                    want = before.copy()
                    want[0, 0, at(range(pos, pos + rows))] = x[0, 0, :rows]

                    def tiles(_):
                        ts = [up(x), up(before)]  # noqa: B023
                        kv_write.tile_rows(*ts, pos, rows, **more)  # noqa: B023
                        return all_same(list(zip(ts, (x, want))))  # noqa: B023

                    done({"part": "tile_rows", "block": bs, "W": W, "rows": rows, "pos": pos}, **arms(tiles))
                for front, pos in ((1, 0), (16, 64), (17, S - 32), (31, 96)):
                    want = x.copy()
                    want[0, 0, :front] = before[0, 0, at(range(pos, pos + front))]

                    def front_rows(_):
                        ts = [up(x), up(before)]  # noqa: B023
                        kv_write.keep_front(*ts, pos, front, **more)  # noqa: B023
                        return all_same(list(zip(ts, (want, before))))  # noqa: B023

                    done({"part": "keep_front", "block": bs, "W": W, "front": front, "pos": pos}, **arms(front_rows))
            if pv is not None:
                ttnn.deallocate(pv.table)

    def pick():
        for x in (bits(1, 1, 64, 1024), bits(1, 1, 64, 4096), g.integers(0, 1 << 32, (1, 1, 64, 1024), np.uint32)):
            t = up(x)
            for r in (0, 15, 16, 31, 37, 63):
                want = np.zeros((1, 1, 32, x.shape[3]), x.dtype)
                want[0, 0, 0] = x[0, 0, r]

                def one(old):
                    ttnn.deallocate(up(np.full(want.shape, old, x.dtype)))  # noqa: B023
                    out = row_pick.run(t, r)  # noqa: B023
                    assert tuple(out.shape) == (1, 1, 1, x.shape[3]) and out.dtype == t.dtype, out  # noqa: B023
                    return all_same([(out, want)])  # noqa: B023

                done({"part": "pick", "format": str(t.dtype), "W": x.shape[3], "row": r}, **arms(one))
            ttnn.deallocate(t)

    def chosen():
        for lanes, R_, W, sharded in ((1, 3, 3072, True), (2, 3, 3072, True), (3, 3, 3072, True), (4, 3, 3072, True), (4, 1, 3072, False), (1, 16, 3072, True), (4, 4, 640, False)):
            n, plan = lanes * R_, dsmm.Plan(W, 32768, 48, "r3w2") if sharded else None
            x, full = bits(1, 1, 32, W), ttnn.Shape([1, 1, 32, W])
            t = ttnn.reshape(up(x), ttnn.Shape([1, 1, n, W]), full)
            for none in (None, lanes - 1):
                want, ones = np.zeros_like(x), []
                for lane in range(lanes):
                    y, r = np.full((1, 1, 32, 32), 1.0, np.float32), lane * R_ + int(g.integers(0, R_))
                    y[0, 0, :n, 0] = 0.0  # all the others aren't part of the tensor
                    if lane != none:
                        y[0, 0, r, 0], want[0, 0, lane] = 1.0, x[0, 0, r]
                    ones.append(ttnn.reshape(up(y.view(np.uint32)), ttnn.Shape([1, 1, n, 1]), ttnn.Shape([1, 1, 32, 32])))

                def one(old):
                    out = ttnn.reshape(up(np.full(want.shape, old, np.uint16)), ttnn.Shape([1, 1, lanes, W]), full)  # noqa: B023
                    if plan:  # noqa: B023
                        ttnn.deallocate(ttnn.to_memory_config(out, plan.activation_memory_config()))  # noqa: B023
                    shard = row_pick.chosen(t, ones, out, plan)  # noqa: B023
                    assert (shard is not None) == bool(plan)  # noqa: B023
                    return all_same([(out, want)] + ([(ttnn.to_memory_config(shard, ttnn.DRAM_MEMORY_CONFIG), want)] if plan else []))  # noqa: B023

                done({"part": "chosen", "lanes": lanes, "rows": n, "W": W, "shard": sharded, "without": none}, **arms(one))

    def commit():
        H, dk, dv, C = (12, 128, 64, 8448) if a.big else (3, 64, 96, 224)
        for lanes, layers, R in ((1, 2, 3), (4, 2, 6), (4, 9, 3), (1, 1, 13)):
            n = lanes * layers
            old = [dict(S=g.integers(0, 1 << 32, (1, H, dk, dv), np.uint32), snap=g.integers(0, 1 << 32, (R, H, dk, dv), np.uint32), win=bits(1, 1, 32, C), hist=bits(1, 1, 32, C)) for _ in range(n)]
            short = lambda t, rows: ttnn.reshape(t, ttnn.Shape([1, 1, rows, C]), ttnn.Shape([1, 1, 32, C]))  # noqa: E731,B023
            for told in (False, True):
                accepted = [int(x) for x in g.integers(0, R, lanes)]
                if told:
                    accepted[-1] = R - 1  # nothing of this lane is copied
                words = g.integers(0, 1 << 31, 32).tolist()
                words[:lanes] = accepted
                abuf = ttnn.from_torch(torch.tensor([words], dtype=torch.int64), dtype=ttnn.uint32, layout=RM, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                want = [dict(x) for x in old]
                for i, x in enumerate(want):
                    row = accepted[i // layers]
                    if not told or row < R - 1:
                        x["S"], x["win"] = x["snap"][row : row + 1], x["win"].copy()
                        x["win"][0, 0, :3] = x["hist"][0, 0, row + 1 : row + 4]

                def back(_):
                    states = [dict(fused=True, S=up(x["S"]), snap=up(x["snap"]), win=short(up(x["win"]), 3), hist=short(up(x["hist"]), R + 3)) for x in old]  # noqa: B023
                    gdp_commit.run(states, [i // layers if told else accepted[i // layers] for i in range(n)], abuf=abuf if told else None)  # noqa: B023
                    return all_same([(s[k], x[k]) for s, x in zip(states, want) for k in x])  # noqa: B023

                done({"part": "commit", "lanes": lanes, "states": n, "rows": R, "told": told, "accepted": accepted}, **arms(back))
                ttnn.deallocate(abuf)

    def prefix():
        S, caches = (8192, 10) if a.big else (512, 4)
        before = [(bits(1, 1, S, 2 * HD), bits(1, 1, S, 128)) for _ in range(caches)]
        last = caches - 1  # the staging place
        # (from, its row, to, its row, rows)
        turns = {"one": [(0, 32, last, 0, 64)], "save": [(c, 32 * c, last, 64 * c, 64) for c in range(last)], "restore": [(last, 64 * c, c, 96, 64) for c in range(last)],
                 "one group": [(1, S - 32, 0, 0, 32)], "whole": [(1, 0, 2, 0, S)],
                 "two cores": [(1, 0, 2, 0, S), (0, 64, 3, 128, 96)], "two launches": [(0, 32 * (i * 5 % 16), 1 + i // 16, 32 * (i % 16), 32) for i in range(43)]}
        for name, jobs in turns.items():
            want = [(kv.copy(), ik.copy()) for kv, ik in before]
            for s, r, d, to, n in jobs:
                for w, x in zip(want[d], before[s]):
                    w[0, 0, to : to + n] = x[0, 0, r : r + n]

            def copies(_):
                pairs = [kv_rows.Pair(up(kv, RM), up(ik)) for kv, ik in before]
                kv_rows.run([kv_rows.Job(pairs[s], r, pairs[d], to, n) for s, r, d, to, n in jobs], cores=2 if name == "two cores" else kv_rows.CORES)  # noqa: B023
                return all_same([t for p, w in zip(pairs, want) for t in ((p.kv, w[0]), (p.ik, w[1]))])  # noqa: B023

            done({"part": "prefix", "form": name, "jobs": len(jobs)}, **arms(copies))

    def layout():
        for kind in ("w1", "w2"):
            for E in (1, 3):
                lay = matrix(kind, E)
                w = ttnn.from_torch(torch.randn(1, E, lay.KT * 32, lay.NT * 32), dtype=ttnn.bfloat4_b, layout=TILE, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                source = XC._writable(ttnn.from_device(w), 0).copy()
                want = BH.banked_image(source, lay)
                # The places in all banks that have a unit
                units = np.arange(lay.bank_units * 8).reshape(lay.bank_units, 8).T < E * lay.U
                there = np.repeat(units, lay.unit_tiles * lay.tile_bytes, axis=1)

                def relay(old):
                    x = XL.bank_buffer(lay, mesh)  # noqa: B023
                    spec = ttnn.from_device(x)
                    XC._writable(spec, 0)[:] = old & 0xFF
                    ttnn.copy_host_to_device_tensor(spec, x)
                    ttnn.deallocate(x)
                    out, got_lay = XL.relayout(w, lay.BW, lay.KS, lay.order)  # noqa: B023
                    got, kept = XC._writable(ttnn.from_device(out), 0).reshape(want.shape), XC._writable(ttnn.from_device(w), 0)  # noqa: B023
                    ttnn.deallocate(out)
                    return np.array_equal(got[there], want[there]) and np.array_equal(kept, source)  # noqa: B023

                done({"part": "layout", "matrix": kind, "experts": E, "not_units": int((~units).sum())}, **arms(relay))
                ttnn.deallocate(w)

    try:
        for name, run_part in (("slots", slots), ("prompt", prompt), ("pick", pick), ("chosen", chosen), ("commit", commit), ("prefix", prefix), ("layout", layout)):
            if name in a.parts:
                run_part()
        if "attend" in a.parts:
            for i in a.calls:
                attend(CALLS[i])
        if "kv" in a.parts:
            for name in a.kv:
                for lanes in a.lanes:
                    for rows in a.rows:
                        kv(name, lanes, rows)
        res["ok"] = len(res["results"]) > 0 and all(r["rust"] for r in res["results"])
    finally:
        R.close_mesh(mesh)
        res["noticed"] = sorted({r["part"] for r in res["results"] if not r["rust"]})
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", len(res["results"]), "cases, different:", res["noticed"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
