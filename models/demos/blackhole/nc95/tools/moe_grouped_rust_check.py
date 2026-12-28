# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's dispatch (tt/fused/moe_grouped/kernels/count.rs, expert.rs, map.rs) against a model on the host, on the simulator or a card.

--sizes are rows of a form, one after the other in the given order, so that a program that is used for several sizes is
seen with what the one before left. Each has some numbers of tokens that count (--real, default 1, 31, 32, 33, form - 1 and
form) and kinds of routes (--routes):

  mixed     ten of 512 experts for each token, some much more often than others; half of them are on this card
  one       every token has the same expert of this card, and nine of the other card
  none      no pair on this card
  once      at most one pair for each expert
  equal     every expert has the same number of pairs, so the columns tie
  rests     odd numbers of tile rows, so that much is dealt after the full jobs

--experts 512: the card has a part of every expert, as with halves. There is no other card then: its places have other experts, and `none` and
`once` don't exist. Then `last row` in a case is the largest row number of the row map, above 65,535 for 8192 mixed rows.

For each case, all words of all pages have to be the model's, and pages that the case doesn't use as before, in a buffer that was
filled with a pattern:

  plain     as in the model
  poison    the same with rubbish in the ids that don't count, in free L1 and in free DRAM
  few       the same with only as many cores as there are chunks
  trace     (--trace) calls of all sizes recorded, then replayed with other ids

--limit: of a job's tile rows, 1 to 5, or 0 (default, as served): map.rs chooses it by the tile rows of a round.

--bytes: of an id, 4 (default, what the model's router gives) or 2.

At the end: programs that the calls added, exactly 3 for all sizes. --capacity: rows of the sorted buffer for
each token, a small one needs a second round. --expect-diff: with TT_METAL_RUST_FLAGS=--wrong, exactly the planted errors.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python QWEN38_TP=1 \\
        python models/demos/blackhole/nc95/tools/moe_grouped_rust_check.py --sizes 256 32 --out x.json
"""

import argparse
import json
import sys
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tt import runtime as R

NONE = 0xFFFFFFFF
FORMS = [32, 64, 128, 256, 512, 768, 1024, *range(1536, 8193, 512)]
FILLS = (0x7FC07F80, 0x00000000, 0xFFFFFFFF)  # what free L1 holds
OLD = 0x5A5A5A5A  # what free DRAM holds
POISON = {2: [0xFFFF, 512, 0x7FC0], 4: [-1, 512, 0x7FC00000]}  # by the bytes of an id
NAMES = ("row map", "sorted tokens", "jobs", "rounds")
ROUTES = ("mixed", "one", "none", "once", "equal", "rests")


def tiles_of(n):
    return (n + 31) // 32


def routes(kind, rows, owned, rng):
    """[rows, 10] ids, distinct in each row. owned: the card's experts"""
    other = np.setdiff1d(np.arange(512), owned)
    if everything := not len(other):
        assert kind not in ("none", "once"), kind
    pick = lambda of, n, p=None: rng.choice(of, n, replace=False, p=p)  # noqa: E731
    fill = lambda mine: np.concatenate([mine, pick(np.setdiff1d(owned, mine) if everything else other, 10 - len(mine))])  # noqa: E731
    ids = np.zeros((rows, 10), np.int64)
    weight = 1 / (1 + rng.permutation(512))  # some experts are far more frequent
    weight /= weight.sum()
    for t in range(rows):
        if kind == "mixed":
            ids[t] = pick(512, 10, weight)
        elif kind == "none":
            ids[t] = pick(other, 10)
        elif kind == "one":
            ids[t] = fill(owned[len(owned) // 3 : len(owned) // 3 + 1])
        elif kind == "once":
            ids[t] = np.concatenate([owned[t : t + 1], pick(other, 10)])[:10]
        elif kind == "equal":
            n = 10 if everything else 4
            ids[t] = fill(owned[(np.arange(n) + n * t) % len(owned)])
        else:  # one tile row of most experts, three of a few
            ids[t] = fill(owned[[(t * 7) % len(owned), t % 5 + 1]] if (t * 7) % len(owned) not in range(1, 6) else owned[[0, t % 5 + 1]])
        rng.shuffle(ids[t])
    return ids


def deal(count, first, columns, job):
    """The deal, each job to the column with the least work: [(expert, first tile row, rows)] of each column"""
    pieces = [(e, k) for e, n in enumerate(count) for k in range(tiles_of(n) // job)]
    for rest in range(job - 1, 0, -1):
        pieces += [(e, tiles_of(n) // job) for e, n in enumerate(count) if tiles_of(n) % job == rest]
    load, of = np.zeros(columns, np.int64), [[] for _ in range(columns)]
    for e, k in pieces:
        c, n = int(load.argmin()), min(int(count[e]) - k * job * 32, job * 32)
        load[c] += tiles_of(n) + 3
        of[c].append((e, int(first[e]) + k * job, n))
    return of


def job_pages(count, first, columns, job, numbers):
    page = np.zeros((columns, numbers), np.int64)
    for c, jobs in enumerate(deal(count, first, columns, job)):
        page[c, :2] = len(jobs), sum(tiles_of(n) for *_, n in jobs)
        page[c, 2 : 2 + 3 * len(jobs)] = np.array(jobs, np.int64).reshape(-1)
    return page


def model(ids, owned, geo, limit, numbers, wrong=False):
    """{name: (pages, which of them are written)}. limit: of a job's tile rows, or 0: 1 if the round
    has no more tile rows than there are columns, 2 up to twice as many, and so on up to 3, or 5 if all experts are here (map.rs). wrong: with the errors of --wrong: the first pair of all has
    the next expert if it is in the first chunk (count.rs), and the first two columns have each other's jobs (map.rs)"""
    E, number, most = geo.local_experts, np.full(1 << 16, -1), 5 if geo.local_experts == 512 else 3
    number[owned] = np.arange(len(owned))
    e = number[ids[: geo.tokens]]
    token, slot = np.nonzero(e >= 0)
    e = e[token, slot]
    chunk = token // geo.chunk
    if wrong and len(e) and chunk[0] == 0:
        e[0] = (e[0] + 1) % E
    pairs = np.bincount(chunk, minlength=geo.cores)
    starts, all_ = [0], 0
    for j, n in enumerate(pairs):
        if j > starts[-1] and tiles_of(all_ + n) + E > geo.cap_tiles and len(starts) < geo.max_passes:
            starts.append(j)
            all_ = n
        else:
            all_ += n
    ends = starts[1:] + [geo.cores]
    rows = np.full((geo.rows, 16), NONE, np.int64)
    tokens = np.full((geo.max_passes * geo.cap_tiles, 32), NONE, np.int64)
    used = np.zeros(len(tokens), bool)
    jobs = np.zeros((geo.max_passes * geo.columns, numbers), np.int64)
    rounds = np.zeros((geo.max_passes, 16), np.int64)
    for p, (a, b) in enumerate(zip(starts, ends)):
        on = (chunk >= a) & (chunk < b)
        order = np.nonzero(on)[0][np.lexsort((token[on], e[on]))]
        count = np.bincount(e[on], minlength=E)
        tiles = tiles_of(count)
        first = np.cumsum(tiles) - tiles
        at = first[e[order]] * 32 + np.arange(len(order)) - (np.cumsum(count) - count)[e[order]]
        rows[token[order], slot[order]] = at
        tokens[p * geo.cap_tiles + at // 32, at % 32] = token[order]
        used[p * geo.cap_tiles : p * geo.cap_tiles + tiles.sum()] = True
        jobs[p * geo.columns : (p + 1) * geo.columns] = job_pages(count, first, geo.columns, limit or next((n for n in (1, 2, 3, 4) if tiles.sum() <= n * geo.columns and n < most), most), numbers)
        if wrong:
            jobs[[p * geo.columns, p * geo.columns + 1]] = jobs[[p * geo.columns + 1, p * geo.columns]]
        rounds[p, :2] = a * geo.chunk, min(b * geo.chunk, geo.rows)
    full = lambda x: (x, np.ones(len(x), bool))  # noqa: E731
    return dict(zip(NAMES, (full(rows), (tokens, used), full(jobs), full(rounds)))) | {"rounds used": len(starts)}


class Bench:
    def __init__(self, mesh, seed, experts, bytes_=4):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import l1_fill, moe_grouped as MG

        self.ttnn, self.mesh, self.MG, self.rust, self.l1_fill = ttnn, mesh, MG, MG.rust, l1_fill
        self.rng, self.fills, self.E, self.bytes = np.random.default_rng(seed), 0, experts, bytes_
        self.own(np.sort(self.rng.choice(512, experts, replace=False)))
        self.limit = 0  # as served

    def own(self, experts):
        """The card has these experts."""
        t, owner = self.ttnn, torch.zeros(1, 512, dtype=torch.int32)
        owner[0, experts] = 1
        self.owned, self.owner = experts, t.from_torch(owner, dtype=t.uint16, layout=t.ROW_MAJOR_LAYOUT, device=self.mesh)

    def geometry(self, rows, real):
        g = self.mesh.compute_with_storage_grid_size()
        return self.MG.geometry(real, local_experts=self.E, columns=g.x * g.y, rows=rows)

    def ids(self, ids, real, poison, host=False):
        """[rows, 10] in tiles; poison: the other columns and rows hold experts of this card and numbers
        that are no expert, with 32 bits also some whose low half is one"""
        t, x = self.ttnn, np.zeros((len(ids), 32), np.int64)
        if poison:
            x[:] = np.resize(np.concatenate([self.owned[:7], POISON[self.bytes]]), x.shape)
            if self.bytes == 4:
                x[:, 3::5] = 0x7FC00000 + self.owned[3]
        x[: real if poison else len(ids), :10] = ids[: real if poison else len(ids)]
        x = torch.from_numpy(x).to(torch.int32).view(1, 1, len(ids), 32)
        return t.from_torch(x, dtype={2: t.uint16, 4: t.uint32}[self.bytes], layout=t.TILE_LAYOUT, **({} if host else {"device": self.mesh}))

    def dirty(self, l1=True):
        """free DRAM holds OLD, free L1 one of FILLS"""
        t = self.ttnn
        for _ in range(2):  # both ends of the free memory, should the allocator change sides
            x = t.from_torch(torch.full((1, 1, 6144, 1024), OLD, dtype=torch.int32), dtype=t.uint32, layout=t.ROW_MAJOR_LAYOUT, device=self.mesh)
            t.deallocate(x)
        if l1:
            self.l1_fill.fill(self.mesh, 1 << 20, pattern=FILLS[self.fills % 3])
            self.fills += 1

    def dispatch(self, ids, geo, cores=None):
        """the four tensors. cores: fewer than all"""
        if cores or self.limit:
            return self.rust.dispatch(ids, self.owner, geo, self.limit, cores=cores)
        d = self.MG.dispatch(ids, self.owner, geo)
        return d.row_map, d.sorted_tokens, d.schedule, d.passes

    def read(self, x):
        return (self.ttnn.to_torch(x).to(torch.int64) & NONE).numpy().reshape(-1, x.shape[-1])

    def free(self, xs):
        for x in xs:
            self.ttnn.deallocate(x)


def judge(got, want, old):
    """what is wrong: {name: words}. old: pages without data have to hold OLD"""
    bad = {}
    for name, x in zip(NAMES, got):
        w, used = want[name]
        if n := int((x[: len(w)][used] != w[used]).sum()):
            bad[name] = n
        rest = np.concatenate([x[: len(w)][~used], x[len(w) :]])
        if old and (n := int((rest != OLD).sum())):
            bad[f"{name}, unused pages"] = n
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=FORMS)
    ap.add_argument("--real", type=int, nargs="*", default=None)
    ap.add_argument("--routes", nargs="*", default=["mixed"], choices=ROUTES)
    ap.add_argument("--experts", type=int, default=256, help="of this card")
    ap.add_argument("--bytes", type=int, default=4, choices=[2, 4], help="of an id; the model's have 4")
    ap.add_argument("--capacity", type=float, default=0, help="rows of the sorted buffer for each token (default: the module's, 6)")
    ap.add_argument("--arms", nargs="*", default=["plain", "poison", "few"], choices=["plain", "poison", "few"])
    ap.add_argument("--limit", type=int, default=0, choices=range(6), help="of a job's tile rows, 0: map.rs chooses")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=32 << 20) if a.trace else R.open_mesh(1)
    res, t0 = {"args": vars(a), "cases": [], "ok": False}, time.time()
    try:
        b = Bench(mesh, a.seed, a.experts, a.bytes)
        if a.capacity:
            b.MG.CAPACITY_FACTOR = a.capacity
        b.limit = a.limit
        entries, added = mesh.num_program_cache_entries, {"all": 0, "few": 0}
        for rows in a.sizes:
            reals = a.real or sorted({1, 31, 32, 33, rows - 1, rows})
            for real in [r for r in reals if r <= rows]:
                for kind in a.routes:
                    ids = routes(kind, rows, b.owned, b.rng)
                    if kind == "once" and real > b.E or kind in ("none", "once") and b.E == 512:
                        continue
                    geo = b.geometry(rows, real)
                    want = model(ids, b.owned, geo, b.limit, b.rust.JOBS_PAGE)
                    case = {"rows": rows, "real": real, "routes": kind, "rounds used": want["rounds used"], "of": geo.max_passes, "last row": int(np.where(want["row map"][0] == NONE, -1, want["row map"][0]).max()), "most rows of an expert": int(np.bincount(ids[:real].reshape(-1), minlength=512)[b.owned].max()), "bad": {}}
                    for arm in a.arms:
                        t = b.ids(ids, real, arm == "poison")
                        b.dirty(l1=arm in ("poison", "few"))
                        n = entries()
                        out = b.dispatch(t, geo, geo.cores if arm == "few" else None)
                        added["few" if arm == "few" else "all"] += entries() - n
                        got = [b.read(x) for x in out]
                        b.free([t, *out])
                        if a.expect_diff:
                            # exactly the pages with these errors, and they are noticed if there is a pair
                            bad, seen = judge(got, model(ids, b.owned, geo, b.limit, b.rust.JOBS_PAGE, wrong=True), True), judge(got, want, True)
                            if bad or bool(seen) != bool((want["row map"][0] != NONE).any()):
                                case["bad"][arm] = {"not as planted": bad, "noticed": seen}
                        elif bad := judge(got, want, True):
                            case["bad"][arm] = bad
                    res["cases"].append(case)
                    print("CASE", json.dumps(case), f"{time.time() - t0:.0f} s", flush=True)
        res["programs"] = added
        need = {"all": 3 if {"plain", "poison"} & set(a.arms) else 0}  # count, expert and map, for all sizes
        if a.trace:
            res["trace"] = {name: traced(b, a.sizes, a.routes[0], reuse) for name, reuse in (("own memory", False), ("memory used again", True))}
            print("TRACE", json.dumps(res["trace"]), flush=True)
        res["plans"] = b.rust.STATS
        res["ok"] = bool(res["cases"]) and not any(c["bad"] for c in res["cases"]) and added["all"] == need["all"] and (not a.trace or all(x["ok"] for x in res["trace"].values()))
        res["need"] = need
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", len(res["cases"]), "cases, programs", res["programs"], "need", need, "plans", res["plans"], flush=True)
    return 0 if res["ok"] else 1


def traced(b, sizes, kind, reuse):
    """One trace with a call for each size; the replay gets other ids and rubbish in the outputs. No program is built for it. reuse: as in
    the model, a call's outputs can be where the buffers between the programs of an earlier call were, which the replay writes again: then
    the pages that a call doesn't use hold those and aren't looked at. Without, all of them stay allocated, and unused pages have to be untouched."""
    t, calls, n = b.ttnn, [], b.mesh.num_program_cache_entries()
    for rows in sizes:
        geo = b.geometry(rows, rows - 5)
        calls.append([geo, b.ids(routes(kind, rows, b.owned, b.rng), rows - 5, True), None])
    tid = t.begin_trace_capture(b.mesh, cq_id=0)
    deallocate, kept = t.deallocate, []
    if not reuse:
        t.deallocate = lambda x, *a: kept.append(x)
    try:
        for c in calls:
            c[2] = b.dispatch(c[1], c[0])
    finally:
        t.deallocate = deallocate
    t.end_trace_capture(b.mesh, tid, cq_id=0)
    bad = {}
    for turn in range(2):
        wants = []
        for geo, x, out in calls:
            ids = routes(kind, geo.rows, b.owned, b.rng)
            wants.append(model(ids, b.owned, geo, b.limit, b.rust.JOBS_PAGE))
            t.copy_host_to_device_tensor(b.ids(ids, geo.tokens, True, host=True), x)
            for y in out:
                t.copy_host_to_device_tensor(t.from_torch(torch.full(tuple(y.shape), OLD, dtype=torch.int32), dtype=t.uint32, layout=t.ROW_MAJOR_LAYOUT), y)
        t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
        for i, ((geo, _, out), want) in enumerate(zip(calls, wants)):
            if x := judge([b.read(y) for y in out], want, not reuse):
                bad[f"turn {turn}, call {i}, {geo.rows} rows"] = x
    new = b.mesh.num_program_cache_entries() - n
    t.release_trace(b.mesh, tid)
    b.free([*kept, *(y for _, x, out in calls for y in (x, *out))])
    return {"calls": len(calls), "bad": bad, "new programs": new, "ok": not bad and new == 0}


if __name__ == "__main__":
    sys.exit(main())
