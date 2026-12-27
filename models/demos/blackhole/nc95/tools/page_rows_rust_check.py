# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""page_rows.translate in Rust (tt/fused/page_rows/rust.py) against the C++ kernel and the host, on the simulator or a card.

--sizes are rows of a call, one after the other in the given order. For each size and each of --lanes (rows of the page table) a
call in place, and one that writes to rows of a larger tensor. The ids are of these kinds, row after row:

  random    of the whole lane, some 0xFFFFFFFF in between
  sorted    ascending, 0xFFFFFFFF from some place on, as a prompt's first rows have it
  ends      only the first and the last page of the table, and their first and last rows
  none      only 0xFFFFFFFF

Compared, all words: the output with the host's rule and with C++'s output, the rows of a larger output that aren't the call's (they
have to hold what they did), and the ids when the output is another tensor. Free L1 holds rubbish before each call. The page tables
are random, each lane's another one, with block 0 for some entries that no id uses.

  few       the same with only as many cores as --few says, so that each does several rows
  trace     (--trace) calls of all sizes in one recording, then replayed twice with other ids and another page table

At the end: programs that the Rust calls added, 1 for all sizes, lanes and both forms, and with `few` one more.
--expect-diff: with TT_METAL_RUST_FLAGS=--wrong, exactly the planted error (the first id of a call has its last bit wrong).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python QWEN38_TP=1 \\
        python models/demos/blackhole/nc95/tools/page_rows_rust_check.py --sizes 3 64 --out x.json
"""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from models.demos.blackhole.nc95.tt import runtime as R

NONE = 0xFFFFFFFF
K = 2048
OLD = 0x5A5A5A5A  # what the output's other rows hold
FILLS = (0x7FC07F80, 0x00000000, 0xFFFFFFFF)  # what free L1 holds
KINDS = ("random", "sorted", "ends", "none")


def ids_of(rows, blocks, bs, rng, kinds=KINDS, start=0):
    """[rows, 2048]: row r is of kind (start + r) % 4"""
    n, x = blocks * bs, np.zeros((rows, K), np.int64)
    for r in range(rows):
        kind = kinds[(start + r) % len(kinds)]
        if kind == "none":
            x[r] = NONE
        elif kind == "ends":
            x[r] = rng.integers(0, bs, K) + rng.integers(0, 2, K) * (blocks - 1) * bs
            x[r, :4] = 0, bs - 1, n - bs, n - 1
        else:
            x[r] = rng.integers(0, n, K)
            if kind == "sorted":
                x[r].sort()
                x[r, rng.integers(0, K + 1) :] = NONE
            else:
                x[r, rng.random(K) < 0.1] = NONE
    return x


def tables(lanes, width, blocks, rng):
    """[lanes, width]: each lane's blocks in the pool, all different, 0 after its last one"""
    x = np.zeros((lanes, width), np.int64)
    for lane in range(lanes):
        x[lane, :blocks] = 1 + rng.permutation(4 * width)[:blocks]
    return x


def pooled(ids, table, bs):
    at = np.minimum(ids // bs, len(table) - 1)
    return np.where(ids == NONE, NONE, table[at] * bs + ids % bs)


def planted(want):
    """what a kernel with --wrong gives instead"""
    want = want.copy()
    want[0, 0] ^= 1
    return want


class Bench:
    def __init__(self, mesh, width, blocks, bs, seed):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import l1_fill, page_rows
        from models.demos.blackhole.nc95.tt.fused.page_rows import rust

        self.ttnn, self.mesh, self.page_rows, self.rust, self.l1_fill = ttnn, mesh, page_rows, rust, l1_fill
        self.rng, self.fills = np.random.default_rng(seed), 0
        self.width, self.blocks, self.bs = width, blocks, bs
        self.host = tables(32, width, blocks, self.rng)
        self.table = self.tensor(self.host, ttnn.int32)

    def tensor(self, x, dtype=None, host=False):
        t = self.ttnn
        x = torch.from_numpy(np.asarray(x, np.int64).astype(np.uint32).astype(np.int32))[None, None]
        return t.from_torch(x, dtype=dtype or t.uint32, layout=t.ROW_MAJOR_LAYOUT, **({} if host else {"device": self.mesh}))

    def view(self, lane):
        """as tt/paged.PageView"""
        lbs = self.bs.bit_length() - 1
        return SimpleNamespace(table=self.table, lane=lane, bs=self.bs, lbs=lbs, width=self.width, page_bytes=4 * self.width,
                               args=lambda: [self.table.buffer_address(), lane, 4 * self.width, lbs])

    def read(self, x):
        return (self.ttnn.to_torch(x).to(torch.int64) & NONE).numpy().reshape(-1, K)

    def call(self, arm, ids, lane, out=None, first=0, cores=None):
        os.environ[self.rust.SWITCH] = "0" if arm == "cpp" else "1"
        return self.page_rows.translate(ids, self.view(lane), cores, **({} if out is None else dict(out=out, out_row0=first)))

    def dirty(self):
        self.l1_fill.fill(self.mesh, 1 << 20, pattern=FILLS[self.fills % 3])
        self.fills += 1


def judge(got, want, first=0):
    """numbers of wrong words: {what: n}. got: all rows of the output, of which the call's start with `first`"""
    mine = got[first : first + len(want)]
    rest = np.concatenate([got[:first], got[first + len(want) :]])
    return {k: int(n) for k, n in (("rows", (mine != want).sum()), ("other rows", (rest != OLD).sum())) if n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[1, 3, 12, 64, 1024, 8192])
    ap.add_argument("--lanes", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--width", type=int, default=128, help="blocks that a lane's page table has room for")
    ap.add_argument("--blocks", type=int, default=120, help="blocks that a lane has")
    ap.add_argument("--bs", type=int, default=2048, help="rows of a block")
    ap.add_argument("--few", type=int, default=0, help="cores of an arm with fewer")
    ap.add_argument("--no-cpp", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=32 << 20) if a.trace else R.open_mesh(1)
    res, t0 = {"args": vars(a), "cases": [], "ok": False}, time.time()
    try:
        b = Bench(mesh, a.width, a.blocks, a.bs, a.seed)
        entries, added = mesh.num_program_cache_entries, {"cpp": 0, "rust": 0, "few": 0}
        for i, rows in enumerate(a.sizes):
            for lane in a.lanes:
                ids = ids_of(rows, a.blocks, a.bs, b.rng, start=i + lane)
                want = pooled(ids, b.host[lane], a.bs)
                case = {"rows": rows, "lane": lane, "none": round(float((ids == NONE).mean()), 3), "bad": {}}
                for arm in ([] if a.no_cpp else ["cpp"]) + ["rust"] + ["few"] * bool(a.few):
                    for form in ("in place", "rows of another"):
                        x, first = b.tensor(ids), (0 if form == "in place" else 5 + lane)
                        out = None if form == "in place" else b.tensor(np.full((first + rows + 2, K), OLD))
                        b.dirty()
                        n = entries()
                        y = b.call(arm, x, lane, out, first, a.few if arm == "few" else None)
                        added[arm] += entries() - n
                        got = b.read(y)
                        bad = judge(got, planted(want) if a.expect_diff and arm != "cpp" else want, first)
                        if out is not None:
                            if n := int((b.read(x) != ids).sum()):
                                bad["ids"] = n
                            b.ttnn.deallocate(out)
                        if a.expect_diff and arm != "cpp" and not judge(got, want, first):
                            bad["not noticed"] = 1
                        if bad:
                            case["bad"][f"{arm}, {form}"] = bad
                        b.ttnn.deallocate(x)
                res["cases"].append(case)
                print("CASE", json.dumps(case), f"{time.time() - t0:.0f} s", flush=True)
        res["programs"], res["need"] = added, {"rust": 1, "few": int(bool(a.few))}
        if a.trace:
            res["trace"] = traced(b, a)
            print("TRACE", json.dumps(res["trace"]), flush=True)
        res["ran"] = b.rust.RAN
        res["ok"] = bool(res["cases"]) and not any(c["bad"] for c in res["cases"]) and all(added[k] == n for k, n in res["need"].items())
        res["ok"] = res["ok"] and not res["ran"]["cpp_because"] and res["ran"]["rust"] > 0 and (not a.trace or res["trace"]["ok"])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", len(res["cases"]), "cases, programs", res["programs"], "need", res["need"], flush=True)
    return 0 if res["ok"] else 1


def traced(b, a):
    """One recording with both forms for each size and lane; each replay gets other ids and other page tables. No program is built for it."""
    t, calls, n = b.ttnn, [], b.mesh.num_program_cache_entries()
    for rows in a.sizes:
        for lane in a.lanes:
            for first in (0, 3):
                x = b.tensor(np.zeros((rows, K)))
                calls.append((rows, lane, first, x, b.tensor(np.full((rows + first, K), OLD)) if first else None))
    tid = t.begin_trace_capture(b.mesh, cq_id=0)
    for rows, lane, first, x, out in calls:
        b.call("rust", x, lane, out, first)
    t.end_trace_capture(b.mesh, tid, cq_id=0)
    bad = {}
    for turn in range(2):
        b.host = tables(32, b.width, b.blocks, b.rng)
        t.copy_host_to_device_tensor(b.tensor(b.host, t.int32, host=True), b.table)
        wants = []
        for rows, lane, first, x, out in calls:
            ids = ids_of(rows, b.blocks, b.bs, b.rng, start=turn)
            wants.append(pooled(ids, b.host[lane], b.bs))
            t.copy_host_to_device_tensor(b.tensor(ids, host=True), x)
        t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
        for i, ((rows, lane, first, x, out), want) in enumerate(zip(calls, wants)):
            if wrong := judge(b.read(x if out is None else out), want, first):
                bad[f"turn {turn}, call {i}, {rows} rows"] = wrong
    new = b.mesh.num_program_cache_entries() - n
    t.release_trace(b.mesh, tid)
    return {"calls": len(calls), "bad": bad, "new programs": new, "ok": not bad and new == 0}


if __name__ == "__main__":
    sys.exit(main())
