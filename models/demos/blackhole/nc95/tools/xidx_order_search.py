# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which of experts_idx's 96 cores should have which part of the work: the search behind the tables CORE_ORDER in
tt/fused/experts_idx/__init__.py (the C++ kernels' parts) and rust.py (the Rust kernel's). Host only.

The parts are not the same in the two: hidden pair p is on part p in C++ and on part p // 16 * 24 + p % 16 in Rust. The
Rust kernel was served with the C++ table until this was seen (2026-12-27: 4 / 9 / 12 / 11 us per call at 1 to 4 streams).
So whoever changes what a part does has to search again: `rust_parts` takes the parts from rust.core_args itself, and
tests/test_xidx_order_no_device.py fails if a table is worse than what the search finds for its parts.

Model: bytes over each NoC link per expert, w1's reads and w2's apart, as they mostly follow each other. Routes (tt-isa-documentation,
NoC/RoutingPaths.md): NoC 0 goes right, then down; NoC 1 up, then left; both wrap on the 17 x 12 grid. A link carries 64 bytes
per clock, 86.4 GB/s at 1.35 GHz. For this p150: the DRAM tiles of NoC 0's worker endpoints, Tensix columns 7 and 10 fused
off, 16 for dispatch. From tools/xfwd_links.py (q38fn/nc95-prof), which searched the C++ table. No DRAM and no time is in it,
so it finds candidates; whether one is faster only the cards can say.

    python xidx_order_search.py --parts rust --seeds 100 --processes 4     about 1.3 s per seed

Of the seeds with the least busiest links it takes the one whose exchange (h to the quarter's cores, partial sums to the
column's owner, 12 rows, NoC 1) loads its busiest link least.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import NamedTuple

WIDTH, CORES, BANKS, GBS = 11, 96, 8, 86.4  # the parts' cores are the first 96, row by row, as resid.cores_for gives them
COLUMNS = (1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15)
DRAM = ((0, 11), (0, 2), (0, 9), (0, 5), (9, 11), (9, 3), (9, 8), (9, 6))
LT, QUARTERS, ROWS = 24, 4, 12
W1_BYTES, W2_BYTES, H_TILE, PARTIAL_TILE = 24 * 576, 32 * 576, 2048, 4096


class Parts(NamedTuple):
    """reads: per part [(0 for w1 or 1 for w2, bank, bytes per expert)]; sends: [(from part, to part, bytes per call)]"""

    reads: list
    sends: list


def _parts(columns, w2_unit, sends) -> Parts:
    """columns: per part its hidden columns; a unit's bank is its number modulo 8 (tt/fused/xlayout)"""
    reads = [sorted([(0, c % BANKS, W1_BYTES) for c in cols] + [(1, unit % BANKS, W2_BYTES)]) for cols, unit in zip(columns, w2_unit)]
    return Parts(reads, [(a, b, n) for a, b, n in sends if a != b])


def rust_parts() -> Parts:
    """From the arguments that rust.core_args gives the cores, with the parts' numbers in place of the cores' coordinates.
    What the kernel does with them is in kernels/experts_idx.rs: the columns 2 * pair and 2 * pair + 1 of w1, and part
    column * QUARTERS + quarter of w2."""
    from models.demos.blackhole.nc95.tt.fused.experts_idx import rust

    made = lambda **k: SimpleNamespace(**k)  # noqa: E731
    kernel = SimpleNamespace(Columns=made, Gather=made, Args=made, Role=SimpleNamespace(Owner=made, Helper=lambda to: made(to=to)))
    args = rust.core_args(kernel, list(range(CORES)), rows=ROWS)
    sends = [(i, to, tiles * H_TILE) for i, a in enumerate(args) if a.columns for _, tiles, _, cores in a.columns.to for to in cores]
    sends += [(i, to, tiles * PARTIAL_TILE) for i, a in enumerate(args) if a.quarter for _, tiles, _, cores in a.role.to for to in cores]
    return _parts([[2 * a.columns.pair, 2 * a.columns.pair + 1] if a.columns else [] for a in args],
                  [a.column * QUARTERS + a.quarter for a in args], sends)


def cpp_parts() -> Parts:
    """As experts_idx.run gives them out for the C++ kernels (`is_a`, `n0`, `m`, `q` there): columns 2i and 2i + 1 are on
    part i, which sends them to the quarter that they belong to. A copy of the formula, unlike rust_parts: `run` has no
    function for it, and the C++ kernels are on their way out here."""
    tiles = 2 * -(-ROWS * 10 // 32)
    sends = [(i, i // 16 * LT + d, tiles * H_TILE) for i in range(64) for d in range(LT)]
    sends += [(i, i % LT, PARTIAL_TILE) for i in range(LT, CORES)]
    return _parts([[2 * i, 2 * i + 1] if i < 64 else [] for i in range(CORES)], [i % LT * QUARTERS + i // LT for i in range(CORES)], sends)


PARTS = {"rust": rust_parts, "cpp": cpp_parts}


def tile(cell: int):
    """the NoC 0 coordinates of worker `cell`, counted row by row"""
    return COLUMNS[cell % WIDTH], cell // WIDTH + 2


def path(noc: int, a, b) -> list:
    """the links between routers from tile a to tile b"""
    (x, y), out = a, []
    if noc == 0:
        while x != b[0]:
            out.append((0, x, y))
            x = (x + 1) % 17
        while y != b[1]:
            out.append((1, x, y))
            y = (y + 1) % 12
    else:
        while y != b[1]:
            out.append((1, x, y))
            y = (y - 1) % 12
        while x != b[0]:
            out.append((0, x, y))
            x = (x - 1) % 17
    return out


def busiest(parts: Parts, order) -> tuple:
    """us that the busiest link needs: w1 and w2 per expert, the exchange per call. order: part i is on worker order[i]"""
    loads = [defaultdict(int) for _ in range(3)]
    for part, reads in enumerate(parts.reads):
        for phase, bank, n in reads:
            for link in path(0, DRAM[bank], tile(order[part])):
                loads[phase][link] += n
    for a, b, n in parts.sends:
        for link in path(1, tile(order[a]), tile(order[b])):
            loads[2][link] += n
    return tuple(max(x.values()) / GBS / 1e3 for x in loads)


def find(parts: Parts, seed: int = 0, steps: int = 40000) -> tuple:
    """An order whose reads load the busiest link of each phase little: swaps, by simulated annealing"""
    way = {(b, c): path(0, DRAM[b], tile(c)) for b in range(BANKS) for c in range(CORES)}
    loads = [defaultdict(int), defaultdict(int)]

    def put(part, cell, sign):
        for phase, bank, n in parts.reads[part]:
            for link in way[bank, cell]:
                loads[phase][link] += sign * n

    def score():  # the busiest link of each phase, and a soft form of it that sees the next ones
        return sum(max(v) + 0.3e5 * sum((x / 1e5) ** 8 for x in v) ** 0.125 for v in ([*ld.values()] for ld in loads))

    rng, order, t = random.Random(seed), list(range(CORES)), 4000.0
    for part, cell in enumerate(order):
        put(part, cell, 1)
    now = score()
    for _ in range(steps):
        i, j = rng.randrange(CORES), rng.randrange(CORES)
        if i == j:
            continue
        put(i, order[i], -1), put(j, order[j], -1), put(i, order[j], 1), put(j, order[i], 1)
        new = score()
        if new <= now or rng.random() < math.exp((now - new) / t):
            order[i], order[j], now = order[j], order[i], new
        else:
            put(i, order[j], -1), put(j, order[i], -1), put(i, order[i], 1), put(j, order[j], 1)
        t *= 0.9998
    return tuple(order)


def _job(x):
    return x[1], find(PARTS[x[0]](), x[1])


def main(argv=None) -> int:
    from models.demos.blackhole.nc95.tt.fused import experts_idx

    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", choices=PARTS, required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--processes", type=int, default=2)
    a = ap.parse_args(argv)
    parts, show = PARTS[a.parts](), lambda name, o: print(f"{name:12s} w1 %.2f  w2 %.2f us per expert, exchange %.1f us per call" % busiest(parts, o))
    show("row by row", range(CORES))
    show("C++ table", experts_idx.CORE_ORDER)
    show("Rust table", experts_idx.XR.CORE_ORDER)
    with ProcessPoolExecutor(a.processes) as pool:
        found = [(busiest(parts, o), seed, o) for seed, o in pool.map(_job, [(a.parts, s) for s in range(a.seeds)])]
    least = min(w1 + w2 for (w1, w2, _), *_ in found)
    best = sorted((x for x in found if x[0][0] + x[0][1] <= least + 1e-9), key=lambda x: (x[0][2], x[1]))
    print(f"{len(best)} of {a.seeds} seeds have the least busiest links; their exchange {best[0][0][2]:.1f} to {best[-1][0][2]:.1f}")
    show(f"seed {best[0][1]}", best[0][2])
    print("CORE_ORDER =", best[0][2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
