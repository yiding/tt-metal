# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which of experts_idx's 96 cores should have which part of the work, and which hidden column each part: the search behind the tables
CORE_ORDER and HIDDEN_OF in tt/fused/experts_idx/rust.py. Host only.

Whoever changes what a part does has to search again (2026-12-27: with an order that had been searched for other parts the kernel was
4 / 9 / 12 / 11 us per call longer at 1 to 4 streams). `served_parts` takes the parts from rust.core_args itself, and
tests/test_xidx_order_no_device.py fails if the table is worse than what the search finds for them.

Model: bytes over each NoC link per expert, w1's reads and w2's apart, as they mostly follow each other. Routes (tt-isa-documentation,
NoC/RoutingPaths.md): NoC 0 goes right, then down; NoC 1 up, then left; both wrap on the 17 x 12 grid. A link carries 64 bytes
per clock, 86.4 GB/s at 1.35 GHz. For this p150: the DRAM tiles of NoC 0's worker endpoints, Tensix columns 7 and 10 fused
off, 16 for dispatch. From tools/xfwd_links.py (q38fn/nc95-prof), which had it first.

A bank alone needs longer for its readers (1.7 us per expert) than a link that they fill (1.3). So more isn't to be gained than links on
which never more readers meet than one bank has, and every seed reaches that. Such tables still differ on the cards, by up to 24 us per call
at 4 streams (2026-12-28, 46 tables), and nothing in this model says which is good. So it finds candidates, and the cards choose.

    python xidx_order_search.py --seeds 100 --processes 4     about 1 s per seed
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
QUARTERS, HIDDEN, ROWS = 4, 16, 12
W1_BYTES, W2_BYTES, H_TILE, PARTIAL_TILE = 24 * 576, 32 * 576, 2048, 4096


class Parts(NamedTuple):
    """reads: per part [(0 for w1 or 1 for w2, bank, bytes per expert)]; sends: [(from part, to part, bytes per call)]"""

    reads: list
    sends: list


def _parts(columns, w2_unit, sends, w2_bytes=W2_BYTES) -> Parts:
    """columns: per part its hidden columns; a unit's bank is its number modulo 8 (tt/fused/xlayout)"""
    reads = [sorted([(0, c % BANKS, W1_BYTES) for c in cols] + [(1, unit % BANKS, w2_bytes)]) for cols, unit in zip(columns, w2_unit)]
    return Parts(reads, [(a, b, n) for a, b, n in sends if a != b])


def served_parts(hidden_of=None) -> Parts:
    """From the arguments that rust.core_args gives the cores (hidden_of: other hidden columns than rust.HIDDEN_OF), with the parts' numbers in place of the cores' coordinates.
    What the kernel does with them is in kernels/experts_idx.rs: column `hidden` of w1, and half of a piece of w2,
    piece column * 2 + quarter // 2."""
    from models.demos.blackhole.nc95.tt.fused.experts_idx import rust

    made = lambda **k: SimpleNamespace(**k)  # noqa: E731
    kernel = SimpleNamespace(HiddenColumn=made, Gather=made, Args=made, Role=SimpleNamespace(Owner=made, Helper=lambda to: made(to=to)))
    args = rust.core_args(kernel, list(range(CORES)), rows=ROWS, hidden_of=hidden_of or rust.HIDDEN_OF)
    pieces = rust.HIDDEN * rust.QUARTERS // rust.PIECE
    sends = [(i, to, tiles * H_TILE) for i, a in enumerate(args) if a.own for _, tiles, _, cores in a.own.to for to in cores]
    sends += [(i, to, tiles * PARTIAL_TILE) for i, a in enumerate(args) if a.quarter for _, tiles, _, cores in a.role.to for to in cores]
    return _parts([[a.own.hidden] if a.own else [] for a in args],
                  [a.column * pieces + a.quarter * pieces // QUARTERS for a in args], sends, W2_BYTES * pieces // QUARTERS)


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


def find(seed: int = 0, steps: int = 150000) -> tuple:
    """An order, and which hidden column each part with one has (rust.HIDDEN_OF), so that few readers share a link: swaps of two
    parts' cores or of two parts' hidden columns, by simulated annealing"""
    columns = [[*range(HIDDEN)] for _ in range(QUARTERS)]
    reads = served_parts(columns).reads
    w1, w2 = ([next((bank for p, bank, _ in part if p == phase), None) for part in reads] for phase in (0, 1))
    way = {(b, c): path(0, DRAM[b], tile(c)) for b in range(BANKS) for c in range(CORES)}
    number = {link: i for i, link in enumerate(dict.fromkeys(link for links in way.values() for link in links))}
    way = {k: [number[link] for link in links] for k, links in way.items()}
    readers = [[0] * len(number) for _ in range(2)]
    # A link that carries all of one bank is full enough, as some always do: each reader more than that costs much.
    price = [[(n / top) ** 6 + 3 * max(n - top, 0) for n in range(CORES + 1)] for top in (w1.count(0), w2.count(0))]

    def put(banks, cell, sign) -> float:
        """the change of the price if a part that reads from these banks (of w1, of w2) comes to this cell, or leaves it"""
        cost = 0.0
        for bank, n, p in zip(banks, readers, price):
            for link in way[bank, cell] if bank is not None else ():
                cost += p[n[link] + sign] - p[n[link]]
                n[link] += sign
        return cost

    rng, order, t = random.Random(seed), [*range(CORES)], 3.0
    rng.shuffle(order)
    for part, cell in enumerate(order):
        put((w1[part], w2[part]), cell, 1)
    colder = (0.004 / t) ** (1 / steps)
    for _ in range(steps):
        columns_only = rng.random() < 0.3
        if columns_only:  # two hidden columns of a quarter
            q = rng.randrange(QUARTERS)
            c, e = rng.randrange(HIDDEN), rng.randrange(HIDDEN)
            i, j = q * CORES // QUARTERS + c, q * CORES // QUARTERS + e
            if w1[i] == w1[j]:
                continue
            old = [((w1[i], None), order[i]), ((w1[j], None), order[j])]
            new = [((w1[j], None), order[i]), ((w1[i], None), order[j])]
        else:  # the cores of two parts
            i, j = rng.randrange(CORES), rng.randrange(CORES)
            if i == j:
                continue
            a, b = (w1[i], w2[i]), (w1[j], w2[j])
            old, new = [(a, order[i]), (b, order[j])], [(a, order[j]), (b, order[i])]
        cost = 0.0
        for places, sign in ((old, -1), (new, 1)):
            for banks, cell in places:
                cost += put(banks, cell, sign)
        if cost <= 0 or rng.random() < math.exp(-cost / t):
            if columns_only:
                w1[i], w1[j] = w1[j], w1[i]
                columns[q][c], columns[q][e] = columns[q][e], columns[q][c]
            else:
                order[i], order[j] = order[j], order[i]
        else:
            for places, sign in ((new, -1), (old, 1)):
                for banks, cell in places:
                    put(banks, cell, sign)
        t *= colder
    return tuple(order), tuple(map(tuple, columns))


def _job(seed):
    order, hidden_of = find(seed)
    return busiest(served_parts(hidden_of), order), seed, order, hidden_of


def main(argv=None) -> int:
    from models.demos.blackhole.nc95.tt.fused.experts_idx import rust

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--first", type=int, default=0, help="the first seed")
    ap.add_argument("--processes", type=int, default=2)
    a = ap.parse_args(argv)
    show = lambda name, x: print(f"{name:12s} w1 %.2f  w2 %.2f us per expert, exchange %.1f us per call" % x)  # noqa: E731
    show("row by row", busiest(served_parts([range(HIDDEN)] * QUARTERS), range(CORES)))
    show("as it is", busiest(served_parts(), rust.CORE_ORDER))
    with ProcessPoolExecutor(a.processes) as pool:
        for links, seed, order, hidden_of in sorted(pool.map(_job, range(a.first, a.first + a.seeds)), key=lambda x: (x[0][0] + x[0][1], x[0][2], x[1])):
            show(f"seed {seed}", links)
            print("CORE_ORDER =", order, "\nHIDDEN_OF =", hidden_of)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
