# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""XI1 step 4a (host only): which DRAM banks experts_idx's weight reads hit over time, for column orders of the A cores.

Layout from tt/fused/xlayout (Layout.unit: w1 unit (e, column n) -> bank n % 8, w2 unit (e, m, q) -> (4m + q) % 8),
core plan as experts_idx.run builds it (96 cores, A cores i < 64 with columns n0 = 2i, 2i + 1, B core i = (q, m) =
(i // 24, i % 24)). Column orders (the step at which A core i reads which of its two columns):
  old    (0, 1) on every core (today)
  par    odd i read (1, 0)                       (the first idea; does not balance: 2i % 8 depends on i % 4 only)
  quad   i with bit 2 set read (1, 0)            (flip = (i >> 2) & 1: every slot 8 A cores per bank)
Outputs:
  lockstep   per read slot k (every core issuing its k-th unit together): cores per bank, w1 and w2 phases and the
             prefetch window (B-only cores' first W2_SLOTS w2 units next to the A cores' w1)
  fluid      a processor-sharing bank model (one read in flight per core, request latency, bank bandwidth shared by its
             active reads, cb_w1 / cb_w2 depths, w2 consumption only after h): w1 phase end and read end per order
  noc        NoC1 read responses (DRAM endpoint -> core: up, then left, torus; BH legacy worker endpoints from
             soc_descriptors/blackhole_140_arch.yaml; logical x 0..10 -> physical 1-6, 11-15, y + 2): flows per link
             and per endpoint during each w1 column step

    python models/demos/blackhole/nc95/tools/xi1_bank_sweep.py --nu 9 18 27 34
"""

from __future__ import annotations

import argparse
import collections
import json

BANKS, LT, HT, Q, NA_COLS, NB = 8, 24, 128, 4, 2, 96
NA = HT // NA_COLS
KQ = HT // Q
W1_BYTES, W2_BYTES = 24 * 576, 32 * 576
W1_SLOTS, W2_SLOTS = 4, 6
ORDERS = ("old", "par", "quad")
# BH: legacy NoC1 worker endpoint per DRAM channel (dram[ch][worker_endpoint[1]]), bank b = channel b
DRAM_NOC1 = {0: (0, 1), 1: (0, 10), 2: (0, 4), 3: (0, 7), 4: (9, 1), 5: (9, 10), 6: (9, 4), 7: (9, 7)}
PHYS_X = (1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15)  # logical x 0..10 (x 7, 10 harvested, 16 dispatch on these cards)
GRID_X, GRID_Y, GRID_W = 17, 12, 11


def layouts():
    from models.demos.blackhole.nc95.tt.fused.xlayout import Layout

    return Layout(E=256, KT=LT, NT=HT, BW=1, KS=1), Layout(E=256, KT=HT, NT=LT, BW=1, KS=Q)


def flip(order: str, i: int) -> int:
    return {"old": 0, "par": i & 1, "quad": (i >> 2) & 1}[order]


def columns(order: str, i: int) -> list[int]:
    """A core i's columns in read order (the kernel: n = n0 + (c ^ flip))"""
    return [NA_COLS * i + (c ^ flip(order, i)) for c in range(NA_COLS)]


def plan(order: str, nu: int, e0: int = 0):
    """per core: list of (kind, bank, bytes) in read order; expert ids e0.. (banks do not depend on them)"""
    l1, l2 = layouts()
    out = []
    for i in range(NB):
        q, m = i // LT, i % LT
        seq = []
        if i < NA:
            for n in columns(order, i):
                seq += [("w1", l1.unit(e0 + v, n, 0)[0], W1_BYTES) for v in range(nu)]
        seq += [("w2", l2.unit(e0 + v, m, q)[0], W2_BYTES) for v in range(nu)]
        out.append(seq)
    return out


def lockstep(order: str, nu: int) -> dict:
    """slot k: bank histogram of the k-th unit of every core (A cores' w1 slots 0 .. 2 nu - 1 with the B-only cores'
    w2 prefetch at slots < W2_SLOTS; then the B phase: every core's w2)"""
    p = plan(order, nu)
    a_w1 = [[s for s in seq if s[0] == "w1"] for seq in p[:NA]]
    w2 = [[s for s in seq if s[0] == "w2"] for seq in p]
    slots = []
    for k in range(NA_COLS * nu):
        h = [0] * BANKS
        for seq in a_w1:
            h[seq[k][1]] += 1
        pre = [0] * BANKS
        if k < W2_SLOTS:
            for seq in w2[NA:]:
                if k < len(seq):
                    pre[seq[k][1]] += 1
        slots.append({"w1": h, "prefetch": pre})
    b = [0] * BANKS
    for seq in w2:
        b[seq[0][1]] += 1  # a core's w2 bank is the same for every unit
    a_only = [0] * BANKS
    for seq in w2[:NA]:
        a_only[seq[0][1]] += 1
    return {"slots": slots, "w2_all": b, "w2_a_cores_only": a_only}


def fluid(order: str, nu: int, bank_gbs: float = 46.0, lat_us: float = 0.6, core_gbs: float = 86.0,
          a_unit_us: float = 1.5, b_unit_us: float = 2.0, tail_us: float = 8.0, dt: float = 0.05) -> dict:
    """processor sharing per bank (bank_gbs shared by its transferring reads), one read in flight per core (lat_us,
    then transfer capped at core_gbs). A compute consumes a w1 unit in a_unit_us (cb_w1 W1_SLOTS deep); h ready =
    last A core's w1 consumed + tail_us; w2: W2_SLOTS ahead of a B compute that starts at h ready, b_unit_us a unit."""
    p = plan(order, nu)
    n = len(p)
    idx = [0] * n
    state = [None] * n  # (kind, bank, bytes_left, lat_left)
    w1_done, w2_done = [0] * n, [0] * n
    w1_used, w2_used = [0.0] * n, [0.0] * n  # consumption progress in units
    t, t_h, t_w1_end = 0.0, None, None
    bank_busy = [0.0] * BANKS
    while True:
        # issue
        for i in range(n):
            if state[i] is None and idx[i] < len(p[i]):
                kind, bank, b = p[i][idx[i]]
                if kind == "w1" and w1_done[i] - int(w1_used[i]) >= W1_SLOTS:
                    continue
                if kind == "w2" and w2_done[i] - int(w2_used[i]) >= W2_SLOTS:
                    continue
                state[i] = [kind, bank, float(b), lat_us]
        active = collections.Counter(s[1] for s in state if s is not None and s[3] <= 0)
        for b in active:
            bank_busy[b] += dt
        for i in range(n):
            s = state[i]
            if s is None:
                continue
            if s[3] > 0:
                s[3] -= dt
                continue
            s[2] -= min(bank_gbs / active[s[1]], core_gbs) * 1e3 * dt  # GB/s -> bytes per us
            if s[2] <= 0:
                if s[0] == "w1":
                    w1_done[i] += 1
                else:
                    w2_done[i] += 1
                state[i] = None
                idx[i] += 1
        # consume
        for i in range(NA):
            if w1_used[i] < w1_done[i]:
                w1_used[i] = min(w1_done[i], w1_used[i] + dt / a_unit_us)
        if t_w1_end is None and all(w1_used[i] >= NA_COLS * nu for i in range(NA)):
            t_w1_end = t
            t_h = t + tail_us
        if t_h is not None and t >= t_h:
            for i in range(n):
                if w2_used[i] < w2_done[i]:
                    w2_used[i] = min(w2_done[i], w2_used[i] + dt / b_unit_us)
        t += dt
        if all(u >= nu for u in w2_used):
            break
    w1_read_end = t_w1_end  # consumption end ~ read end + one unit
    return {"w1_end_us": round(w1_read_end, 2), "end_us": round(t, 2), "bank_busy_us": [round(x, 1) for x in bank_busy]}


def route_noc1(src, dst):
    """links (from, to) of a NoC1 packet src -> dst: up (y - 1, wrapping), then left (x - 1, wrapping)"""
    (x, y), out = src, []
    while y != dst[1]:
        ny = (y - 1) % GRID_Y
        out.append(((x, y), (x, ny)))
        y = ny
    while x != dst[0]:
        nx = (x - 1) % GRID_X
        out.append(((x, y), (nx, y)))
        x = nx
    return out


def core_xy(i: int):
    return PHYS_X[i % GRID_W], i // GRID_W + 2


def noc(order: str) -> dict:
    """per w1 column step c: flows per link / per DRAM endpoint for the 64 A cores' read responses"""
    l1, _ = layouts()
    out = {}
    for c in range(NA_COLS):
        links, ends = collections.Counter(), collections.Counter()
        for i in range(NA):
            bank = l1.unit(0, columns(order, i)[c], 0)[0]
            ends[bank] += 1
            for lk in route_noc1(DRAM_NOC1[bank], core_xy(i)):
                links[lk] += 1
        top = links.most_common(3)
        out[f"col_step{c}"] = {"endpoint_flows": [ends[b] for b in range(BANKS)], "max_link_flows": top[0][1],
                               "top_links": [[list(a), list(b), k] for (a, b), k in top]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu", type=int, nargs="*", default=[9, 18, 27, 34])
    ap.add_argument("--orders", nargs="*", default=list(ORDERS), choices=ORDERS)
    ap.add_argument("--bank-gbs", type=float, nargs="*", default=[46.0, 56.0])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = {"lockstep": {}, "fluid": {}, "noc": {}}
    for o in a.orders:
        ls = lockstep(o, 8)
        s0, s2 = ls["slots"][0], ls["slots"][8]
        print(f"{o:5s} w1 slot col-step0 {s0['w1']} col-step1 {s2['w1']} | B-only prefetch {s0['prefetch']} | "
              f"w2 all {ls['w2_all']} w2 A cores only {ls['w2_a_cores_only']}")
        res["lockstep"][o] = ls
        res["noc"][o] = noc(o)
        print(f"      noc1 {json.dumps({k: (v['endpoint_flows'], v['max_link_flows']) for k, v in res['noc'][o].items()})}")
    for bg in a.bank_gbs:
        for nu in a.nu:
            row = {o: fluid(o, nu, bank_gbs=bg) for o in a.orders}
            res["fluid"][f"{bg}/{nu}"] = row
            print(f"fluid bank {bg} GB/s nu {nu}: " + "  ".join(
                f"{o} w1 {r['w1_end_us']} end {r['end_us']}" for o, r in row.items()))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
