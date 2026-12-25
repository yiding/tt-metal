# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N33: DRAM high-water of one prefill forward with the dead-tensor frees off / on (tt/model.PREFILL_FREE), on a block
subset (default gdp-none, dsa+moe, gdp+moe), from a ttnn graph capture. Peaks are linear in rows, so a short run on
the simulator (--rows 1024) is enough to check the frees. --dispatch no (NO_DISPATCH capture) is fast but its buffer
events do not carry distinct addresses, so its live-set accounting (and peak) is wrong: use it only to smoke the path.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 \
        python models/demos/blackhole/nc95/tools/n33_free_peak.py --rows 1024 --out free_peak.json
"""

import argparse
import dataclasses
import json

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n26_seg_peak import Scopes, peak_of
from models.demos.blackhole.nc95.tt import runtime as R


def events_of(graph, banks):
    """[kind, label, device, address, MB per card] for the DRAM buffer events, in order ("A" allocate, "D" free);
    label = innermost N26| scope (op | nc95 frames)"""
    out, stack = [], []
    for n in graph:
        t, p = n["node_type"], n.get("params") or {}
        if t == "function_start":
            stack.append(p.get("name", ""))
        elif t == "function_end":
            if stack:
                stack.pop()
        elif t in ("buffer_allocate", "buffer_deallocate") and p.get("type") == "DRAM":
            lab = next((x[4:] for x in reversed(stack) if x.startswith("N26|")), "")
            out.append(["A" if t == "buffer_allocate" else "D", lab, int(p["device_id"]), int(p["address"]),
                        round(int(p["max_size_per_bank"]) * banks / 1e6, 3)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--rows", type=int, nargs="+", default=[8192])
    ap.add_argument("--mtp", action="store_true", help="also capture the drafter's prefill pass (mtp_step)")
    ap.add_argument("--dispatch", choices=["no", "yes"], default="yes")
    ap.add_argument("--events", default="", help="also dump the DRAM buffer events (label, alloc/free, MB) here")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn
    from ttnn._ttnn import graph as G

    out = {"args": vars(a), "load_start": load_avg(), "runs": []}
    mesh = R.open_mesh(2)
    ev = []
    from models.demos.blackhole.nc95.tt import model as M

    try:
        banks = int(ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).num_banks)
        m = M.NC95Device(mesh, max_ctx=max(a.rows), blocks=a.blocks, load_mtp=a.mtp)
        # the fused-resid path needs every block of the plan built: narrow the plan to the subset
        m.d = dataclasses.replace(m.d, blocks=tuple(m.d.blocks[i] for i in sorted(a.blocks)))
        mode = G.RunMode.NO_DISPATCH if a.dispatch == "no" else G.RunMode.NORMAL
        for rows in a.rows:
            for free in (False, True):
                M.PREFILL_FREE = free
                st = m.new_state(mtp=a.mtp)
                before = R.dram_view(mesh)
                G.begin_graph_capture(mode)
                try:
                    with Scopes():
                        h = m.forward([1] * rows, st)
                finally:
                    g = G.end_graph_capture()
                pk, top, net = peak_of(g, banks, top=12)
                if a.events:
                    ev.append({"rows": rows, "free": free, "events": events_of(g, banks)})
                r = {"rows": rows, "free": free, "peak_mb": round(pk / 1e6, 1), "net_mb": round(net / 1e6, 1),
                     "top": top, "free_gb_before": before["free_gb"]}
                out["runs"].append(r)
                print(json.dumps({k: r[k] for k in ("rows", "free", "peak_mb", "net_mb")}), flush=True)
                if a.mtp:
                    G.begin_graph_capture(mode)
                    try:
                        with Scopes():
                            gm = m.mtp_step([1] * rows, h, st, 0)
                    finally:
                        g = G.end_graph_capture()
                    pk, top, net = peak_of(g, banks, top=12)
                    rm = {"rows": rows, "free": free, "kind": "mtp", "peak_mb": round(pk / 1e6, 1),
                          "net_mb": round(net / 1e6, 1), "top": top}
                    out["runs"].append(rm)
                    if a.events:
                        ev.append({"rows": rows, "free": free, "kind": "mtp", "events": events_of(g, banks)})
                    print(json.dumps({k: rm[k] for k in ("kind", "rows", "free", "peak_mb", "net_mb")}), flush=True)
                    del gm
                del h, st
    finally:
        if a.events:
            json.dump(ev, open(a.events, "w"))
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
