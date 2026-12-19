# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N16 follow-up: which MoE expert path every call takes, counted while another nc95 tool runs (n4_bench, n13_lanes_gate,
...). Hooks MoELayer.__call__ (rows per call, banked or not), MoELayer.experts_slots (indexed rows) and
experts_indexed, and the <= 16-row composed programs (tt/fused/relu2.run, tt/fused/slot_sum.run). Prints and writes
the counts at exit.

    python models/demos/blackhole/nc95/tools/n16_path_count.py --out counts.json -- n4_bench --prompts p.json --out b.json
"""

import atexit
import collections
import importlib
import json
import sys


def main():
    i = sys.argv.index("--")
    own, rest = sys.argv[1:i], sys.argv[i + 1 :]
    out = own[own.index("--out") + 1] if "--out" in own else None
    from models.demos.blackhole.nc95.tt import runtime as R

    c = collections.Counter()
    o_open = R.open_mesh

    def open_then_hook(*a, **kw):  # the model modules import after open_mesh (set_tp first)
        mesh = o_open(*a, **kw)
        if not c["_hooked"]:
            install(c)
            c["_hooked"] = 1
        return mesh

    R.open_mesh = open_then_hook

    def report():
        d = {k: v for k, v in sorted(c.items()) if v and k != "_hooked"}
        print("PATH_COUNTS", json.dumps(d, indent=1), flush=True)
        if out:
            json.dump(d, open(out, "w"), indent=1)

    atexit.register(report)
    tool = importlib.import_module(f"models.demos.blackhole.nc95.tools.{rest[0]}")
    sys.argv = [rest[0]] + rest[1:]
    tool.main()


def install(c):
    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.fused import relu2, slot_sum

    def path(T, banked):
        indexed = T < M.INDEXED_ROWS
        if banked and T > 16:
            return "grouped_fused"
        if indexed and T <= 8:
            return "experts_idx"
        if indexed and T <= 16:
            return "experts_idx_pieces" if banked else "COMPOSED_LE16"
        return "indexed_composed_17_25" if indexed else "grouped"

    o_call, o_slots, o_idx = M.MoELayer.__call__, M.MoELayer.experts_slots, M.MoELayer.experts_indexed
    o_relu2, o_slot = relu2.run, slot_sum.run

    def h_call(self, xs, *a, **kw):
        T = int(tuple(xs.shape)[-2])
        c[f"moe_call rows={T if T <= 32 else '>32'} -> {path(T, self.banked)}"] += 1
        return o_call(self, xs, *a, **kw)

    def h_slots(self, lat, *a, **kw):
        c[f"experts_slots rows={int(tuple(lat.shape)[-2])} banked={self.banked}"] += 1
        return o_slots(self, lat, *a, **kw)

    def h_idx(self, lat, *a, **kw):
        c[f"experts_indexed rows={int(tuple(lat.shape)[-2])}"] += 1
        return o_idx(self, lat, *a, **kw)

    def h_relu2(*a, **kw):
        c["relu2.run gather (<=16-row composed expert chain)" if kw.get("gather") else "relu2.run (shared expert)"] += 1
        return o_relu2(*a, **kw)

    def h_slot(*a, **kw):
        c["slot_sum.run (<=16-row composed chain)"] += 1
        return o_slot(*a, **kw)

    M.MoELayer.__call__, M.MoELayer.experts_slots, M.MoELayer.experts_indexed = h_call, h_slots, h_idx
    relu2.run, slot_sum.run = h_relu2, h_slot


if __name__ == "__main__":
    main()
