# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: which prefill segment the vLLM open and the n35_refs references pick (NC95Device.prefill_seg's rule) at a
serving config, on the simulator (the rule reads the free DRAM after the full model, states and decoders; the device
allocator is host-side, so the simulator's DRAM view is the card's). No program runs: model load + allocations only.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so PYTHONPATH=$PWD TT_METAL_HOME=/data/tt-metal \
        python models/demos/blackhole/nc95/tools/n35_seg_check.py --max-ctx 262144 --lanes 1
"""

from __future__ import annotations

import argparse
import json
import time

from models.demos.blackhole.nc95.tt import runtime as R


def rule(m) -> dict:
    """NC95Device.prefill_seg's choice at the current free DRAM (without caching it)"""
    from models.demos.blackhole.nc95.tt import model as M

    if M.PREFILL_SEG:
        return {"seg": M.PREFILL_SEG, "fixed": True}
    v = R.dram_view(m.mesh)
    budget = M.PREFILL_SEG_FRAC * v["largest_free_gb"] * 1e3
    seg = next((s for s in M.PREFILL_SEG_CHOICES if M.prefill_need_mb(s, m.max_ctx) <= budget), M.PREFILL_SEG_MIN)
    return {"seg": seg, "free_gb": round(v["free_gb"], 4), "largest_free_gb": round(v["largest_free_gb"], 4),
            "budget_mb": round(budget, 1),
            "need_mb": {s: round(M.prefill_need_mb(s, m.max_ctx), 1) for s in (*M.PREFILL_SEG_CHOICES, M.PREFILL_SEG_MIN)}}


def drop(m, decs):
    for d in decs:
        if d is None:
            continue
        d.release()
        if d in m.decoders:
            m.decoders.remove(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-ctx", type=int, required=True)
    ap.add_argument("--lanes", type=int, choices=(1, 2), required=True)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    from models.demos.blackhole.nc95.tools.nc95_vllm import NC95DeviceBackend
    from models.demos.blackhole.nc95.tt.decode import SpecDecoder
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    out = {"max_ctx": a.max_ctx, "lanes": a.lanes, "depth": a.depth}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, lanes=a.lanes, load_mtp=True)
        out["load_s"] = round(time.time() - t0, 1)
        # the vLLM backend's set (states + per-lane SpecDecoder and Decoder + the LaneSpecDecoder), no open_serving
        be = NC95DeviceBackend(m, a.lanes, a.depth, True, seg=None, open_serving=False)
        out["vllm"] = {"seg": be.seg, "info": be.seg_info, "rule_now": rule(m)}
        print("vllm", json.dumps(out["vllm"]), flush=True)
        drop(m, [*(be.one or []), *(be._multis() or [be.multi]), *be.plain])
        # the n35_refs / n23_bench set on the same states: B=1 one SpecDecoder, B=2 the LaneDriver
        if a.lanes == 1:
            d = SpecDecoder(m, be.states[0], depth=a.depth)
            out["refs"] = rule(m)
            drop(m, [d])
        else:
            d = LaneDriver(m, spec=True, states=be.states, depth=a.depth)
            out["refs"] = rule(m)
        print("refs", json.dumps(out["refs"]), flush=True)
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print("done", json.dumps({"vllm_seg": out.get("vllm", {}).get("seg"), "refs_seg": out.get("refs", {}).get("seg"),
                              "wall_s": out["wall_s"]}), flush=True)


if __name__ == "__main__":
    main()
