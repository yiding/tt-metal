# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 stage 4 references: n23_bench's B=1 / B=2 loops, greedy, sampled (min_p 0.005, the server's default) and
sampled at min_p 0 (a request's own min_p), all on ONE model open, at the config the vLLM
server opens (max_ctx, lanes, MTP depth, and the prefill segment from the same rule: NC95Device.prefill_seg, unless
NC95_PREFILL_SEG fixes it). Each mode writes an n23_bench-format JSON (what n35_serve_gate --ref-* reads) with the
segment it actually used ("seg", "seg_info"). --lane-swap (B=2): the sampled modes also hold every prompt's tokens on
each lane (b2.<arm>.by_lane), since the device keys its draws by tile row: a seeded request served on lane 1 draws
differently from the same request on lane 0, and the server's lane depends on what else is running.

    PYTHONPATH=$PWD TT_METAL_HOME=/data/tt-metal python models/demos/blackhole/nc95/tools/n35_refs.py \
        --prompts bench_prompts.json --order capital math code long --batch 1 --max-ctx 262144 \
        --out-greedy ref_b1_greedy.json --out-sampled ref_b1_sampled.json --out-min-p0 ref_b1_min_p0.json
"""

from __future__ import annotations

import argparse
import json
import time

from models.demos.blackhole.nc95.tools import n23_bench as B
from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S


def lane_swap(m, states, arm, P, ids, params_for):
    """{id: {lane: gen}}: the ids in pairs (ids[0], ids[1]), ... each run as [a, b] and [b, a] on one LaneDriver (both
    lanes free at the start: the first request takes lane 0, the second lane 1), so every id runs on each lane."""
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver

    k = B.depth_of(arm)
    d = LaneDriver(m, spec=k is not None, states=states, depth=k)
    B._serve(m, states, d, argparse.Namespace(seg=None))
    d.log = []
    by = {}
    try:
        for j in range(0, len(ids), 2):
            pr = ids[j : j + 2]
            for order in ([pr] if len(pr) == 1 else [pr, pr[::-1]]):
                reqs = [{"id": i, "tokens": P[i]["tokens"], "max_new": P[i]["max_new"], "params": params_for(i, 0)}
                        for i in order]
                for s in d.run(reqs):
                    gen = [int(t) for t in s["gen"]]
                    prev = by.setdefault(s["id"], {}).setdefault(str(s["lane"]), gen)
                    if prev != gen:
                        raise RuntimeError(f"lane swap: {s['id']} on lane {s['lane']} gave two token sequences")
    finally:
        d.release()
        m.release_traces()
        B._unserve(m)
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--order", nargs="*", required=True)
    ap.add_argument("--batch", type=int, choices=(1, 2), required=True)
    ap.add_argument("--max-ctx", type=int, required=True, help="the server's per-lane cache (max_ctx_for)")
    ap.add_argument("--depth", type=int, default=2, help="NC95_SPEC_DEPTH of the server")
    ap.add_argument("--out-greedy")
    ap.add_argument("--out-sampled")
    ap.add_argument("--out-min-p0", help="sampled at min_p 0")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--min-p", type=float, default=0.005, help="the sampled mode's min_p (the server's default)")
    ap.add_argument("--lane-swap", action="store_true",
                    help="B=2 sampled modes: also every prompt on each lane (pairs run as [a, b] and [b, a]); the "
                         "device's draws are keyed by tile row, so a seeded request's tokens depend on its lane")
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    prompts = [P[i] for i in a.order]
    arm = f"d{a.depth}"
    # the attributes n23_bench's run_b1 / run_b2 read; seg None = the model's rule (as the server)
    ba = argparse.Namespace(seg=None, max_new=0, reps=1, ignore_eos=False, order=a.order, arms=[arm])

    min_p_of = {"greedy": 0.0, "sampled": a.min_p, "sampled_min_p0": 0.0}

    def params_for_mode(mode):
        if mode == "greedy":
            return lambda pid, rep: S.GREEDY
        return lambda pid, rep: S.SamplingParams(temperature=1.0, top_p=1.0, min_p=min_p_of[mode], top_k=0,
                                                 seed=B.seed_for(a.seed, pid, rep))

    t_all = time.time()
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, lanes=a.batch, load_mtp=True)
        states = [m.new_state(mtp=True) for _ in range(a.batch)]
        base = {"tool": "n35_refs", "max_ctx": a.max_ctx, "lanes": a.batch, "depth": a.depth,
                "model_load_s": m.load_s, "dram_after_alloc": R.dram_view(mesh)}
        print("loaded", m.load_s, base["dram_after_alloc"], flush=True)
        for mode, path in (("greedy", a.out_greedy), ("sampled", a.out_sampled), ("sampled_min_p0", a.out_min_p0)):
            if not path:
                continue
            ba.greedy = mode == "greedy"
            out = {**base, "args": {**vars(ba), "greedy": ba.greedy, "seed": a.seed, "min_p": min_p_of[mode],
                                    "batch": [a.batch], "max_ctx": a.max_ctx, "order": a.order},
                   "mode": mode, "load_start": load_avg(), "b1": None, "b2": None}
            t0 = time.time()
            if a.batch == 1:
                out["b1"] = B.run_b1(m, states[0], prompts, [arm], ba, params_for_mode(mode))
                sv = out["b1"]["serving"].get(arm) or {}
            else:
                out["b2"] = B.run_b2(m, states, [arm], ba, P, params_for_mode(mode))
                sv = out["b2"][arm].get("serving") or {}
                if a.lane_swap and mode != "greedy":
                    by = lane_swap(m, states, arm, P, a.order, params_for_mode(mode))
                    seqs = out["b2"][arm]["seqs"]
                    # the queue run's tokens vs the swap runs' on the same lane (partner and timing differ)
                    same = {i: by.get(i, {}).get(str(v["lane"])) == [int(t) for t in v["gen"]] for i, v in seqs.items()}
                    out["b2"][arm]["by_lane"], out["b2"][arm]["by_lane_consistent"] = by, same
                    print("lane swap", mode, {i: sorted(v) for i, v in by.items()}, "consistent", same, flush=True)
            out["seg"] = sv.get("seg") or m.prefill_seg()
            out["seg_info"] = getattr(m, "prefill_seg_info", None)
            out["wall_s"], out["load_end"] = time.time() - t0, load_avg()
            json.dump(out, open(path, "w"), indent=1)
            print("mode", mode, "seg", out["seg"], "wall", round(out["wall_s"], 1), "->", path, flush=True)
    finally:
        R.close_mesh(mesh)
    print("done", round(time.time() - t_all, 1), flush=True)


if __name__ == "__main__":
    main()
