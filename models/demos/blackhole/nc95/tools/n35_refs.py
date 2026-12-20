# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 stage 4 references: n23_bench's B=1 / B=2 loops, greedy, sampled (min_p 0.005, the server's default) and
sampled at min_p 0 (a request's own min_p), all on ONE model open, at the config the vLLM
server opens (max_ctx, lanes, MTP depth, and the prefill segment from the same rule: NC95Device.prefill_seg, unless
NC95_PREFILL_SEG fixes it). Each mode writes an n23_bench-format JSON (what n35_serve_gate --ref-* reads) with the
segment it actually used ("seg", "seg_info").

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
