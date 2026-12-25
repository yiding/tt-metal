# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 kind merge (a), time arm: all-greedy B=1 speculative decode through today's greedy step (key "step") against
the sampled recording with GREEDY words (key "step_s", samp_ctl mode 0 = greedy lane: N22's greedy work, the sampled
programs idle). Same prompts, same decoder, traced; one process, arms alternate per prompt (g, s, g, s ...). Opened through serving.open_serving
(spec + plain B=1 decoders), so the open record carries warm_decoder's per-unit split (decode_unit_s).

Per arm: the emitted tokens (must be bitwise equal), accepted counts, per-step wall (median of the steady steps, after
the first two of each prompt). Proof: arm s ran the sampled units (`step_s` key captured, no "step" key), arm g the
greedy (`step`, no "step_s").

    run_py.sh n52_greedy_steps --max-ctx 4096 --new 256 --out x.json
"""

import argparse
import json
import statistics
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg

BENCH = "/data/q38fn-ws/validation/nc95-n27/bench_prompts.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=BENCH)
    ap.add_argument("--ids", nargs="+", default=["capital", "math", "code"])
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--trace-mb", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = {c["id"]: c["tokens"] for c in json.load(open(a.prompts))}
    out = {"args": vars(a), "load_start": load_avg(), "runs": [], "ok": False}
    t_all = time.time()
    from models.demos.blackhole.nc95.tt import runtime as RT

    mesh = RT.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.serving import open_serving
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.sampling import GREEDY

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=True, load_head=True)
        st = m.new_state(mtp=True)
        d = SpecDecoder(m, st)
        assert d.dev, "the merge is for the device-accept path (NC95_SPEC_DEV)"
        plain = Decoder(m, st)
        info = open_serving(m, [st], [d, plain])  # the served open (misses forbidden after it); its warm split:
        out["open"] = {k: info.get(k) for k in ("decode_steps", "decode_s", "decode_unit_s", "open_s")}
        out["open_s"] = round(time.time() - t_all, 1)
        keys = {"g": set(), "s": set()}
        for rep in range(a.reps):
            for pid in a.ids:
                for arm in ("g", "s"):
                    m.release_traces()
                    m.reset_state(st)
                    toks = [int(t) for t in C[pid]]
                    P = len(toks)
                    t0, g_last = m.prefill(toks, st, mtp=True)
                    drafts = d.start(g_last, P)
                    gen, acc, ms = [int(t0)], [], []
                    while len(gen) < a.new:
                        ts = time.time()
                        if arm == "g":
                            em, drafts = d.step(gen[-1], drafts, P + len(gen) - 1)
                        else:
                            em, drafts = d._step_sampled(gen[-1], drafts, P + len(gen) - 1, GREEDY)
                        ms.append(1e3 * (time.time() - ts))
                        gen += [int(t) for t in em]
                        acc.append(len(em) - 1)
                    keys[arm] |= {str(k[0]) for k in d.traces}
                    out["runs"].append({"id": pid, "rep": rep, "arm": arm, "tokens": gen[: a.new], "accepted": acc,
                                        "step_ms_median": statistics.median(ms[2:]), "steps": len(ms)})
                    print(pid, rep, arm, round(out["runs"][-1]["step_ms_median"], 2), "ms", len(ms), "steps", flush=True)
        m.release_traces()
    finally:
        RT.close_mesh(mesh)
    runs = out["runs"]
    pairs = [(r, s) for r in runs if r["arm"] == "g" for s in runs if s["arm"] == "s" and s["id"] == r["id"]
             and s["rep"] == r["rep"]]
    out["tokens_bitwise"] = all(r["tokens"] == s["tokens"] for r, s in pairs)
    out["accepted_equal"] = all(r["accepted"] == s["accepted"] for r, s in pairs)
    g = [r["step_ms_median"] for r, _ in pairs]
    s = [x["step_ms_median"] for _, x in pairs]
    out["step_ms"] = {"g": statistics.median(g), "s": statistics.median(s),
                      "diff_per_pair": [round(y - x, 3) for x, y in zip(g, s)]}
    out["keys"] = {k: sorted(v) for k, v in keys.items()}
    out["proof"] = {"g_greedy_key": "step" in keys["g"] and "step_s" not in keys["g"],
                    "s_sampled_key": "step_s" in keys["s"] and "step" not in keys["s"]}
    out["ok"] = all(out["proof"].values())
    out["wall_s"] = round(time.time() - t_all, 1)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("N52 greedy via step_s", "tokens bitwise" if out["tokens_bitwise"] else "TOKENS DIFFER",
          "accepted equal" if out["accepted_equal"] else "ACCEPTED DIFFER", json.dumps(out["step_ms"]),
          json.dumps(out["proof"]), flush=True)
    return 0 if out["ok"] and out["tokens_bitwise"] else 1


if __name__ == "__main__":
    sys.exit(main())
