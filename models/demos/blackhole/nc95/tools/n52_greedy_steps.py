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


def step_s(d, t0, drafts, p, params):
    """arm s: the sampled step with GREEDY words inside decode.SpecDecoder.step's wrapper (N29 settle, mark_pending).
    Calling d._step_sampled bare (before 12-25) left the folded commit row unmarked, so the next prompt's first step
    folded a stale abuf row: the gs "code" mismatch was the g arm after s, not step_s. The decoder now raises on a bare
    call (SpecDecoder._wrapped); at and after the N52 kind merge, d.step(params=GREEDY) is this."""
    from models.demos.blackhole.nc95.tt import gdp

    gdp.settle(d.gdp, keep=d.ctl if d.fold else None)
    d._in_step = True
    try:
        out = d._step_sampled(t0, drafts, p, params)
    finally:
        d._in_step = False
    if d.fold:
        gdp.mark_pending(d.ctl, [d.gdp])
    return out


def dump_arms(m, st, d, C, a, GREEDY):
    """both arms eager for a.dump steps per prompt; every head call's logits read back (class-level wrappers of
    NC95Device.head_top1 / head_pair, eager only)"""
    import ttnn

    from models.demos.blackhole.nc95.tt import runtime as RT
    from models.demos.blackhole.nc95.tt.model import NC95Device

    calls = []
    o_top1, o_pair = NC95Device.head_top1, NC95Device.head_pair

    def rows_of(self, h):
        lg = self.ops.linear(h, self.W["head"], dtype=ttnn.float32)
        x = RT.to_host(lg, self.mesh, dim=-1).reshape(-1, lg.shape[-1] * self.tp)
        ttnn.deallocate(lg)
        v, i = torch.topk(x.double(), 2, dim=-1)
        return [{"top": [int(i[r, 0]), int(i[r, 1])], "val": [float(v[r, 0]), float(v[r, 1])],
                 "gap": float(v[r, 0] - v[r, 1])} for r in range(x.shape[0])]

    def top1(self, h, vocab_ar):
        pair = o_top1(self, h, vocab_ar)
        calls.append({"fn": "head_top1", "rows": rows_of(self, h), "pair": RT.to_host(pair, self.mesh, dim=0).reshape(-1).tolist()})
        return pair

    def hpair(self, h):
        lg, pair = o_pair(self, h)
        calls.append({"fn": "head_pair", "rows": rows_of(self, h), "pair": RT.to_host(pair, self.mesh, dim=0).reshape(-1).tolist()})
        return lg, pair

    NC95Device.head_top1, NC95Device.head_pair = top1, hpair
    res = []
    old = d.use_trace
    try:
        d.use_trace = False
        for pid in a.ids:
            for arm in ("g", "s"):
                m.release_traces()
                m.reset_state(st)
                toks = [int(t) for t in C[pid]]
                P = len(toks)
                t0, g_last = m.prefill(toks, st, mtp=True)
                calls.clear()
                drafts = d.start(g_last, P)
                steps = [{"start_drafts": list(drafts), "calls": list(calls)}]
                gen = [int(t0)]
                for _ in range(a.dump):
                    calls.clear()
                    din = list(drafts)
                    if arm == "g":
                        em, drafts = d.step(gen[-1], drafts, P + len(gen) - 1)
                    else:
                        em, drafts = step_s(d, gen[-1], drafts, P + len(gen) - 1, GREEDY)
                    steps.append({"t0": gen[-1], "p": P + len(gen) - 1, "drafts_in": din, "emitted": [int(t) for t in em],
                                  "drafts_out": [int(t) for t in drafts], "calls": list(calls)})
                    gen += [int(t) for t in em]
                res.append({"id": pid, "arm": arm, "tokens": gen, "steps": steps})
                print("dump", pid, arm, gen, flush=True)
    finally:
        d.use_trace = old
        NC95Device.head_top1, NC95Device.head_pair = o_top1, o_pair
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=BENCH)
    ap.add_argument("--ids", nargs="+", default=["capital", "math", "code"])
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--trace-mb", type=int, default=64)
    ap.add_argument("--dump", type=int, default=0, metavar="N",
                    help="after the timed arms: both arms again EAGER (no traces) for N steps per prompt, with every "
                         "LM-head call's fp32 logits read back: per row the top-2 ids / values (host argmax), the "
                         "device pair, and per step the inputs, drafts, emitted tokens (why the arms differ)")
    ap.add_argument("--skip-timed", action="store_true", help="only the --dump arms")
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
        for rep in range(0 if a.skip_timed else a.reps):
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
                            em, drafts = step_s(d, gen[-1], drafts, P + len(gen) - 1, GREEDY)
                        ms.append(1e3 * (time.time() - ts))
                        gen += [int(t) for t in em]
                        acc.append(len(em) - 1)
                    keys[arm] |= {str(k[0]) for k in d.traces}
                    out["runs"].append({"id": pid, "rep": rep, "arm": arm, "tokens": gen[: a.new], "accepted": acc,
                                        "step_ms_median": statistics.median(ms[2:]), "steps": len(ms)})
                    print(pid, rep, arm, round(out["runs"][-1]["step_ms_median"], 2), "ms", len(ms), "steps", flush=True)
        m.release_traces()
        if a.dump:
            out["dump"] = dump_arms(m, st, d, C, a, GREEDY)
    finally:
        RT.close_mesh(mesh)
    if a.skip_timed:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        print("N52 greedy dump", json.dumps(out.get("dump_summary", {})), flush=True)
        return 0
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
