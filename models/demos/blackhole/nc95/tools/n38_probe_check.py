# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 S2 gate: the expert cache's probe mode (NC95_EXPERT_CACHE=on NC95_EXPERT_CACHE_PROBE=1: K = 256 identity
table, segmented traces with two cuts per cached MoE layer, no host work) against the cache off, bitwise.

Run once with the cache off and once in probe mode (same arguments, --ref = the off run's JSON): per decoder kind
(plain sampled, spec greedy, spec sampled; lanes with --lanes 2) and mode (eager, traced) the emitted tokens and, per
step, a hash of the verify / step hidden rows (SpecDecoder.Hv, Decoder: the head input) must be equal; also traced ==
eager inside each run. Records the segment layout of each captured trace and the trace region in use (MB per card),
the DRAM view and the cut counters.

With the cache on the run fails if no loaded layer is cached (common.require_cached), or if a check made no cut in its eager or in its traced run.

Simulator (block subsets; 14 = GDP + MoE ordinal 9, cached by default; 3 = DSA + MoE, resident: the decoder needs a DSA block. Block 10, named here before, is
resident since the default is 128 slots, and alone it has no DSA block either):
    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 python .../n38_probe_check.py --blocks 3 14 --out off.json
    NC95_EXPERT_CACHE=on NC95_EXPERT_CACHE_PROBE=1 TT_METAL_SIMULATOR=... python .../n38_probe_check.py --blocks 3 14 \
        --ref off.json --out probe.json
Card (all blocks): run_py.sh n38_probe_check --out ... (the bitwise gate on the full model)
"""

import argparse
import hashlib
import json
import sys
import os
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, require_cached
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def _hash(t) -> str:
    import ttnn

    x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).contiguous()
    return hashlib.sha1(x.view(torch.int16 if x.element_size() == 2 else torch.int32).numpy().tobytes()).hexdigest()[:16]


def _cpu_snapshot(cp):
    return (getattr(cp, "cpu_calls", 0), getattr(cp, "cpu_ns", 0), getattr(cp, "cpu_pairs", 0))


def _cuts(cp) -> dict:
    """The cuts so far, of the cached layers' eager calls (a capture too) and of the replayed traces; without the cache None. The replayer counts both"""
    return None if cp is None else {"eager": cp.eager_cuts, "trace": cp.replayer.counters.cuts - cp.eager_cuts}


def _timing(t_loop, steps, cp, c0) -> dict:
    """Decode-loop wall time per step (host clock, readbacks included) and the CPU MoE's share: calls, pairs, ms per
    call (a cut with a miss), ms per step. A trace-mode loop's first step includes its capture: use many steps."""
    wall = (time.perf_counter() - t_loop) * 1e3
    c1 = _cpu_snapshot(cp)
    calls, ns, pairs = (c1[i] - c0[i] for i in range(3))
    return {"steps": steps, "wall_ms": round(wall, 3), "ms_per_step": round(wall / max(1, steps), 3),
            "cpu_calls": calls, "cpu_pairs": pairs, "cpu_ms_per_call": round(ns / 1e6 / calls, 4) if calls else 0.0,
            "cpu_ms_per_step": round(ns / 1e6 / max(1, steps), 4), "load": load_avg()}


def _stream_arms(a, m, st, cp, prompt) -> dict:
    """S5 job 3 in one open: per arm (async / blocking / break_upload / break_free) set the streamer's issue mode, reset
    the state, prefill greedy (eager), record the first token, the prefill hidden hash, prefill_s and the host ms in
    the upload calls per pass. Gates: every non-break arm equals --ref's plain_g eager prefill, and the last async arm
    equals the first one. Break arms are reported (expected to differ)."""
    s = cp.streamer
    ref = json.load(open(a.ref))["checks"]["plain_g"]["eager"] if a.ref else None
    prompts = [("full", prompt)] + ([("short", prompt[: a.stream_short])] if a.stream_short else [])
    res, ok = [], True
    for name in a.stream_arms.split(","):
        nb = name != "blocking"
        s.fence()
        s.nonblocking = nb and s.cq != 0
        s.breaks = name.split("_", 1)[1] if name.startswith("break_") else None
        for label, pr in prompts:
            m.reset_state(st)
            k0 = len(s.pass_upload_ms)
            t0p = time.perf_counter()
            t0, _ = m.prefill(pr, st, mtp=False, params=None)
            dt = time.perf_counter() - t0p
            s.fence()
            r = {"arm": name, "prompt": label, "P": len(pr), "t0": int(t0), "h_prefill": _hash(st["h_last"]),
                 "prefill_s": round(dt, 4), "pass_upload_host_ms": [round(x, 2) for x in s.pass_upload_ms[k0:]],
                 "nonblocking": s.nonblocking, "breaks": s.breaks, "load": load_avg()}
            if label == "full" and ref is not None:
                r["eq_ref"] = r["t0"] == ref["gen"][0] and r["h_prefill"] == ref.get("h_prefill")
            res.append(r)
            print("stream arm", json.dumps(r), flush=True)
    s.nonblocking, s.breaks = s.cq != 0, None
    full = [r for r in res if r["prompt"] == "full"]
    for r in full:
        if r["breaks"] is None and r.get("eq_ref") is False:
            ok = False
    # every prompt: the non-break arms (async, blocking, async again) agree; break arms: differs_from_async reported
    for lab in {r["prompt"] for r in res}:
        base = next((r for r in res if r["prompt"] == lab and r["arm"] == "async"), None)
        if base is None:
            continue
        for r in res:
            if r["prompt"] != lab:
                continue
            same = (r["t0"], r["h_prefill"]) == (base["t0"], base["h_prefill"])
            if r["breaks"] is None:
                ok &= same
            else:
                r["differs_from_async"] = not same
    return {"arms": res, "ok": bool(ok)}


def _first_divergence(a, b) -> dict:
    """{"n": compared tokens, "first": index of the first differing token (None: equal over n), "same": equal count}"""
    if a and isinstance(a[0], list):  # lanes: per lane
        return {"lanes": [_first_divergence(x, y) for x, y in zip(a, b)]}
    n = min(len(a), len(b))
    first = next((i for i in range(n) if a[i] != b[i]), None)
    return {"n": n, "first": first, "same": sum(int(x == y) for x, y in zip(a[:n], b[:n]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--dump-warm", help="with the cache manager: write a warm-rank JSON with every routed expert first "
                    "(a frozen rerun from it has no misses if forced_fit <= the half_slots)")
    ap.add_argument("--blocks", type=int, nargs="*", default=None, help="block subset (simulator); default all")
    ap.add_argument("--prompt-id", default="long")
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--checks", nargs="*", default=["plain_s", "spec_g", "spec_s"])
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--soft-ref", action="store_true",
                    help="S4 (real CPU misses): compare with --ref by first divergence per check and mode (not "
                         "bitwise; does not fail the run)")
    ap.add_argument("--expect-cpu", action="store_true",
                    help="S4: fail unless the cache made CPU calls and dropped no misses")
    ap.add_argument("--stream-arms", default=None,
                    help="S5 job 3: comma list of async|blocking|break_upload|break_free, one greedy prefill each in this "
                         "process (state reset between), the stream's issue mode switched at run time; compared with "
                         "--ref's plain_g eager prefill (first token + prefill hidden hash)")
    ap.add_argument("--stream-short", type=int, default=0,
                    help="with --stream-arms: also each arm on a prompt of this many tokens (a short pass)")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    a = ap.parse_args()
    corpus = json.load(open(CORPUS))
    if a.prompt_id == "all":  # S5: long prompts (every corpus prompt in order, repeated to --prompt-len)
        toks = [t for c in corpus for t in c["tokens"]]
        toks = (toks * (a.prompt_len // max(1, len(toks)) + 1))[: a.prompt_len]
    else:
        toks = next(c for c in corpus if c["id"] == a.prompt_id)["tokens"]
    prompt = toks[: a.prompt_len]
    P = len(prompt)
    env = {k: v for k, v in os.environ.items() if k.startswith("NC95_EXPERT_CACHE")}
    out = {"args": vars(a), "env": env, "load_start": load_avg(), "checks": {}}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    prm = S.SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005, seed=4242)
    ok_all = True
    t_start = time.time()
    from models.demos.blackhole.nc95.tools import n38_open_log as OL

    OL.install()  # logged only: the open's split, the trace per capture
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=a.lanes)
        out["open_split"] = OL.open_split(time.time() - t_start)
        print("open", json.dumps(out["open_split"]), flush=True)
        out["cqs"] = getattr(mesh, "nc95_cqs", 1)
        out["dram_open"] = R.dram_view(mesh)
        cp = require_cached(m)
        if a.dump_warm and cp is not None:
            cp.count_routed()  # count the routed experts for the dump (the manager counts only when asked since D43)
        st = m.new_state(mtp=True)
        lane_states = {}
        if a.lanes > 1 and not any(c.startswith("lanes") for c in a.checks):
            a.checks = list(a.checks) + ["lanes_s"]

        def segs(d):
            from models.demos.blackhole.nc95.tt import segments as SG

            tr = SG.tracer(m)
            return {str(k): tr.segments(h) for k, (h, _) in d.traces.items()}

        for chk in a.checks:
            kind, smp = chk.split("_")
            params = prm if smp == "s" else None
            res = {}
            for mode in ("eager", "trace"):
                use = mode == "trace"
                before = _cuts(cp)
                m.reset_state(st)
                if kind == "lanes":  # B=2 LaneSpecDecoder: lane 0 the prompt, lane 1 the prompt minus 3 tokens
                    from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder

                    states = [st] + [lane_states.setdefault(l, m.new_state(mtp=True)) for l in range(1, a.lanes)]
                    pv = [params] * a.lanes if params is not None else None
                    d = LaneSpecDecoder(m, states, depth=a.depth, use_trace=use)
                    gens, drafts = [], []
                    for l, s in enumerate(states):
                        m.reset_state(s)
                        t0, g_last = m.prefill(prompt[: P - 3 * l], s, mtp=True, params=params)
                        gens.append([t0])
                        one = SpecDecoder(m, s, depth=a.depth, use_trace=False)
                        drafts.append(one.start(g_last, P - 3 * l))
                        m.decoders.remove(one)
                    for i in range(a.steps):
                        ps = [P - 3 * l + len(gens[l]) - 1 for l in range(a.lanes)]
                        em, drafts = d.step([g[-1] for g in gens], drafts, ps, params=pv)
                        for l in range(a.lanes):
                            gens[l] += em[l]
                        if i == 0:  # timing from the second step (the first one captures)
                            c0, t_loop = _cpu_snapshot(cp), time.perf_counter()
                    rec = {"gen": gens, "timing": _timing(t_loop, a.steps - 1, cp, c0)}
                elif kind == "plain":
                    d = Decoder(m, st, use_trace=use)
                    tp0 = time.perf_counter()
                    t0, _ = m.prefill(prompt, st, mtp=False, params=params)
                    prefill_s = time.perf_counter() - tp0
                    h_prefill = _hash(st["h_last"]) if st.get("h_last") is not None else None
                    gen, hs = [t0], []
                    t_loop = None
                    for i in range(a.steps):
                        gen.append(int(d.step([gen[-1]], P + i, params=params)[0]))
                        if i == 0:  # timing from the second step (the first one captures)
                            c0, t_loop = _cpu_snapshot(cp), time.perf_counter()
                    rec = {"gen": gen, "h_prefill": h_prefill, "prefill_s": round(prefill_s, 4), "load": load_avg(),
                           "timing": _timing(t_loop, a.steps - 1, cp, c0) if t_loop else None}
                else:
                    d = SpecDecoder(m, st, depth=a.depth, use_trace=use)
                    t0, g_last = m.prefill(prompt, st, mtp=True, params=params)
                    drafts = d.start(g_last, P)
                    gen, acc, hs = [t0], [], []
                    while len(gen) < a.steps + 1:
                        em, drafts = d.step(gen[-1], drafts, P + len(gen) - 1, params=params)
                        acc.append(len(em) - 1)
                        gen += em
                        hs.append(_hash(d.Hv))
                        if len(acc) == 1:  # timing from the second step (the first one captures)
                            c0, t_loop = _cpu_snapshot(cp), time.perf_counter()
                    rec = {"gen": gen, "acc": acc, "hv": hs, "timing": _timing(t_loop, len(acc) - 1, cp, c0)}
                if cp is not None:  # a run without a cut never came through the cache's path
                    rec["cuts"] = _cuts(cp)[mode] - before[mode]
                    ok_all &= rec["cuts"] > 0
                    print(chk, mode, "cuts", rec["cuts"], "" if rec["cuts"] else "NONE: the cache's path was not used", flush=True)
                rec["segments"] = segs(d)
                rec["trace_mb"] = {str(k): v for k, v in d.trace_mb.items()}
                rec["trace"] = OL.trace_log(d, mesh) if hasattr(d, "capture_s") else None
                res[mode] = rec
                d.release()
                m.decoders.remove(d)
            ok = res["eager"]["gen"] == res["trace"]["gen"] and res["eager"].get("hv") == res["trace"].get("hv")
            res["traced_eq_eager"] = ok
            ok_all &= ok or a.soft_ref  # soft (real CPU misses, LRU): eager and trace see different cache states
            out["checks"][chk] = res
            print(chk, json.dumps(res), flush=True)
        if a.stream_arms:
            out["stream_arms"] = _stream_arms(a, m, st, cp, prompt)
            ok_all &= out["stream_arms"]["ok"]
        out["dram_end"] = R.dram_view(mesh)
        out["cache_path"] = cp.summary() if cp is not None else None
        if a.dump_warm and cp is not None and (cp.manager is not None or cp.used is not None):
            out["forced_fit"] = {str(o): v for o, v in cp.forced_fit().items()}
            json.dump({"rank": {str(o): r for o, r in cp.forced_ranks().items()}, "source": "n38_probe_check --dump-warm",
                       "method": "routed experts first (count, id), then the run's warm order",
                       "forced_fit": out["forced_fit"]}, open(a.dump_warm, "w"))
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t_start
    out["load_end"] = load_avg()
    if a.ref:
        ref = json.load(open(a.ref))
        cmp = {}
        for chk, res in out["checks"].items():
            r = ref["checks"].get(chk)
            if r is None:
                continue
            if a.soft_ref:
                cmp[chk] = {mode: _first_divergence(res[mode]["gen"], r[mode]["gen"]) for mode in ("eager", "trace")}
                continue
            cmp[chk] = {mode: res[mode]["gen"] == r[mode]["gen"] and res[mode].get("hv") == r[mode].get("hv")
                        and res[mode].get("h_prefill") == r[mode].get("h_prefill") for mode in ("eager", "trace")}
            ok_all &= all(cmp[chk].values())
        out["vs_ref"] = cmp
        print("vs ref", cmp, flush=True)
    if a.expect_cpu:
        cpu = ((out.get("cache_path") or {}).get("cpu") or {})
        dropped = (((out.get("cache_path") or {}).get("cache") or {}).get("dropped_misses"))
        out["cpu_ok"] = bool(cpu.get("calls", 0) > 0 and dropped == 0)
        print("cpu", cpu, "dropped", dropped, flush=True)
        ok_all &= out["cpu_ok"]
    out["ok"] = ok_all
    json.dump(out, open(a.out, "w"), indent=1)
    print("PASS" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
