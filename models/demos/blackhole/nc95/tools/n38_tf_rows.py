# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 expert cache on teacher-forced reply rows: one arm per open (the cache is chosen at the open: NC95_N38=off /
NC95_EXPERT_CACHE=128 ...), the same token path in every arm.

--mode timing (job c, the cut host work): prefill a corpus sequence up to its reply, then ``--steps1`` 1-row steps
(sampled, the device draw: temp 1.0 / top_p 1.0 / min_p 0.005) and ``--steps3`` 3-row steps (greedy, the verify
programs) fed the reply's own tokens (the outputs are read, never fed back): no per-step hash or logits readback. Per
block: the drawn / greedy tokens each step returned (kept for the arm comparison), wall ms per step (steps that captured a trace left out), the cache's per-cut host parts (pre, kernel, post,
image, write, deferred), the replayer's per-cut read / routed / write and per-segment enqueue, CPU calls and pairs,
load before and after.

--mode logits (the accuracy gate, card part): N43's passes (R:seq[@n], tools/n43_tf_rows.plan: every reply span of
the sequence, R teacher rows per step, the rows before a span prefilled) with the production head's fp32 logits; with
the cache on, per pass the missed (row, slot) pairs the CPU summed during the pass's steps, CPU calls and the
manager's hits / misses. --mode score (host only, after the cards): KL(oracle || off) and KL(oracle || on) on the
reply rows, the paired ratio on / off with a 95% block-bootstrap CI (N43's: blocks of 32 rows, never across
sequences), per R and per pass; NLL, top-1 agreement, KL(off || on).

    run_py.sh n38_tf_rows --mode timing --dir <oracle> --seq ifb195 --steps1 320 --steps3 320 --out t_off1.json
    run_py.sh n38_tf_rows --mode logits --dir <oracle> --passes 3:ifb195 1:ifb195 --out on.json --logits on.pt
    python n38_tf_rows.py --mode score --dir <oracle> --off off.json --on on.json --out score.json
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, require_cached
from models.demos.blackhole.nc95.tools.n43_tf_rows import parse_pass, plan

SAMPLED = dict(temperature=1.0, top_p=1.0, min_p=0.005, seed=4242)


def rename_arms(obj):
    """n43_tf_rows.score's arm names (chain / fused) -> off / on"""
    text = json.dumps(obj).replace("chain", "off").replace("fused", "on")
    return json.loads(text)


def _cache_counts(cp):
    if cp is None:
        return None
    t = cp.manager.policy.total if cp.manager is not None else None
    return {"cpu_calls": cp.cpu_calls, "cpu_pairs": cp.cpu_pairs, "hits": t.hits if t else 0,
            "misses": t.misses if t else 0, "admissions": t.admissions if t else 0,
            "evictions": t.evictions if t else 0,
            "dropped": cp.manager.dropped_misses if cp.manager is not None else 0}


def _delta(a, b):
    return None if a is None else {k: b[k] - a[k] for k in a}


def _block_parts(cp):
    """the cache's per-cut parts and the replayer's counters since the last reset (None: cache off)"""
    if cp is None:
        return None
    c = cp.replayer.counters
    n = max(1, c.cuts)
    return {"cut_parts": cp.cut_parts(), "cuts": c.cuts, "segments": c.segments,
            "read_us": round(c.read_ns / 1e3 / n, 2), "routed_us": round(c.routed_ns / 1e3 / n, 2),
            "write_us": round(c.write_ns / 1e3 / n, 2),
            "enqueue_us_per_segment": round(c.enqueue_ns / 1e3 / max(1, c.segments), 2)}


def timing(a, m, st, cp, toks, a0, out):
    from models.demos.blackhole.nc95.tools import n38_open_log as OL
    from models.demos.blackhole.nc95.tt.decode import Decoder
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    if a.steps3:
        for bi, L in m.layers.items():
            if L["kind"] == "gdp":
                L["mixer"].alloc_verify(st["layers"][bi], 3)
    dec = {r: Decoder(m, st, rows=r) for r in (1, 3) if (a.steps1 if r == 1 else a.steps3)}
    prm = SamplingParams(**SAMPLED)
    t = time.time()
    m.prefill(toks[:a0], st)
    out["prefill_s"] = round(time.time() - t, 2)
    pos = a0
    for r, steps in ((1, a.steps1), (3, a.steps3)):
        if not steps:
            continue
        d = dec[r]
        need = pos + steps * r + 1
        assert need <= len(toks), f"the sequence has {len(toks)} tokens, {need} needed"
        if cp is not None:
            cp.reset_parts()
            cp.replayer.counters.reset()
            cp.replayer.cut_trace = [] if a.cut_trace else None  # N38: per-cut host timestamps (segments.CUT_TRACE_FIELDS)
        c0 = _cache_counts(cp)
        step_ns = []
        load0 = load_avg()
        times, captured, drawn, per_step = [], 0, [], []
        tot = cp.manager.policy.total if cp is not None and cp.manager is not None else None
        for i in range(steps):
            fresh = len(d.traces)
            adm0 = tot.admissions if tot is not None else 0
            step_ns.append(time.perf_counter_ns())
            t0 = time.perf_counter()
            got = d.step(toks[pos:pos + r], pos, params=prm if r == 1 else None)
            dt = (time.perf_counter() - t0) * 1e3
            untimed = len(d.traces) != fresh or i == 0  # a capture (bucket change) or the first replay: not timed
            if untimed:
                captured += 1
            else:
                times.append(dt)
            # per step: ms, untimed, the pass's admissions counted at this step (the uploads go in at the next boundary)
            per_step.append([round(dt, 4), int(untimed), (tot.admissions - adm0) if tot is not None else 0])
            drawn.append([int(x) for x in got.reshape(-1).tolist()])  # the step's own readback (no extra one)
            pos += r
        st["pos"] = pos
        s = sorted(times)
        out["blocks"][f"rows{r}"] = {
            "steps": steps, "timed": len(times), "untimed": captured, "positions": [pos - steps * r, pos],
            "ms_per_step_mean": round(sum(s) / len(s), 4), "ms_per_step_median": round(s[len(s) // 2], 4),
            "ms_p10": round(s[len(s) // 10], 4), "ms_p90": round(s[(9 * len(s)) // 10], 4),
            "load": [load0, load_avg()], "cache": _delta(c0, _cache_counts(cp)), "parts": _block_parts(cp)}
        print(f"rows{r}", json.dumps(out["blocks"][f"rows{r}"]), flush=True)
        out["blocks"][f"rows{r}"]["tokens"] = drawn
        if cp is not None and cp.replayer.cut_trace is not None:
            from models.demos.blackhole.nc95.tt import segments as SG

            rec = cp.replayer.cut_trace
            cp.replayer.cut_trace = None
            out["blocks"][f"rows{r}"]["cut_trace"] = {"fields": list(SG.CUT_TRACE_FIELDS), "step_ns": step_ns,
                                                      "records": rec, "summary": SG.cut_trace_summary(rec)}
            print(f"rows{r} cut_trace", json.dumps(out["blocks"][f"rows{r}"]["cut_trace"]["summary"]), flush=True)
        out["blocks"][f"rows{r}"]["trace"] = OL.trace_log(d, m.mesh)
        print(f"rows{r} trace", json.dumps({k: v for k, v in out["blocks"][f"rows{r}"]["trace"].items()
                                            if k != "captures"}), flush=True)
        out["blocks"][f"rows{r}"]["per_step"] = per_step  # the drawn (rows 1) / greedy (rows 3) tokens: arm comparisons


def profile(a, m, st, cp, toks, a0, out):
    """--mode prof (TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
    TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=20000): the same token path as timing; per block (rows 1 sampled, rows 3
    greedy) --prof-warm traced steps, then --prof-steps measured steps, each one replay read back alone: raw per-program
    rows [chip, start, end, kernel ns, cores, label id] with dp11_profile's labels (op, component, site, layer,
    kind, unit) -> n38_prof_analyze.py."""
    from models.demos.blackhole.nc95.tools.dp11_profile import Labeler, by_exec, pack
    from models.demos.blackhole.nc95.tools.n4_profile import read_programs
    from models.demos.blackhole.nc95.tt import expert_cache as EC
    from models.demos.blackhole.nc95.tt.decode import Decoder
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    mesh = m.mesh
    kinds = {bi: f"{L['kind']}+{L['ffn']}" for bi, L in m.layers.items()}
    out["layers"] = {str(k): v for k, v in kinds.items()}
    if cp is not None:
        blocks = EC.moe_blocks(m.d.blocks)
        out["cached_blocks"] = sorted(blocks[o] for o in cp.layers)
    for bi, L in m.layers.items():
        if L["kind"] == "gdp":
            L["mixer"].alloc_verify(st["layers"][bi], 3)
    dec = {r: Decoder(m, st, rows=r) for r in (1, 3)}
    prm = SamplingParams(**SAMPLED)
    m.prefill(toks[:a0], st)
    pos, labels = a0, {}
    out["prof"] = {}
    with Labeler(kinds) as lab:
        for r in (1, 3):
            d = dec[r]
            lab.active = True
            read_programs(mesh)
            stable, n = 0, 0
            while stable < a.prof_warm:  # captures labelled; until a.prof_warm replays in a row with no new trace
                had = len(d.traces)
                d.step(toks[pos:pos + r], pos, params=prm if r == 1 else None)
                pos += r
                n += 1
                read_programs(mesh)
                stable = stable + 1 if len(d.traces) == had else 0
                assert n < a.prof_warm + 40, "no steady traced step"
            lab.active = False
            res = []
            for _ in range(a.prof_steps):
                had = len(d.traces)
                d.step(toks[pos:pos + r], pos, params=prm if r == 1 else None)
                pos += r
                rows = read_programs(mesh)
                res.append({"pos": pos - r, "replay": len(d.traces) == had, "execs": len(by_exec(rows)),
                            "programs": pack(rows, lab, labels)})
                print(f"rows{r} step", res[-1]["pos"], res[-1]["replay"], res[-1]["execs"], len(rows), flush=True)
            out["prof"][f"rows{r}"] = {"warm": n, "steps": res}
    out["labels"] = [list(k) for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]


def logits(a, m, st, cp, C, P, out):
    from models.demos.blackhole.nc95.tt import runtime as RT
    from models.demos.blackhole.nc95.tt.decode import Decoder
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    class TFDecoder(Decoder):
        """the fp32 head logits of the step's rows (the host-draw kind, without the draw): n43_tf_rows' decoder"""

        def _token(self, o, kind, params, pos0):
            return RT.to_host(o, self.m.mesh, dim=-1).reshape(-1, self.m.d.vocab)[: self.rows].float().clone()

    HOST = SamplingParams(temperature=1.0, top_p=0.5, seed=0)  # top_p < 1: kind "h"
    rmax = max(r for r, _, _ in P)
    if rmax > 1:
        for bi, L in m.layers.items():
            if L["kind"] == "gdp":
                L["mixer"].alloc_verify(st["layers"][bi], rmax)
    dec = {r: TFDecoder(m, st, rows=r) for r in sorted({r for r, _, _ in P})}
    assert set(dec) <= {1, rmax}, "one verify row count per run (the GDP snapshot buffers)"
    runs = {}
    for ps, (r, seq, tail) in zip(a.passes, P):
        tb, toks, pos, lg, pre = time.time(), C[seq]["tokens"], [], [], 0.0
        m.reset_state(st)
        cache = None
        for a0, steps in plan(C[seq]["rows"], r, tail):
            tp = time.time()
            m.prefill(toks[:a0], st)
            pre += time.time() - tp
            c0 = _cache_counts(cp)
            for p in steps:
                lg.append(dec[r].step(toks[p:p + r], p, params=HOST))
                pos += range(p, p + r)
            st["pos"] = steps[-1] + r
            dc = _delta(c0, _cache_counts(cp))
            cache = dc if cache is None or dc is None else {k: cache[k] + dc[k] for k in dc}
        lg = torch.cat(lg)
        assert lg.shape[0] == len(pos) and bool(torch.isfinite(lg).all()), (ps, "non-finite logits")
        runs[ps] = (pos, lg)
        out["passes"][ps] = {"s": round(time.time() - tb, 1), "prefill_s": round(pre, 1), "rows": len(pos),
                             "steps": len(pos) // r, "cache": cache}
        print(ps, json.dumps(out["passes"][ps]), flush=True)
    torch.save(runs, a.logits)


def score(a, C):
    from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint
    from models.demos.blackhole.nc95.tools import n43_tf_rows as N43

    off, on = (json.load(open(p)) for p in (a.off, a.on))
    lo, ln = (torch.load(x["args"]["logits"], mmap=True) for x in (off, on))
    assert off["arm"] == "off" and on["arm"] == "on", (off["arm"], on["arm"])
    assert set(lo) == set(ln), "the arms ran different passes"
    runs = {}
    for ps in lo:
        assert lo[ps][0] == ln[ps][0], f"{ps}: the arms' rows differ"
        runs[(ps, "chain")], runs[(ps, "fused")] = lo[ps], ln[ps]
    res, rows = N43.score(runs, C, a.dir, Checkpoint().f32("output.weight"))
    res = rename_arms(res)
    miss = {ps: v["cache"] for ps, v in on["passes"].items()}
    for ps, v in res["passes"].items():
        v["missed_pairs"] = miss[ps]["cpu_pairs"] if miss.get(ps) else None
        v["cache"] = miss.get(ps)
    for k in [k for k in res if k.startswith("rows")]:
        R = int(k[4:])
        res[k]["missed_pairs"] = sum(miss[ps]["cpu_pairs"] for ps in miss if parse_pass(ps)[0] == R and miss[ps])
    out = {"args": vars(a), "off": {k: off[k] for k in ("passes", "env", "card_s")},
           "on": {k: on[k] for k in ("passes", "env", "card_s", "cache_path")}, **res, "load_score_end": load_avg()}
    out["sequences"] = sorted({parse_pass(p)[1] for p in lo})
    json.dump(out, open(a.out, "w"), indent=1)
    json.dump(rename_arms(rows), open(a.out.replace(".json", "_rows.json"), "w"))
    for k in [k for k in out if k.startswith("rows")]:
        print(k, json.dumps(out[k]), flush=True)
    for k, v in out["passes"].items():
        print(k, json.dumps(v), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["timing", "prof", "logits", "score"], required=True)
    ap.add_argument("--dir", required=True, help="n43_oracle.py's output directory (corpus.json, hiddens)")
    ap.add_argument("--seq", default="ifb195", help="timing: the sequence (prefill to its first reply row)")
    ap.add_argument("--steps1", type=int, default=320)
    ap.add_argument("--steps3", type=int, default=320)
    ap.add_argument("--passes", nargs="+", default=[])
    ap.add_argument("--prof-warm", type=int, default=4, help="prof: replays in a row before measuring")
    ap.add_argument("--prof-steps", type=int, default=3, help="prof: measured steps per block")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--cut-trace", action=argparse.BooleanOptionalAction, default=True,
                    help="timing: record the cache's per-cut host timestamps (segments.CUT_TRACE_FIELDS)")
    ap.add_argument("--blocks", type=int, nargs="*", help="block subset (simulator check of the tool only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--logits", help="logits: the fp32 logits file (0.5 MB per row)")
    ap.add_argument("--off", help="score: the off arm's --out")
    ap.add_argument("--on", help="score: the on arm's --out")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    C = {c["id"]: c for c in json.load(open(f"{a.dir}/corpus.json"))}
    if a.mode == "score":
        return score(a, C)
    P = [parse_pass(p) for p in a.passes]
    if a.mode == "logits":
        assert P and a.logits, "--passes and --logits"
        seqs = [s for _, s, _ in P]
    else:
        seqs = [a.seq]
    max_ctx = a.max_ctx or (max(len(C[s]["tokens"]) for s in seqs) + 1023) // 1024 * 1024
    env = {k: v for k, v in os.environ.items() if k.startswith(("NC95_EXPERT_CACHE", "NC95_N38"))}
    from models.demos.blackhole.nc95.tt import expert_cache as EC

    arm = "on" if EC.config_from_env() is not None else "off"
    out = {"args": vars(a), "mode": a.mode, "arm": arm, "env": env, "max_ctx": max_ctx, "load_start": load_avg(),
           "blocks": {}, "passes": {}, "ok": False}
    t_all = time.time()
    from models.demos.blackhole.nc95.tt import runtime as RT

    mesh = RT.open_mesh(2)
    from models.demos.blackhole.nc95.tools import n38_open_log as OL
    from models.demos.blackhole.nc95.tt.model import NC95Device

    OL.install()  # logged only: the open's split, the trace per capture
    try:
        t_dev = time.time()
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False, blocks=a.blocks, load_head=True)
        cp = require_cached(m)
        assert (cp is not None) == (arm == "on"), (arm, cp)
        out["open_s"] = round(time.time() - t_all, 1)
        out["open_split"] = OL.open_split(time.time() - t_dev)
        print("open", json.dumps(out["open_split"]), flush=True)
        out["dram_open"] = RT.dram_view(mesh)
        st = m.new_state(mtp=False)
        e0 = int(mesh.num_program_cache_entries())
        if a.mode in ("timing", "prof"):
            toks = C[a.seq]["tokens"]
            a0 = C[a.seq]["rows"][0][0]
            (timing if a.mode == "timing" else profile)(a, m, st, cp, toks, a0, out)
        else:
            logits(a, m, st, cp, C, P, out)
        out["programs_compiled_after_open"] = int(mesh.num_program_cache_entries()) - e0
        out["dram_end"] = RT.dram_view(mesh)
        out["cache_path"] = cp.summary() if cp is not None else None
        out["ok"] = cp is None or cp.config.probe or (cp.manager is not None and cp.manager.dropped_misses == 0)
    finally:
        RT.close_mesh(mesh)
    out["card_s"] = round(time.time() - t_all, 1)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("done", out["card_s"], "s ok", out["ok"], flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
