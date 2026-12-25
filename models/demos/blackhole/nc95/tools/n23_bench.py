# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 standard sampled perf bench (N23; replaces the greedy n4_bench / n13_bench for perf work).

Sampled decode at the recommended settings (temperature 1.0, top_p 1.0, min_p 0.005 by default) on the N4 bench
prompt set, traced, for a list of arms:
  off   no MTP (tt/decode.Decoder, B=1; tt/lanes LaneDecoder, B=2)
  d<k>  MTP spec decoding at draft depth k (SpecDecoder / LaneSpecDecoder, device accept)
at --batch 1 (each prompt alone) and/or --batch 2 (tt/lanes.LaneDriver, prompts queued in pairs, as n13_bench).

Every (prompt, rep) gets a fixed seed = crc32(id) ^ (base seed + rep * 0x9E3779B9), the same for every arm and batch,
so arms see the same draws where their laws coincide (spec on/off are equal in distribution, not in tokens).
Decode stops at --max-new or EOS (--ignore-eos: always --max-new, fixed work per arm).

Reported per arm and batch: steady-state tok/s (non-eager steps; B=2: paired aggregate + per sequence), mean accepted
drafts per step and tokens per step, per-prompt rows, machine load at start/end of every arm.

    /data/tools/tt-hw -n nc95-bench .../paged/hwguard.sh 5400 \
        python models/demos/blackhole/nc95/tools/n23_bench.py --prompts .../bench_prompts.json --out s.json
    (--batch 1 2 --arms off d2 d3 are the defaults; --greedy for the old greedy numbers)
"""

import argparse
import json
import time
import zlib

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tools.n13_bench import DEFAULT_ORDER, summarize
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

EOS = 2


def seed_for(base, pid, rep):
    return (zlib.crc32(pid.encode()) ^ (base + rep * 0x9E3779B9)) & ((1 << 63) - 1)


def depth_of(arm):
    return None if arm == "off" else int(arm[1:])


def seg_of(m, a):
    """The prefill segment rows of this run: --seg, else the served one (the model rule, m.prefill_seg(): what
    tt/serving.open_serving, model.prefill and LaneDriver use by default; memoized per model)."""
    return a.seg or m.prefill_seg()


def _serve(m, states, d, a):
    """N32: one serving open per arm (its decoder set: warm + forbid misses); _unserve at the arm's end. The open, the
    B=1 prefills and a LaneDriver's admits all use seg_of(m, a) (model.prefill asserts the served segment)."""
    seg = seg_of(m, a)
    if hasattr(d, "seg"):  # LaneDriver: its admits prefill with d.seg
        d.seg = seg
    return serve_open(m, states, [d], seg=seg)


def _unserve(m):
    from models.demos.blackhole.nc95.tt.serving import close_serving

    close_serving(m)


def run_b1(m, st, prompts, arms, a, params_for):
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder

    items, serving = [], {}
    for arm in arms:  # arm outermost: a SpecDecoder (re)allocates the state's verify snapshots for its depth
        k = depth_of(arm)
        d = Decoder(m, st) if k is None else SpecDecoder(m, st, depth=k)
        sv = _serve(m, [st], d, a)
        for p in prompts:
            toks, n_new = p["tokens"], a.max_new or p["max_new"]
            P = len(toks)
            for rep in range(a.reps):
                prm = params_for(p["id"], rep)
                m.reset_state(st)
                it = {"id": p["id"], "arm": arm, "rep": rep, "seed": prm.seed, "prompt_len": P, "load_start": load_avg()}
                tb = time.time()
                t0, g_last = m.prefill(toks, st, seg=seg_of(m, a), mtp=k is not None, params=prm)
                it["prefill_s"] = time.time() - tb
                gen, step_ms, eager, acc = [t0], [], [], []
                drafts = d.start(g_last, P) if k is not None else None
                ncap = len(d.traces)
                while len(gen) < n_new and (a.ignore_eos or gen[-1] != EOS):
                    ts = time.time()
                    if k is None:
                        em = [int(d.step([gen[-1]], P + len(gen) - 1, params=prm)[0])]
                    else:
                        em, drafts = d.step(gen[-1], drafts, P + len(gen) - 1, params=prm)
                    step_ms.append(1e3 * (time.time() - ts))
                    eager.append(len(d.traces) > ncap)
                    ncap = len(d.traces)
                    acc.append(len(em) - 1)
                    if not a.ignore_eos and EOS in em:
                        em = em[: em.index(EOS) + 1]
                    gen += em
                gen = gen[:n_new]
                ss = [(t, x) for t, x, e in zip(step_ms, acc, eager) if not e]
                it.update({"steps": len(step_ms), "eager_steps": sum(eager), "tokens": len(gen),
                           "mean_accepted": sum(acc) / max(1, len(acc)), "tokens_per_step": 1 + sum(acc) / max(1, len(acc)),
                           "decode_wall_s": sum(step_ms) / 1e3, "load_end": load_avg(), "gen": gen, "accepted": acc})
                if ss:
                    it["step_ms_median"] = float(torch.tensor([t for t, _ in ss]).median())
                    it["decode_tok_s"] = sum(1 + x for _, x in ss) / (sum(t for t, _ in ss) / 1e3)
                    it["steady_tokens"], it["steady_s"] = sum(1 + x for _, x in ss), sum(t for t, _ in ss) / 1e3
                items.append(it)
                print("B1", p["id"], arm, rep, json.dumps({x: y for x, y in it.items() if x not in ("gen", "accepted")}),
                      flush=True)
        d.release()
        m.decoders.remove(d)
        m.release_traces()
        _unserve(m)
        if sv:
            serving[arm] = sv
    agg = {}
    for arm in arms:
        its = [i for i in items if i["arm"] == arm and i.get("steady_s")]
        tok, s = sum(i["steady_tokens"] for i in its), sum(i["steady_s"] for i in its)
        st_all = sum(i["steps"] for i in items if i["arm"] == arm)
        agg[arm] = {"steady_tok_s": tok / s if s else None,
                    "mean_prompt_tok_s": sum(i["decode_tok_s"] for i in its) / len(its) if its else None,
                    "mean_accepted": sum(sum(i["accepted"]) for i in items if i["arm"] == arm) / max(1, st_all),
                    "tokens": sum(i["tokens"] for i in items if i["arm"] == arm), "steps": st_all,
                    "per_prompt_tok_s": {i["id"] + (f"#{i['rep']}" if a.reps > 1 else ""): i.get("decode_tok_s")
                                         for i in items if i["arm"] == arm}}
        agg[arm]["tokens_per_step"] = 1 + agg[arm]["mean_accepted"]
        print("B1", arm, json.dumps({x: y for x, y in agg[arm].items() if x != "per_prompt_tok_s"}), flush=True)
    return {"agg": agg, "items": items, "serving": serving}


def run_b2(m, states, arms, a, P, params_for):
    from models.demos.blackhole.nc95.tt import lanes as L
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver

    if a.ignore_eos:
        L.EOS = -1  # no token ends a request (as n13_open131k)
    res = {}
    for arm in arms:
        k = depth_of(arm)
        d = LaneDriver(m, spec=k is not None, states=states, depth=k)
        sv = _serve(m, states, d, a)
        d.log = []
        allseq = {}
        for rep in range(a.reps):
            reqs = [{"id": i, "tokens": P[i]["tokens"], "max_new": a.max_new or P[i]["max_new"],
                     "params": params_for(i, rep)} for i in a.order]
            lb, t0 = load_avg(), time.time()
            out = d.run(reqs)
            wall = time.time() - t0
            for s in out:
                s["id"] = f"{s['id']}#{rep}" if a.reps > 1 else s["id"]
            allseq.setdefault("results", []).extend(out)
            allseq.setdefault("walls", []).append({"wall_s": wall, "load_start": lb, "load_end": load_avg()})
        agg, seqs = summarize(allseq["results"], d.log)
        agg["mean_accepted"] = sum(sum(r["emitted"]) - len(r["emitted"]) for r in d.log) / max(1, sum(len(r["emitted"]) for r in d.log))
        agg["tokens_per_step"] = 1 + agg["mean_accepted"]
        agg["reps"] = allseq["walls"]
        res[arm] = {"agg": agg, "seqs": seqs, "trace_mb": d.multi.trace_mb, "serving": sv}
        print("B2", arm, json.dumps({x: y for x, y in agg.items() if x != "reps"}), flush=True)
        for sid, v in seqs.items():
            print("  B2", arm, sid, json.dumps({x: y for x, y in v.items() if x not in ("gen", "emitted")}), flush=True)
        d.release()
        m.release_traces()
        _unserve(m)
    return res


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", nargs="*", default=DEFAULT_ORDER, help="prompt ids (B=1 order and B=2 queue order)")
    ap.add_argument("--arms", nargs="*", default=["off", "d2", "d3"])
    ap.add_argument("--batch", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--reps", type=int, default=1, help="seeds per prompt (acceptance noise)")
    ap.add_argument("--greedy", action="store_true", help="greedy instead of sampled (temperature 0)")
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--max-new", type=int, default=0, help="0 = the prompt's max_new")
    ap.add_argument("--max-ctx", type=int, default=0, help="0 = longest prompt + max_new, rounded up to 1024")
    ap.add_argument("--seg", type=int, default=None,
                    help="prefill segment rows (default: the served segment, the model rule m.prefill_seg())")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB, help="trace region MB (default: the model default, NC95_TRACE_MB)")
    return ap


def main():
    a = build_parser().parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    prompts = [P[i] for i in a.order]
    need = max(len(p["tokens"]) + (a.max_new or p["max_new"]) + 8 for p in prompts)
    max_ctx = a.max_ctx or (need + 1023) // 1024 * 1024
    spec = any(x != "off" for x in a.arms)

    def params_for(pid, rep):
        if a.greedy:
            return S.GREEDY
        return S.SamplingParams(temperature=a.temperature, top_p=a.top_p, min_p=a.min_p, top_k=a.top_k,
                                seed=seed_for(a.seed, pid, rep))

    out = {"args": vars(a), "max_ctx": max_ctx, "load_start": load_avg(), "b1": None, "b2": None}
    t_all = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        lanes = 2 if 2 in a.batch else 1
        m = NC95Device(mesh, max_ctx=max_ctx, lanes=lanes, load_mtp=spec)
        out["model_load_s"] = m.load_s
        states = [m.new_state(mtp=spec) for _ in range(lanes)]
        out["dram_after_alloc"] = R.dram_view(mesh)
        print("loaded", m.load_s, out["dram_after_alloc"], flush=True)
        if 1 in a.batch:
            out["b1"] = run_b1(m, states[0], prompts, a.arms, a, params_for)
        if 2 in a.batch:
            out["b2"] = run_b2(m, states, a.arms, a, P, params_for)
        out["dram_end"] = R.dram_view(mesh)
    except BaseException as e:  # the batches that finished are kept (written below); the run still fails
        out["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        R.close_mesh(mesh)
        out["wall_s"] = time.time() - t_all
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1, default=str)
    summ = {}
    for b in ("b1", "b2"):
        if out[b]:
            for arm in a.arms:
                g = out[b]["agg"][arm] if b == "b1" else out[b][arm]["agg"]
                summ[f"{b}/{arm}"] = {"tok_s": g.get("steady_tok_s") if b == "b1" else g.get("paired_agg_tok_s"),
                                      "per_seq_tok_s": None if b == "b1" else g.get("paired_per_seq_tok_s"),
                                      "tokens_per_step": g.get("tokens_per_step")}
    print("summary", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
