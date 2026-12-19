# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP11 decode profile of the production path: sampled (temperature 1.0 / min_p 0.005), MTP depth 2, device accept,
device embedding and the whole spec step as one trace (N22 stage 2 + N23 sampled units), B=1 or B=2 lanes.

Every ttnn call made while the units are captured is labelled with its nc95 site, layer (kind) and unit path (the
chain of spec unit functions on the stack + the callee of the innermost one, e.g.
`_step_units_s/_verify_s|model.forward_x`); trace replays map back to the captured op ids.

--mode prof (TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=20000):
  raw per-program rows (chip, start, end, kernel ns, cores, label) of --steps measured spec steps (one trace execution
  each) and of one plain sampled 1-row step (--plain, B=1 only) -> tools/dp11_analyze.py.
--mode time (profiler off): host-loop step walls (+ accepted per step), then blocking replay walls of every resident
  trace (the step trace; with NC95_SPEC_EMB=0 the separate verify_s / draft_s / chain_s units), plus the plain sampled
  step (--plain).

Prompts: --id from --prompts cut to --plen tokens, or --repeat N: the ctx32k prompt's tokens repeated to N tokens
(a long-context load, not a meaningful prompt; acceptance there is not representative).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n4_profile import read_programs
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

TT = "/nc95/tt/"
DRIVERS = {"model", "decode", "lanes", "dp11_profile", "n4_profile"}
UNITF = {"_step_units_s", "_verify_s", "_draft_s", "_chain_s", "_pick_s", "_run", "_step_units", "_verify_dev",
         "_draft_dev", "_chain_dev", "_verify", "_draft", "_chain", "start", "_chain_from"}


def _mod(fn):
    p = Path(fn)
    return p.parent.name if p.stem == "__init__" else p.stem


def _label(op_name):
    f = sys._getframe(2)
    frames, layer = [], -1
    while f is not None:
        fn = f.f_code.co_filename
        if TT in fn or "/nc95/tools/" in fn:
            frames.append((_mod(fn), f.f_code.co_name))
            if f.f_code.co_name in ("_forward_fused_resid", "block") and layer < 0:
                v = f.f_locals.get("bi", -1)
                layer = int(v) if isinstance(v, int) else -1
        f = f.f_back
    if not frames:
        return "other", "other", layer, "other"
    site = f"{frames[0][0]}.{frames[0][1]}"
    comp = site
    for mod, fun in reversed(frames):
        if mod not in DRIVERS:
            comp = f"{mod}.{fun}"
            break
    if comp.startswith(("model.", "decode.", "lanes.")):
        comp = site
    idx = [i for i, (_, fun) in enumerate(frames) if fun in UNITF]
    if idx:
        i = idx[0]  # innermost unit function
        callee = f"{frames[i - 1][0]}.{frames[i - 1][1]}" if i > 0 else op_name
        unit = "/".join(frames[j][1] for j in reversed(idx)) + "|" + callee
    else:
        unit = "-"
    return comp, site, layer, unit


class Labeler:
    """records (first device op id, op, component, site, layer, layer kind, unit path) at every ttnn call"""

    def __init__(self, kinds):
        self.records, self.active, self._orig, self.kinds = [], False, None, kinds

    def __enter__(self):
        import ttnn
        from ttnn import decorators

        orig, lab, get_id = decorators.FastOperation.__call__, self, ttnn._ttnn.get_device_operation_id
        self._orig = orig

        def call(op_self, *args, **kwargs):
            if lab.active:
                name = op_self.python_fully_qualified_name
                comp, site, layer, unit = _label(name)
                lab.records.append((int(get_id()), name, comp, site, layer, lab.kinds.get(layer, "-"), unit))
            return orig(op_self, *args, **kwargs)

        decorators.FastOperation.__call__ = call
        return self

    def __exit__(self, *exc):
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._orig

    def find(self, base_id):
        import bisect

        starts = [r[0] for r in self.records]
        i = bisect.bisect_right(starts, base_id) - 1
        return self.records[i] if i >= 0 else None


def pack(rows, lab, labels):
    """rows -> compact [chip, start, end, kernel_ns, cores, label id], label table shared per output"""
    out = []
    for r in sorted(rows, key=lambda r: (r["chip"], r["start"])):
        rec = lab.find(r["base_id"])
        key = tuple(rec[1:]) if rec else ("?", "?", "?", -1, "-", "?")
        if key not in labels:
            labels[key] = len(labels)
        out.append([r["chip"], r["start"], r["end"], r["kernel_ns"], r["cores"], labels[key]])
    return out


def by_exec(rows):
    g = {}
    for r in rows:
        g.setdefault((r["chip"], r["trace_id"], r["trace_counter"]), []).append(r)
    return [v for _, v in sorted(g.items(), key=lambda kv: min(r["start"] for r in kv[1]))]


def blocking_walls(mesh, traces, reps):
    import ttnn

    walls = {}
    for key, (tid, _) in traces.items():
        w = []
        for _ in range(reps):
            tb = time.time()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            w.append(1e3 * (time.time() - tb))
        walls[str(key)] = {"median": statistics.median(w), "min": min(w)}
    return walls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["prof", "time"], required=True)
    ap.add_argument("--batch", type=int, choices=[1, 2], default=1)
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-n8/bench_prompts.json")
    ap.add_argument("--id", default="ctx8k")
    ap.add_argument("--plen", type=int, default=0, help="cut the prompt to this many tokens (0: whole prompt)")
    ap.add_argument("--repeat", type=int, default=0, help="prompt = ctx32k tokens repeated to this length")
    ap.add_argument("--max-ctx", type=int, default=0, help="0: prompt + 1024 rounded up to 1024")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--warm", type=int, default=8, help="min spec steps before measuring (more if a step was eager)")
    ap.add_argument("--steps", type=int, default=3, help="measured spec steps (prof)")
    ap.add_argument("--reps", type=int, default=30, help="host-loop steps and blocking replays (time)")
    ap.add_argument("--plain", action="store_true", help="also the plain sampled 1-row step (B=1)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--seg", type=int, default=2048)
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder

    P_all = {p["id"]: p for p in json.load(open(a.prompts))}
    if a.repeat:
        c = P_all["ctx32k"]["tokens"]
        toks = (c * (a.repeat // len(c) + 1))[: a.repeat]
    else:
        toks = P_all[a.id]["tokens"][: a.plen or None]
    P = len(toks)
    max_ctx = a.max_ctx or (P + 1024 + 1023) // 1024 * 1024
    prof = a.mode == "prof"
    out = {"args": vars(a), "load_start": load_avg(), "prompt_len": P, "max_ctx": max_ctx}

    def prm(lane):
        return S.SamplingParams(temperature=a.temperature, top_p=1.0, min_p=a.min_p, top_k=0, seed=a.seed + 7919 * lane)

    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.model import NC95Device

    labels = {}
    try:
        m = NC95Device(mesh, max_ctx=max_ctx, lanes=a.batch, load_mtp=True)
        kinds = {bi: f"{L['kind']}+{L['ffn']}" for bi, L in m.layers.items()}
        out["layers"] = {str(k): v for k, v in kinds.items()}
        states = [m.new_state(mtp=True) for _ in range(a.batch)]
        with Labeler(kinds) as lab:
            # ------------------------------------------------------------ plain sampled 1-row step (reference)
            spec = SpecDecoder(m, states[0], depth=a.depth) if a.batch == 1 else None  # allocated first (snapshots,
            # device embedding table, sampled buffers) as the serving path does; a 262k plain prefill before it fragments DRAM
            if a.plain and a.batch == 1:
                st = states[0]
                tb = time.time()
                t0, _ = m.prefill(toks, st, seg=a.seg, params=prm(0))
                out["prefill_plain_s"] = time.time() - tb
                dec = Decoder(m, st)
                gen = [t0]
                lab.active = prof
                if prof:
                    read_programs(mesh)
                nw = 0
                while True:  # warm until a traced step in a settled bucket
                    had = set(dec.traces)
                    gen.append(int(dec.step([gen[-1]], P + len(gen) - 1, params=prm(0))[0]))
                    nw += 1
                    if prof:
                        read_programs(mesh)
                    if nw >= 4 and dec.traces and set(dec.traces) == had:
                        break
                    assert nw < 60
                out["plain_warm"] = nw
                lab.active = False
                if prof:
                    int(dec.step([gen[-1]], P + len(gen) - 1, params=prm(0))[0])
                    last = {}
                    for e in by_exec(read_programs(mesh)):
                        last[e[0]["chip"]] = e
                    out["plain"] = {"programs": pack([r for e in last.values() for r in e], lab, labels)}
                else:
                    steps = []
                    for i in range(a.reps):
                        tb = time.time()
                        gen.append(int(dec.step([gen[-1]], P + len(gen) - 1, params=prm(0))[0]))
                        steps.append(1e3 * (time.time() - tb))
                    out["plain"] = {"step_ms": statistics.median(steps), "step_ms_all": steps,
                                    "replay": blocking_walls(mesh, dec.traces, a.reps)}
                print("plain", json.dumps({k: v for k, v in out["plain"].items() if k in ("step_ms", "replay")}),
                      flush=True)
                dec.release()
                m.decoders.remove(dec)
                m.release_traces()
            # ------------------------------------------------------------ spec setup
            if a.batch == 1:
                st = states[0]
                m.reset_state(st)
                tb = time.time()
                t0, g_last = m.prefill(toks, st, seg=a.seg, mtp=True, params=prm(0))
                out["prefill_s"] = time.time() - tb
                drafts = spec.start(g_last, P)
                seqs = [{"gen": [t0], "drafts": drafts, "P": P}]
                dec = spec

                def step():
                    s = seqs[0]
                    em, s["drafts"] = spec.step(s["gen"][-1], s["drafts"], s["P"] + len(s["gen"]) - 1, params=prm(0))
                    s["gen"] += em
                    return [len(em) - 1]
            else:
                from models.demos.blackhole.nc95.tt.lanes import LaneDriver

                drv = LaneDriver(m, spec=True, depth=a.depth, states=states, seg=a.seg)
                tb = time.time()
                seqs = [drv._admit(l, {"id": f"lane{l}", "tokens": toks, "max_new": max_ctx - P - 16, "params": prm(l)})
                        for l in range(2)]
                out["prefill_s"] = time.time() - tb
                dec = drv.multi

                def step():
                    ps = [s["P"] + len(s["gen"]) - 1 for s in seqs]
                    em, nd = dec.step([s["gen"][-1] for s in seqs], [s["drafts"] for s in seqs], ps,
                                      params=[s["params"] for s in seqs])
                    for s, e, d in zip(seqs, em, nd):
                        s["gen"] += e
                        s["drafts"] = d
                    return [len(e) - 1 for e in em]

            if prof:
                read_programs(mesh)
            # ------------------------------------------------------------ warm until a traced step
            lab.active = prof
            nwarm, acc_warm = 0, []
            while True:
                had = (dec.warm, set(dec.traces), dec.cur)
                acc_warm.append(step())
                nwarm += 1
                if prof:
                    read_programs(mesh)
                eager = (not had[0]) or bool(set(dec.traces) - had[1]) or dec.cur != had[2]
                if nwarm >= a.warm and not eager:
                    break
                assert nwarm < a.warm + 40, "no steady traced step"
            lab.active = False
            out["warm_steps"], out["bucket"] = nwarm, str(dec.cur)
            out["trace_keys"] = [str(k) for k in dec.traces]
            cur0 = dec.cur
            if prof:
                res = []
                for _ in range(a.steps):
                    acc = step()
                    rows = read_programs(mesh)
                    ex = by_exec(rows)
                    res.append({"accepted": acc, "same_bucket": dec.cur == cur0, "execs": len(ex),
                                "programs": pack(rows, lab, labels)})
                    print("spec step", acc, dec.cur == cur0, len(ex), len(rows), flush=True)
                out["spec"] = res
            else:
                walls, accs = [], []
                for _ in range(a.reps):
                    tb = time.time()
                    accs.append(step())
                    walls.append(1e3 * (time.time() - tb))
                out["spec"] = {"step_ms": statistics.median(walls), "step_ms_all": walls, "accepted": accs,
                               "same_bucket": dec.cur == cur0, "stats_ms": {
                                   k: statistics.median(v[-a.reps:]) for k, v in dec.stats.items()
                                   if isinstance(v, list) and v and k.endswith("_ms")}}
                # blocking replays last (they advance the device state; nothing reads tokens after this)
                out["spec"]["replay"] = blocking_walls(mesh, dec.traces, a.reps)
                print("spec", json.dumps({k: v for k, v in out["spec"].items()
                                          if k in ("step_ms", "replay", "stats_ms", "same_bucket")}), flush=True)
            out["accepted_warm"] = acc_warm
    finally:
        R.close_mesh(mesh)
    out["labels"] = [list(k) for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))
    print("done", a.out, out["load_start"], out["load_end"], flush=True)


if __name__ == "__main__":
    main()
