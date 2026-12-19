# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N10 decode profile: the traced plain 1-row step and every traced unit of a speculative step (verify at depth+1
rows, commit, draft, chain), attributed to nc95 code sites, at one prompt (default ctx8k).

--mode prof (device profiler on: TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=20000): per program kernel time per (unit, component, site, op, layer kind);
op-to-op gaps per unit.
--mode time (profiler off): blocking replay wall time per unit trace (device + dispatch, no host work) and the
host-loop step times (Decoder.step / SpecDecoder.stats), so host overhead = step wall - replay walls.
"""

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n4_profile import read_programs
from models.demos.blackhole.nc95.tt import runtime as R

DRIVERS = {"model", "decode", "n10_profile", "n4_profile"}
TT = "/nc95/tt/"


class Labeler:
    """records (first device op id, op name, component, site, layer, layer kind) at every ttnn call"""

    def __init__(self, kinds):
        self.records, self.active, self._orig, self.kinds = [], False, None, kinds

    def __enter__(self):
        import ttnn
        from ttnn import decorators

        orig, lab, get_id = decorators.FastOperation.__call__, self, ttnn._ttnn.get_device_operation_id
        self._orig = orig

        def call(op_self, *args, **kwargs):
            if lab.active:
                comp, site, layer, unit = _label()
                lab.records.append((int(get_id()), op_self.python_fully_qualified_name, comp, site, layer,
                                    lab.kinds.get(layer, "-"), unit))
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


def _mod(fn):
    p = Path(fn)
    return p.parent.name if p.stem == "__init__" else p.stem


def _label():
    f = sys._getframe(2)
    frames, layer, unit = [], -1, "?"
    while f is not None:
        fn = f.f_code.co_filename
        if TT in fn or "/nc95/tools/" in fn:
            frames.append((_mod(fn), f.f_code.co_name))
            if f.f_code.co_name in ("_forward_fused_resid", "block") and layer < 0:
                v = f.f_locals.get("bi", -1)
                layer = int(v) if isinstance(v, int) else -1
            if f.f_code.co_name in ("_verify", "_draft", "_chain", "_commit_all", "_run"):
                unit = f.f_code.co_name.strip("_")
        f = f.f_back
    if not frames:
        return "other", "other", layer, unit
    site = f"{frames[0][0]}.{frames[0][1]}"
    comp = site
    for mod, fun in reversed(frames):
        if mod not in DRIVERS:
            comp = f"{mod}.{fun}"
            break
    # model-level pieces get their own component names
    if comp.startswith("model.") or comp.startswith("decode."):
        comp = site
    return comp, site, layer, unit


def summarize(rows, lab, chip):
    rows = sorted((r for r in rows if r["chip"] == chip), key=lambda r: r["start"])
    keys = ("component", "site", "op", "kind", "kind_site", "unit")
    agg = {k: defaultdict(lambda: [0, 0]) for k in keys}
    prev, gaps = None, 0
    for r in rows:
        rec = lab.find(r["base_id"])
        op, comp, site, layer, kind, unit = rec[1:] if rec else ("?",) * 6
        for k, v in (("component", comp), ("site", site), ("op", op), ("kind", kind), ("kind_site", f"{kind}:{site}"),
                     ("unit", unit)):
            agg[k][v][0] += r["kernel_ns"]
            agg[k][v][1] += 1
        if prev is not None:
            gaps += max(0, r["start"] - prev)
        prev = max(prev or 0, r["end"])
    tot = sum(r["kernel_ns"] for r in rows)
    out = {"programs": len(rows), "kernel_ms": tot / 1e6, "gaps_ms": gaps / 1e6,
           "span_ms": (rows[-1]["end"] - rows[0]["start"]) / 1e6 if rows else 0}
    for k, d in agg.items():
        out[k] = sorted(([n, v[0] / 1e6, v[1]] for n, v in d.items()), key=lambda x: -x[1])[:60]
    return out


def split_runs(rows):
    """group replayed programs by (trace id, trace counter): one group per trace execution"""
    g = defaultdict(list)
    for r in rows:
        g[(r["trace_id"], r["trace_counter"])].append(r)
    return dict(sorted(g.items(), key=lambda kv: min(r["start"] for r in kv[1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["prof", "time"], required=True)
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-n8/bench_prompts.json")
    ap.add_argument("--id", default="ctx8k")
    ap.add_argument("--max-ctx", type=int, default=9216)
    ap.add_argument("--warm", type=int, default=8, help="spec steps before the measured ones")
    ap.add_argument("--steps", type=int, default=3, help="measured spec steps (prof) / replays x10 (time)")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--plen", type=int, default=7936, help="prompt prefix length (7936: every step stays in the 8192 key bucket)")
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder, bucket

    toks = next(p for p in json.load(open(a.prompts)) if p["id"] == a.id)["tokens"][: a.plen]
    P = len(toks)
    out = {"args": vars(a), "load_start": load_avg(), "prompt_len": P}
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    from models.demos.blackhole.nc95.tt.model import NC95Device

    prof = a.mode == "prof"
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=True)
        kinds = {bi: f"{L['kind']}+{L['ffn']}" for bi, L in m.layers.items()}
        out["layers"] = {str(k): v for k, v in kinds.items()}
        st = m.new_state(mtp=True)
        with Labeler(kinds) as lab:
            # ---------------------------------------------------------------- plain 1-row traced step
            t0, _ = m.prefill(toks, st)
            dec = Decoder(m, st, rows=1)
            gen = [t0]
            lab.active = prof  # label the eager + capture step (replays map back to the captured op ids)
            if prof:
                read_programs(mesh)  # drop the prefill
            for i in range(4):
                gen.append(int(dec.step([gen[-1]], P + i)[0]))
                if prof:
                    read_programs(mesh)  # drop (keeps the profiler buffers small)
            lab.active = False
            Sp = bucket(P + 4 + 1, dec.smax)
            tid, _ = dec.traces[Sp]
            if prof:
                read_programs(mesh)
                for _ in range(2):
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                rows = read_programs(mesh)
                runs = split_runs([r for r in rows if r["chip"] == 0])
                last = list(runs.values())[-1]
                out["plain"] = {c: summarize([r for r in rows if (r["trace_counter"] == last[0]["trace_counter"])], lab, c)
                                for c in (0, 1)}
            else:
                walls = []
                for _ in range(a.reps):
                    tb = time.time()
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    walls.append(1e3 * (time.time() - tb))
                steps = []
                for i in range(a.reps):
                    tb = time.time()
                    gen.append(int(dec.step([gen[-1]], P + 4 + i)[0]))
                    steps.append(1e3 * (time.time() - tb))
                out["plain"] = {"replay_ms": statistics.median(walls), "step_ms": statistics.median(steps)}
            print("plain", json.dumps({k: v for k, v in out["plain"].items() if not isinstance(v, dict)}
                                      or {c: {k: out["plain"][c][k] for k in ("programs", "kernel_ms", "gaps_ms")}
                                          for c in (0, 1)}), flush=True)
            dec.release()
            m.decoders.remove(dec)
            # ---------------------------------------------------------------- spec units
            m.reset_state(st)
            spec = SpecDecoder(m, st)
            t0, g_last = m.prefill(toks, st, mtp=True)
            if prof:
                read_programs(mesh)
            drafts = spec.start(g_last, P)
            gen = [t0]
            lab.active = prof
            for _ in range(a.warm):
                em, drafts = spec.step(gen[-1], drafts, P + len(gen) - 1)
                gen += em
                if prof:
                    read_programs(mesh)
            lab.active = False
            names = {}
            for key, (tid, _) in spec.traces.items():
                try:
                    names[int(tid)] = str(key)
                except Exception:
                    pass
            out["trace_keys"] = {str(k): v for k, v in names.items()}
            if prof:
                read_programs(mesh)
                res = []
                for _ in range(a.steps):
                    em, drafts = spec.step(gen[-1], drafts, P + len(gen) - 1)
                    gen += em
                    rows = read_programs(mesh)
                    step = {"accepted": len(em) - 1, "units": []}
                    for c in (0, 1):
                        for (ti, tc), rr in split_runs([r for r in rows if r["chip"] == c]).items():
                            s = summarize(rr, lab, c)
                            s.update({"chip": c, "trace_id": ti, "key": names.get(ti, "?")})
                            step["units"].append(s)
                    res.append(step)
                    print("spec step", step["accepted"], [(u["chip"], u["key"], round(u["kernel_ms"], 3), u["programs"])
                                                         for u in step["units"]], flush=True)
                out["spec"] = res
            else:
                walls = {}
                for key, (tid, _) in spec.traces.items():
                    w = []
                    for _ in range(a.reps):
                        tb = time.time()
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        w.append(1e3 * (time.time() - tb))
                    walls[str(key)] = statistics.median(w)
                # restore a consistent state is not needed for timing; the step loop below re-verifies from gen
                for k in spec.stats:
                    if isinstance(spec.stats[k], list):
                        spec.stats[k].clear()
                t_steps = []
                m.reset_state(st)
                spec.release()
                t0, g_last = m.prefill(toks, st, mtp=True)
                drafts = spec.start(g_last, P)
                gen = [t0]
                for i in range(a.warm + a.reps):
                    tb = time.time()
                    em, drafts = spec.step(gen[-1], drafts, P + len(gen) - 1)
                    gen += em
                    if i >= a.warm:
                        t_steps.append(1e3 * (time.time() - tb))
                sst = {k: statistics.median(v[a.warm:]) for k, v in spec.stats.items() if isinstance(v, list) and v
                       and k != "accepted"}
                out["spec"] = {"replay_ms": walls, "step_ms": statistics.median(t_steps), "stats_ms": sst,
                               "accepted_mean": statistics.mean(spec.stats["accepted"][a.warm:])}
                print("spec", json.dumps(out["spec"]), flush=True)
            spec.release()
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
