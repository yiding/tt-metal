# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N4 decode profile: per-program device kernel time of one B=1 decode step, attributed to nc95 code sites.

Run on the cards with the device profiler on (TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=20000). Prefills a prompt, runs one eager decode step with every ttnn call
labelled (the attribution pattern of qwen38 tools/qwen38_decode_profile.py OpLabeler, adapted to nc95 frames), then
captures that step as a trace and replays it; reports kernel time per component / site / op for the eager step and the
trace replay (kernel sum, op-to-op gaps, replay wall time).

    TT_METAL_DEVICE_PROFILER=1 ... python models/demos/blackhole/nc95/tools/n4_profile.py --out prof.json
"""

import argparse
import bisect
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

KERNEL = "DEVICE KERNEL DURATION [ns]"
DEVICE_ID_BITS = 10
DRIVERS = {"model", "decode", "n4_profile"}


class Labeler:
    def __init__(self):
        self.records, self.active, self._orig = [], False, None

    def __enter__(self):
        import ttnn
        from ttnn import decorators

        orig, lab, get_id = decorators.FastOperation.__call__, self, ttnn._ttnn.get_device_operation_id
        self._orig = orig

        def call(op_self, *args, **kwargs):
            if lab.active:
                lab.records.append((int(get_id()), op_self.python_fully_qualified_name, *_label()))
            return orig(op_self, *args, **kwargs)

        decorators.FastOperation.__call__ = call
        return self

    def __exit__(self, *exc):
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._orig

    def find(self, base_id):
        starts = [r[0] for r in self.records]
        i = bisect.bisect_right(starts, base_id) - 1
        return self.records[i] if i >= 0 else None


def _label():
    f = sys._getframe(2)
    frames, layer = [], -1
    while f is not None:
        fn = f.f_code.co_filename
        if "/nc95/" in fn:
            pth = Path(fn)
            frames.append((pth.parent.name if pth.stem == "__init__" else pth.stem, f.f_code.co_name))
            if f.f_code.co_name == "block" and layer < 0:
                layer = int(f.f_locals.get("bi", -1))
        f = f.f_back
    if not frames:
        return "other", "other", layer
    sf = next((fr for fr in frames if fr[0] != "fused"), frames[0])  # the caller of the fused helper layer
    site = f"{sf[0]}.{sf[1]}"
    comp = site
    for mod, fun in reversed(frames):
        if mod not in DRIVERS:
            comp = f"{mod}.{fun}"
            break
    return comp, site, layer


def read_programs(mesh):
    import ttnn

    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    rows = []
    for chip, progs in ttnn.get_latest_programs_perf_data().items():
        for p in progs:
            res = p.program_analyses_results
            k = res.get(KERNEL)
            if k is None:
                continue
            uid = p.program_execution_uid
            rows.append({"chip": int(chip), "base_id": int(uid.runtime_id) >> DEVICE_ID_BITS, "trace_id": int(uid.trace_id),
                         "trace_counter": int(uid.trace_id_counter), "kernel_ns": int(k.duration),
                         "start": int(k.start_timestamp), "end": int(k.end_timestamp), "cores": int(p.core_count)})
    return rows


def summarize(rows, lab, chip=0):
    rows = sorted((r for r in rows if r["chip"] == chip), key=lambda r: r["start"])
    agg = {k: defaultdict(lambda: [0, 0]) for k in ("component", "site", "op", "component_site_op")}
    prev, gaps = None, 0
    for r in rows:
        rec = lab.find(r["base_id"])
        op, comp, site = (rec[1], rec[2], rec[3]) if rec else ("?", "?", "?")
        for k, v in (("component", comp), ("site", site), ("op", op), ("component_site_op", f"{comp}|{site}|{op}")):
            agg[k][v][0] += r["kernel_ns"]
            agg[k][v][1] += 1
        if prev is not None:
            gaps += max(0, r["start"] - prev)
        prev = r["end"]
    span = (rows[-1]["end"] - rows[0]["start"]) if rows else 0
    tot = sum(r["kernel_ns"] for r in rows)
    out = {"programs": len(rows), "kernel_ms": tot / 1e6, "span_ms": span / 1e6, "gaps_ms": gaps / 1e6}
    for k, d in agg.items():
        out[k] = sorted(([n, v[0] / 1e6, v[1]] for n, v in d.items()), key=lambda x: -x[1])[: 120 if k == "component_site_op" else 40]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-n4/bench_prompts.json")
    ap.add_argument("--id", default="capital")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--replays", type=int, default=2)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--prefill", type=int, default=0, help="profile a labelled eager prefill of this many tokens instead")
    ap.add_argument("--prefill-id", default="ctx8k")
    a = ap.parse_args()
    import ttnn

    toks = next(p for p in json.load(open(a.prompts)) if p["id"] == a.id)["tokens"]
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    from models.demos.blackhole.nc95.tt.decode import Decoder, bucket
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        st = m.new_state(mtp=False)
        if a.prefill:
            ptoks = next(p for p in json.load(open(a.prompts)) if p["id"] == a.prefill_id)["tokens"][: a.prefill]
            m.prefill(ptoks, st)  # compile
            m.reset_state(st)
            read_programs(mesh)  # drop
            tb = time.time()
            m.prefill(ptoks, st)
            ttnn.synchronize_device(mesh)
            out["prefill_wall_s"] = time.time() - tb
            read_programs(mesh)  # drop
            m.reset_state(st)
            with Labeler() as lab:
                lab.active = True
                m.prefill(ptoks, st)
                lab.active = False
                rows_p = read_programs(mesh)
            out["prefill"] = summarize(rows_p, lab)
            o = out["prefill"]
            print("prefill", a.prefill, "wall_s", out["prefill_wall_s"],
                  json.dumps({k: o[k] for k in ("programs", "kernel_ms", "span_ms", "gaps_ms")}), flush=True)
            for k in ("component", "site", "op"):
                for row in o[k][:20]:
                    print("  ", k, row, flush=True)
            out["load_end"] = load_avg()
            json.dump(out, open(a.out, "w"), indent=1)
            return
        dec = Decoder(m, st, rows=a.rows)
        t0, _ = m.prefill(toks, st)
        read_programs(mesh)  # drop
        P = len(toks)
        dec.step([t0] * a.rows, P)  # eager + capture of the bucket (compiles)
        read_programs(mesh)  # drop
        with Labeler() as lab:
            lab.active = True
            dec.use_trace = False
            dec.step([t0] * a.rows, P + a.rows)
            lab.active = False
            rows_e = read_programs(mesh)
            out["eager"] = summarize(rows_e, lab)
            json.dump(out, open(a.out, "w"), indent=1)
            print("eager", json.dumps({k: out["eager"][k] for k in ("programs", "kernel_ms", "span_ms", "gaps_ms")}), flush=True)
            # trace: capture a fresh one with labels, replay
            Sp = bucket(P + 2 * a.rows + a.rows, dec.smax)
            dec.inp.set(m.emb[[t0] * a.rows].float(), P + 2 * a.rows)
            lab.active = True
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            dec._run(Sp)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            lab.active = False
            read_programs(mesh)
            walls = []
            for _ in range(a.replays):
                tb = time.time()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                walls.append(1e3 * (time.time() - tb))
                rows_t = read_programs(mesh)
            print("trace rows", len(rows_t), sorted({(r["trace_id"], r["trace_counter"]) for r in rows_t})[:5], flush=True)
            out["trace"] = summarize(rows_t, lab)
            out["trace"]["replay_wall_ms"] = walls
            ttnn.release_trace(mesh, tid)
        for ph in ("eager", "trace"):
            o = out[ph]
            print(ph, json.dumps({k: o[k] for k in ("programs", "kernel_ms", "span_ms", "gaps_ms")}), flush=True)
            for k in ("component", "op"):
                for row in o[k][:15]:
                    print("  ", k, row, flush=True)
        dec.release()
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
