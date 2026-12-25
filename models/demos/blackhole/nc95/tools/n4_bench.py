# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N4 B=1 benchmark + greedy smoke: fixed prompts (tools/n4_bench_prompts.py), MTP off and on, traced decode.

Per prompt and mode: segmented prefill (timed), then greedy decode to max_new tokens or EOS:
  off: tt/decode.py Decoder (one trace replay per token);
  on:  tt/decode.py SpecDecoder (verify / commit / draft / chain replays, depth 3).
Steady-state numbers exclude the steps that ran eagerly to capture a new trace (first step per key bucket).
Also records the tokens (first divergence from the oracle for the corpus prompts; off vs on identity).

    /data/tools/tt-hw -n nc95-bench /data/q38fn-ws/validation/paged/hwguard.sh 3600 \
        python models/demos/blackhole/nc95/tools/n4_bench.py --prompts .../bench_prompts.json --out bench.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import serve_open, load_avg
from models.demos.blackhole.nc95.tt import runtime as R

EOS = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--modes", nargs="*", default=["off", "on"])
    ap.add_argument("--max-new", type=int, default=0, help="0 = the prompt's max_new")
    ap.add_argument("--max-ctx", type=int, default=0, help="0 = longest prompt + max_new, rounded up to 1024")
    ap.add_argument("--seg", type=int, default=None, help="prefill segment rows (default: the model choice, NC95Device.prefill_seg)")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--ignore-eos", action="store_true", help="soak (N49): decode to max_new whatever the tokens")
    a = ap.parse_args()
    if a.ignore_eos:
        global EOS
        EOS = -1  # no token ends a request
    prompts = [p for p in json.load(open(a.prompts)) if a.ids is None or p["id"] in a.ids]
    need = max(len(p["tokens"]) + (a.max_new or p["max_new"]) + 8 for p in prompts)
    max_ctx = a.max_ctx or (need + 1023) // 1024 * 1024
    out = {"args": vars(a), "max_ctx": max_ctx, "load_start": load_avg(), "items": []}
    t_all = time.time()
    mesh = R.open_mesh(a.tp, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp="on" in a.modes)
        out["model_load_s"] = m.load_s
        st = m.new_state(mtp="on" in a.modes)
        dec = Decoder(m, st, use_trace=not a.no_trace) if "off" in a.modes else None
        spec = SpecDecoder(m, st, use_trace=not a.no_trace) if "on" in a.modes else None
        out["dram_after_alloc"] = R.dram_view(mesh)
        print("loaded", m.load_s, out["dram_after_alloc"], flush=True)
        serve_open(m, [st], [dec, spec], seg=a.seg, out=out)  # N32 (fixed forms): warm everything, forbid misses
        for p in prompts:
            toks, n_new = p["tokens"], a.max_new or p["max_new"]
            P = len(toks)
            for mode in a.modes:
                m.reset_state(st)
                item = {"id": p["id"], "mode": mode, "prompt_len": P, "load_start": load_avg()}
                tb = time.time()
                t0, g_last = m.prefill(toks, st, seg=a.seg, mtp=(mode == "on"))
                item["prefill_s"] = time.time() - tb
                item["prefill_tok_s"] = P / item["prefill_s"]
                gen, step_ms, eager = [t0], [], []
                if mode == "off":
                    ncap = 0
                    while len(gen) < n_new and gen[-1] != EOS:
                        ts = time.time()
                        tok = int(dec.step([gen[-1]], P + len(gen) - 1)[0])
                        step_ms.append(1e3 * (time.time() - ts))
                        eager.append(len(dec.traces) > ncap)
                        ncap = len(dec.traces)
                        gen.append(tok)
                else:
                    drafts = spec.start(g_last, P)
                    ncap, acc = len(spec.traces), []
                    while len(gen) < n_new and gen[-1] != EOS:
                        ts = time.time()
                        emitted, drafts = spec.step(gen[-1], drafts, P + len(gen) - 1)
                        step_ms.append(1e3 * (time.time() - ts))
                        eager.append(len(spec.traces) > ncap)
                        ncap = len(spec.traces)
                        acc.append(len(emitted) - 1)
                        if EOS in emitted:
                            emitted = emitted[: emitted.index(EOS) + 1]
                        gen += emitted
                    gen = gen[:n_new]
                    item["accepted"] = acc
                    item["mean_accepted"] = sum(acc) / max(1, len(acc))
                    item["tokens_per_step"] = 1 + item["mean_accepted"]
                ss = [t for t, e in zip(step_ms, eager) if not e]
                item["steps"] = len(step_ms)
                item["eager_steps"] = sum(eager)
                if ss:
                    item["step_ms_median"] = float(torch.tensor(ss).median())
                    item["step_ms_mean"] = sum(ss) / len(ss)
                    toks_ss = sum(1 + x for x, e in zip(item.get("accepted", [0] * len(step_ms)), eager) if not e)
                    item["decode_tok_s"] = toks_ss / (sum(ss) / 1e3)
                item["decode_wall_s"] = sum(step_ms) / 1e3
                item["gen"] = gen
                ref = p.get("oracle_gen")
                if ref:
                    item["first_div_oracle"] = next((j for j, (x, y) in enumerate(zip(gen, ref)) if x != y), None)
                item["load_end"] = load_avg()
                out["items"].append(item)
                print(p["id"], mode, json.dumps({k: v for k, v in item.items() if k not in ("gen", "accepted")}), flush=True)
        for p in prompts:
            g = {it["mode"]: it["gen"] for it in out["items"] if it["id"] == p["id"]}
            if "off" in g and "on" in g:
                n = min(len(g["off"]), len(g["on"]))
                d = next((j for j in range(n) if g["off"][j] != g["on"][j]), None)
                out.setdefault("off_vs_on_first_div", {})[p["id"]] = d
        out["dram_end"] = R.dram_view(mesh)
        tm = [v for d in (dec, spec) if d for v in d.trace_mb.values()]
        out["trace_mb_peak"] = max(tm) if tm else None
        out["trace_region_mb"] = a.trace_mb
        if dec:
            out["capture_s_off"] = {str(k): v for k, v in dec.capture_s.items()}
            out["trace_mb_off"] = {str(k): v for k, v in dec.trace_mb.items()}  # region in use after each capture
            dec.release()
        if spec:
            out["capture_s_on"] = spec.capture_s
            out["trace_mb_on"] = dict(spec.trace_mb)
            out["spec_stats"] = {k: v for k, v in spec.stats.items() if k != "accepted"}
            spec.release()
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t_all
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("off_vs_on_first_div", out.get("off_vs_on_first_div"), flush=True)


if __name__ == "__main__":
    main()
