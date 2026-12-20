# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N4 gate: the full model with 262144-token caches for one sequence (trunk + MTP) and the trace region opened
(default 256 MB), then the N4 paths on it: prefill (chunked GDP, grouped MoE) of a 2.1k prompt, traced speculative
steps, then traced plain decode steps. Reports the per-card DRAM view at each stage and the trace region in use.

    /data/tools/tt-hw -n nc95-262k .../paged/hwguard.sh 1800 python models/demos/blackhole/nc95/tools/n4_open262k.py --out f.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--prompt-len", type=int, default=2112)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--prompts", default=CORPUS, help="N26: prompt source json [{id, tokens}] (default the N1 corpus)")
    ap.add_argument("--id", default="long")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    a = ap.parse_args()
    t0 = time.time()
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        out["dram_empty"] = R.dram_view(mesh)
        m = NC95Device(mesh, max_ctx=a.ctx, load_mtp=True)
        out["dram_weights"] = R.dram_view(mesh)
        st = m.new_state(mtp=True)
        spec, dec = SpecDecoder(m, st), Decoder(m, st)
        out["dram_state"] = R.dram_view(mesh)
        serve_open(m, [st], [spec, dec], out=out)  # N32 (fixed forms): warm everything, forbid misses
        out["open_s"] = time.time() - t0
        out["dram_served"] = R.dram_view(mesh)
        print(json.dumps(out), flush=True)
        src = next(c for c in json.load(open(a.prompts)) if c["id"] == a.id)["tokens"]
        toks = src[: a.prompt_len]
        P = len(toks)
        tb = time.time()
        t0_, g_last = m.prefill(toks, st, mtp=True)
        out["prefill_s"] = time.time() - tb
        out["prefill_seg_info"] = getattr(m, "prefill_seg_info", {"seg": m.prefill_seg()})
        out["dram_prefill"] = R.dram_view(mesh)
        gen, drafts, acc = [t0_], spec.start(g_last, P), []
        for _ in range(a.steps):
            em, drafts = spec.step(gen[-1], drafts, P + len(gen) - 1)
            gen += em
            acc.append(len(em) - 1)
        out["spec_gen"], out["spec_accepted"] = gen, acc
        out["spec_trace_mb"] = spec.trace_mb
        out["dram_spec"] = R.dram_view(mesh)
        spec.release()
        m.reset_state(st)
        t0_, _ = m.prefill(toks, st)
        g2 = [t0_]
        for _ in range(a.steps):
            g2.append(int(dec.step([g2[-1]], P + len(g2) - 1)[0]))
        out["dec_gen"] = g2
        out["dec_trace_mb"] = {str(k): v for k, v in dec.trace_mb.items()}
        out["dram_dec"] = R.dram_view(mesh)
        dec.release()
        out["ref_next"] = src[P : P + 6]
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t0
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if "gen" not in k}), flush=True)


if __name__ == "__main__":
    main()
