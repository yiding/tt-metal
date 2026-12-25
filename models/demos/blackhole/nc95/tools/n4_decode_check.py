# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N4 step 1 check: the traced decode (tt/decode.py) against the eager host-position decode (NC95Device.forward).

Prefill `--prompt-len` tokens of a corpus sequence, then greedy-decode `--steps` tokens three ways on the same
state (reset between): A = host-position eager (`forward`, N3 style), B = Decoder eager, C = Decoder traced.
Reports the tokens, the per-step top-1 pairs and timings. Small block subsets run on the simulator:

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 python .../n4_decode_check.py \
        --blocks 0 3 --prompt-len 62 --steps 4 --out f.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=None)
    ap.add_argument("--seq", default="long")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--modes", nargs="*", default=["host", "eager", "trace"])
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == a.seq)["tokens"]
    prompt = toks[: a.prompt_len]
    out = {"args": vars(a), "load_start": load_avg(), "runs": {}}
    mesh = R.open_mesh(a.tp, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        spec = any(x.startswith("spec") for x in a.modes)
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=spec, load_head=True)
        st = m.new_state(mtp=spec)
        decs = {mode: Decoder(m, st, use_trace=(mode == "trace")) for mode in a.modes if mode in ("eager", "trace")}
        decs.update({mode: SpecDecoder(m, st, use_trace=(mode == "spec")) for mode in a.modes if mode.startswith("spec")})
        for mode in a.modes:
            for other in decs.values():  # one decoder's traces at a time (as in serving)
                other.release()
            m.reset_state(st)
            P = len(prompt)
            if mode.startswith("spec"):
                d = decs[mode]
                tok, g_last = m.prefill(prompt, st, mtp=True)
                print("spec prefill done", tok, flush=True)
                drafts = d.start(g_last, P)
                print("spec start done", drafts, flush=True)
                gen, ms, acc = [tok], [], []
                while len(gen) < a.steps + 1:
                    t0 = time.time()
                    em, drafts = d.step(gen[-1], drafts, P + len(gen) - 1)
                    ms.append(1e3 * (time.time() - t0))
                    acc.append(len(em) - 1)
                    gen += em
                gen = gen[: a.steps + 1]
                out["runs"][mode] = {"gen": gen, "ms": ms, "accepted": acc}
                print(mode, gen, acc, [round(x, 1) for x in ms], flush=True)
                continue
            h = m.forward(prompt, st)
            hl = ttnn.slice(h, [0, 0, P - 1, 0], [1, 1, P, m.d.dim])
            tok = int(m.pick_top1(R.card_tensors(m.head_top1(hl, m.vocab_ar))[0])[0])
            gen, ms = [tok], []
            for i in range(a.steps):
                t0 = time.time()
                if mode == "host":
                    hl = m.forward([tok], st)
                    tok = int(m.pick_top1(R.card_tensors(m.head_top1(hl, m.vocab_ar))[0])[0])
                else:
                    tok = int(decs[mode].step([tok], P + i)[0])
                ms.append(1e3 * (time.time() - t0))
                gen.append(tok)
            out["runs"][mode] = {"gen": gen, "ms": ms}
            print(mode, gen, [round(x, 1) for x in ms], flush=True)
        for mode, d in decs.items():
            out["runs"][mode]["capture_s"] = {str(k): v for k, v in d.capture_s.items()}
            out["runs"][mode]["trace_mb"] = {str(k): v for k, v in d.trace_mb.items()}
            if hasattr(d, "stats"):
                out["runs"][mode]["unit_ms_median"] = {k: float(torch.tensor(v[1:]).median()) for k, v in d.stats.items()
                                                       if k.endswith("_ms") and len(v) > 1}
        ref = out["runs"][a.modes[0]]["gen"]
        out["same"] = {mode: r["gen"] == ref for mode, r in out["runs"].items()}
        print("same", out["same"], flush=True)
        for d in decs.values():
            d.release()
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
