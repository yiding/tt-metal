# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N39 in-model check (simulator-sized, TP2): the decoders with the AR rows form (tt/fused/ar_rows) on vs off on a block
subset. Every fused-residual forward's output h (plain R=1, spec verify rows, MTP / draft forms that use it) is recorded
in the eager runs and compared bitwise between the arms; the emitted tokens of eager and traced runs must agree too.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 python .../n39_sim_model.py --blocks 0 2 3 4 --out f.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0, 2, 3, 4])
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--modes", nargs="*", default=["eager", "trace"])
    ap.add_argument("--trace-mb", type=int, default=256)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    prompt = toks[: a.prompt_len]
    P = len(prompt)
    out = {"args": vars(a), "load_start": load_avg(), "arms": {}}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.fused import ar_rows

    prm = S.SamplingParams(temperature=1.0, min_p=0.005, seed=4242)
    rec = []
    orig = M.NC95Device._forward_fused_resid

    def hooked(self, S_, st, pos, trace=None, free=False):
        h = orig(self, S_, st, pos, trace, free)
        if hook_on[0]:
            rec.append(torch.stack(R.card_tensors(h)))
        return h

    hook_on = [False]
    M.NC95Device._forward_fused_resid = hooked
    n_un = [0]
    un_orig = ar_rows.unshard

    def un_count(*args, **kw):
        n_un[0] += 1
        return un_orig(*args, **kw)

    ar_rows.unshard = un_count
    t_start = time.time()
    ok = True
    try:
        m = M.NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True)
        st = m.new_state(mtp=True)
        for arm in ("off", "on"):
            ar_rows.ENABLED = arm == "on"
            res = {}
            for mode in a.modes:
                hook_on[0] = mode == "eager"
                rec.clear()
                n_un[0] = 0
                dec = Decoder(m, st, use_trace=(mode == "trace"))
                m.reset_state(st)
                t0, _ = m.prefill(prompt, st, mtp=False, params=prm)
                gen = [t0]
                for i in range(a.steps):
                    gen.append(int(dec.step([gen[-1]], P + i, params=prm)[0]))
                dec.release()
                m.decoders.remove(dec)
                res[f"plain_{mode}"] = {"gen": gen, "h": list(rec), "unshards": n_un[0]}
                n_un[0] = 0
                rec.clear()
                d = SpecDecoder(m, st, depth=a.depth, use_trace=(mode == "trace"))
                m.reset_state(st)
                t0, g_last = m.prefill(prompt, st, mtp=True, params=prm)
                drafts = d.start(g_last, P)
                gen, acc = [t0], []
                while len(gen) < a.steps + 1:
                    em, drafts = d.step(gen[-1], drafts, P + len(gen) - 1, params=prm)
                    acc.append(len(em) - 1)
                    gen += em
                d.release()
                m.decoders.remove(d)
                res[f"spec_{mode}"] = {"gen": gen, "acc": acc, "h": list(rec), "unshards": n_un[0]}
            out["arms"][arm] = res
            print(arm, {k: (v["gen"], len(v["h"]), v["unshards"]) for k, v in res.items()}, flush=True)
        summ = {}
        for key in out["arms"]["off"]:
            A, B = out["arms"]["off"][key], out["arms"]["on"][key]
            same_gen = A["gen"] == B["gen"]
            hs = [tuple(x.shape) == tuple(y.shape) and torch.equal(x, y) for x, y in zip(A["h"], B["h"])]
            summ[key] = {"gen_equal": same_gen, "h_calls": len(hs), "h_bitwise": all(hs) and len(A["h"]) == len(B["h"]),
                         "rows": sorted({int(x.shape[-2]) for x in A["h"]})}
            ok &= same_gen and summ[key]["h_bitwise"]
        for arm in ("off", "on"):
            r = out["arms"][arm]
            for kind in ("plain", "spec"):
                if f"{kind}_trace" in r and f"{kind}_eager" in r:
                    e = r[f"{kind}_eager"]["gen"] == r[f"{kind}_trace"]["gen"]
                    summ[f"{arm}_{kind}_trace_eq_eager"] = e
                    ok &= e
        for arm in out["arms"].values():
            for v in arm.values():
                v.pop("h")
        out["summary"] = summ
        print(json.dumps(summ, indent=1), flush=True)
    finally:
        M.NC95Device._forward_fused_resid = orig
        ar_rows.unshard = un_orig
        R.close_mesh(mesh)
    out["ok"] = bool(ok)
    out["secs"] = round(time.time() - t_start, 1)
    out["load_end"] = load_avg()
    print("RESULT", "ALL OK" if ok else "MISMATCH", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
