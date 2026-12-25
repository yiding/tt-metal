# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N41 end-to-end check (simulator-sized): the fused-residual decode forward on a block subset (one block of each kind:
gdp + dense, dsa + moe, gdp + moe) plus the MTP layer, with the live-rows SFPU (NC95_RESID_LIVE_ROWS) off vs on in one
process. Per arm: reset, prefill the prompt, then eager decode units of rows 1 and 3 (StepInputs + devpos, the trunk's
_forward_fused_resid, then mtp_x on its output). Every resid.run / ln.run output is recorded (live rows, as bytes); the
arms must agree call by call and on the final hidden rows, i.e. no consumer reads the tile padding rows the live-rows
kernels now leave unchanged.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n41_e2e_sim.py --out f.json
"""

import argparse
import hashlib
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
    ap.add_argument("--blocks", type=int, nargs="*", default=[0, 3, 4])
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--max-ctx", type=int, default=1024)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    prompt = toks[: a.prompt_len]
    P = len(prompt)
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.fused import ln, resid
    from models.demos.blackhole.nc95.tt.model import NC95Device

    rec = []

    def live_bytes(t):
        if isinstance(t, tuple):  # N29: (dram, activation shard) pairs
            return [live_bytes(x) for x in t]
        rows = int(tuple(t.shape)[-2])
        parts = []
        for d in ttnn.get_device_tensors(t):
            x = d.cpu().to_torch_with_padded_shape()[..., :rows, :].contiguous()
            parts.append(hashlib.sha1(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32).numpy().tobytes()).hexdigest()[:16])
        return parts

    o_run, o_ln = resid.run, ln.run

    def run_hook(S, **kw):
        Sn, outs = o_run(S, **kw)
        rec.append(("resid", int(tuple(S.shape)[-2]), live_bytes(Sn) if Sn is not None else None, [live_bytes(o) for o in outs]))
        return Sn, outs

    def ln_hook(x, *args, **kw):
        y = o_ln(x, *args, **kw)
        rec.append(("ln", int(tuple(x.shape)[-2]), None, [live_bytes(y)]))
        return y

    resid.run, ln.run = run_hook, ln_hook
    t0 = time.time()
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True)
        st = m.new_state(mtp=True)
        from models.demos.blackhole.nc95.tt.dsa import DSALayer
        smax = DSALayer.smax(next(v for v in st["layers"].values() if "ik" in v))
        key_ar = m.key_arange(smax)
        arms = {}
        for arm in ("whole", "live", "whole2"):
            resid.LIVE_ROWS = arm == "live"
            rec.clear()
            m.reset_state(st)
            m.prefill(prompt, st, mtp=False)
            n_pre = len(rec)
            p = P
            hs = []
            for R_ in a.rows:
                inp = StepInputs(m, R_)
                inp.set(m.emb[torch.tensor(toks[p:p + R_])].float(), p)
                dp = inp.devpos(key_ar, bucket(p + R_, smax))
                S = ttnn.multiply(inp.x, m.ones3)
                h = m._forward_fused_resid(S, st, dp)
                g = m.mtp_x(inp.x, h, st, dp)
                hs.append((live_bytes(h), live_bytes(g)))
                p += R_
            arms[arm] = {"calls": [list(r) for r in rec[n_pre:]], "prefill_calls": n_pre, "h": hs}
            print(arm, "decode resid/ln calls", len(rec) - n_pre, "wall", round(time.time() - t0, 1), flush=True)
        w, l, w2 = arms["whole"], arms["live"], arms["whole2"]
        out["calls"] = len(w["calls"])
        out["rows_seen"] = sorted({c[1] for c in w["calls"]})
        out["calls_equal"] = w["calls"] == l["calls"]
        out["first_diff"] = next((i for i, (x, y) in enumerate(zip(w["calls"], l["calls"])) if x != y), None)
        out["h_equal"] = w["h"] == l["h"]
        out["whole_repeat_equal"] = w["calls"] == w2["calls"] and w["h"] == w2["h"]
        out["ok"] = bool(out["calls_equal"] and out["h_equal"] and out["whole_repeat_equal"] and out["calls"] > 0)
    finally:
        resid.run, ln.run = o_run, o_ln
        resid.LIVE_ROWS = True
        R.close_mesh(mesh)
    out["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in out.items() if k != "args"}), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
