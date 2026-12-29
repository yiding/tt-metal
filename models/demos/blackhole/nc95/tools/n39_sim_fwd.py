# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N39 in-model check, light (simulator-sized, TP2, no head / MTP): NC95Device.forward on a block subset with the AR
rows form (tt/fused/ar_rows, with the gathers inside unshard and experts_idx, tt/fused/line_gather) on vs off
(tiles and ttnn.all_gather). Per arm, from a fresh state: forward(6 tokens) then 2 x forward(1 token), and
from another fresh state forward(3 tokens); every returned hidden must be bitwise equal between the arms, and the rows
form must have run in the "on" arm only, always with the gather (calls of unshard and experts_idx counted). Rows <= 16 through `_forward_fused_resid` (called directly:
forward_x takes it only with all blocks loaded), so the fused residual with the gathered parts (every AR site: gdp wo,
dsa wo, moe latent + tail, dense w2) runs as in decode.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 python .../n39_sim_fwd.py --blocks 0 2 3 4 --out f.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0, 2, 3, 4])
    ap.add_argument("--max-ctx", type=int, default=256)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.fused import ar_rows, experts_idx

    n_un, n_x = [0], [0]
    un_orig, x_orig = ar_rows.unshard, experts_idx.run

    def un_count(*args, **kw):
        assert kw.get("gather")
        n_un[0] += 1
        return un_orig(*args, **kw)

    def x_count(*args, **kw):
        assert bool(kw.get("gather")) == bool(kw.get("rows_out"))
        n_x[0] += bool(kw.get("gather"))
        return x_orig(*args, **kw)

    ar_rows.unshard, experts_idx.run = un_count, x_count
    t_start = time.time()
    res = {}
    try:
        m = M.NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=False, load_head=False)

        def fwd(tokens, st):
            """NC95Device.forward through the fused residual path (forward_x takes it only with every block loaded)"""
            T = len(tokens)
            S0 = ttnn.multiply(m.embed(torch.as_tensor(tokens, dtype=torch.long)), m.ones3)
            h = m._forward_fused_resid(S0, st, st["pos"])
            st["pos"] += T
            m.masks.clear()
            return h

        for arm in ("off", "on"):
            ar_rows.ENABLED = arm == "on"
            n_un[0] = n_x[0] = 0
            hs = []
            st = m.new_state(mtp=False)
            hs.append(fwd(toks[:6], st))
            hs.append(fwd(toks[6:7], st))
            hs.append(fwd(toks[7:8], st))
            st2 = m.new_state(mtp=False)
            hs.append(fwd(toks[:3], st2))
            res[arm] = {"h": [torch.stack(R.card_tensors(h)) for h in hs], "unshards": n_un[0], "xidx_gathers": n_x[0]}
            print(arm, "unshards", n_un[0], "xidx", n_x[0], "rows", [int(h.shape[-2]) for h in res[arm]["h"]], flush=True)
            for s in (st, st2):
                m.reset_state(s) if hasattr(m, "reset_state") else None
        eq = [torch.equal(x, y) for x, y in zip(res["off"]["h"], res["on"]["h"])]
        finite = all(bool(torch.isfinite(x).all()) for x in res["on"]["h"])
        out["h_bitwise"] = eq
        out["unshards"] = {k: v["unshards"] for k, v in res.items()}
        out["xidx_gathers"] = {k: v["xidx_gathers"] for k, v in res.items()}
        out["finite"] = finite
        out["ok"] = all(eq) and finite and all(res["on"][k] > 0 and res["off"][k] == 0 for k in ("unshards", "xidx_gathers"))
    finally:
        ar_rows.unshard, experts_idx.run = un_orig, x_orig
        R.close_mesh(mesh)
    out["secs"] = round(time.time() - t_start, 1)
    out["load_end"] = load_avg()
    print("RESULT", "ALL OK" if out.get("ok") else "MISMATCH", {k: out.get(k) for k in ("h_bitwise", "unshards", "xidx_gathers", "finite")},
          flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
