# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N26 check (simulator or card): `DSALayer.prefill_select` with the fused DSA glue (NC95_DSA_GLUE) on vs off, same
inputs, bitwise. PREFILL_SCORE_MB=0 forces 32-row chunks so the multi-chunk o_unpack path is exercised.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n26_dsa_glue_e2e.py \
        --cases 512:64 300:50 --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.n7_dsa_prefill_check import host_topk
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--hq", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--cases", nargs="+", default=["512:64", "300:50"], help="pos:T")
    ap.add_argument("--score-mb", type=int, nargs="+", default=[0, 64])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.ops import Ops

    if mesh.nc95_mode == "sim":
        ttnn.experimental.topk_large_indices = host_topk(ttnn, mesh)
    hd, S = 256, a.smax
    g = torch.Generator().manual_seed(0)
    K = torch.randn(S, hd, generator=g).bfloat16()
    V = torch.randn(S, hd, generator=g).bfloat16()
    IK = torch.randn(S, 128, generator=g).bfloat16()
    up = lambda x, dt=ttnn.bfloat16: R.upload(mesh, x, dtype=dt)  # noqa: E731
    st = {"k": up(K.view(1, 1, S, hd)), "v": up(V.view(1, 1, S, hd)), "ik": up(IK.view(1, 1, S, 128))}
    res = []
    try:
        for hq in a.hq:
            lay = D.DSALayer.__new__(D.DSALayer)
            lay.ops, lay.Hq, lay.hd, lay.ihd, lay.ih, lay.topk = Ops(mesh), hq, hd, 128, 4, a.topk
            for case in a.cases:
                pos, T = (int(x) for x in case.split(":"))
                q = torch.randn(T, hq * hd, generator=g).bfloat16()
                qi = (torch.randn(T, 512, generator=g) * 0.2).bfloat16()
                wts = torch.randn(T, 4, generator=g) * 0.05
                qd, qid, wd = up(q.view(1, 1, T, -1)), up(qi.view(1, 1, T, -1)), up(wts.view(1, 1, T, 4), ttnn.float32)
                for mb in a.score_mb:
                    D.PREFILL_SCORE_MB = mb
                    outs = {}
                    for glue in (False, True):
                        D.GLUE = glue
                        o = lay.prefill_select(qd, qid, wd, st, pos)
                        outs[glue] = (R.to_host(o, mesh).view(T, -1), str(o.dtype), tuple(o.shape), str(o.layout))
                    a0, a1 = outs[False][0], outs[True][0]
                    r = {"hq": hq, "pos": pos, "T": T, "score_mb": mb, "bitwise": bool(torch.equal(a0.view(torch.int16) if a0.dtype == torch.bfloat16 else a0, a1.view(torch.int16) if a1.dtype == torch.bfloat16 else a1)),
                         "maxabs": (a0.float() - a1.float()).abs().max().item(), "meta_off": outs[False][1:], "meta_on": outs[True][1:]}
                    print(json.dumps(r), flush=True)
                    res.append(r)
    finally:
        json.dump({"args": vars(a), "results": res, "all_bitwise": all(r["bitwise"] for r in res)}, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
