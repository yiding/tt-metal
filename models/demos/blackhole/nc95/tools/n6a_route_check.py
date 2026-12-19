# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6a check: tt/fused/moe_route against the composed MoELayer.route + experts_indexed slot glue (one device;
simulator or card), on random logits / bias. --off picks the simulated card (0 or 256 with --elocal 256).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n6a_route_check.py
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--offs", type=int, nargs="*", default=[0, 256])
    ap.add_argument("--elocal", type=int, default=256)
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import moe_route
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    EA, k, scale = 512, 10, 3.16
    g = torch.Generator().manual_seed(1)
    bias_h = torch.randn(EA, generator=g) * 0.05
    bias = ttnn.from_torch(bias_h.reshape(1, 1, 1, EA), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
    bias_rep = moe_route.replicate_rows(bias_h, mesh)
    res = []

    def host(x):
        return ttnn.to_torch(x)

    try:
        for off in a.offs:
            ot = torch.zeros(1, 1, 1, 8, dtype=torch.int32)
            ot[0, 0, 0, 0] = off
            card_off = ttnn.from_torch(ot, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
            card_off_f = ttnn.from_torch(torch.full((1, 1, 1, 1), float(off)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
            ar_all = ttnn.from_torch(torch.arange(EA, dtype=torch.float32).reshape(1, 1, 1, EA), dtype=ttnn.float32,
                                     layout=ttnn.TILE_LAYOUT, device=mesh)
            for T in a.rows:
                lg_h = torch.randn(1, 1, T, EA, generator=g) * 2
                lg = ttnn.from_torch(lg_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
                E = a.elocal

                def composed():
                    scores = ttnn.sigmoid(lg)
                    keys = ttnn.add(scores, bias)
                    vals, idx = ttnn.topk(keys, k, dim=-1, largest=True, sorted=True)
                    thr = ttnn.slice(vals, [0, 0, 0, k - 1], [1, 1, T, k])
                    w = ttnn.multiply(scores, ttnn.ge(keys, thr))
                    w = ttnn.multiply(w, ttnn.reciprocal(ops.sum_last(w)))
                    w = ttnn.multiply(w, scale)
                    S = k * T
                    gid = ttnn.reshape(ttnn.typecast(idx, ttnn.float32), (1, 1, S, 1))
                    loc = ttnn.subtract(gid, card_off_f)
                    valid = ttnn.multiply(ttnn.ge(loc, 0.0), ttnn.lt(loc, float(E)))
                    ids = ttnn.multiply(loc, valid)
                    ids = ttnn.to_layout(ttnn.typecast(ttnn.reshape(ids, (1, 1, 1, S)), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
                    rrep = w if T == 1 else ttnn.repeat_interleave(w, k, dim=2)
                    ws = ops.sum_last(ttnn.multiply(ttnn.eq(ar_all, gid), rrep))
                    ws = ttnn.multiply(ws, valid)
                    return w, ids, ws

                def fused():
                    return moe_route.run(lg, bias_rep, card_off, k=k, e_local=E, scale=scale)

                wc, ic, sc = composed()
                wf, i_f, sf = fused()
                r_ = {"rows": T, "off": off}
                wc_h, wf_h = host(wc).float(), host(wf).float()
                r_["w_equal_frac"] = float((wc_h == wf_h).float().mean())
                r_["w_maxdiff"] = float((wc_h - wf_h).abs().max())
                r_["w_support_equal"] = bool(((wc_h != 0) == (wf_h != 0)).all())
                ic_h, if_h = host(ic).to(torch.int64).flatten(), host(i_f).to(torch.int64).flatten()
                r_["ids_equal"] = bool((ic_h == if_h).all())
                sc_h, sf_h = host(sc).float().flatten(), host(sf).float().flatten()
                r_["ws_maxdiff"] = float((sc_h - sf_h).abs().max())
                r_["ws_valid"] = int((sf_h != 0).sum())
                # torch reference (fp64) for both
                s64 = torch.sigmoid(lg_h.double())
                key = s64 + bias_h.double()
                kv, ki = key.topk(k, dim=-1)
                ww = s64 * (key >= kv[..., -1:])
                ww = ww / ww.sum(-1, keepdim=True) * scale
                r_["w_err_fused"] = float((wf_h.double() - ww).abs().max())
                r_["w_err_composed"] = float((wc_h.double() - ww).abs().max())
                r_["ids_vs_torch"] = bool(((ki.flatten() - off).where((ki.flatten() >= off) & (ki.flatten() < off + E), torch.zeros_like(ki.flatten())) == if_h).all())
                if a.time:
                    for nm, fn in (("fused", fused), ("composed", composed)):
                        fn()
                        ttnn.synchronize_device(mesh)
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        for _ in range(a.time):
                            fn()
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        t0 = time.perf_counter()
                        for _ in range(5):
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                        ttnn.synchronize_device(mesh)
                        r_[f"{nm}_us"] = round((time.perf_counter() - t0) / (5 * a.time) * 1e6, 1)
                        ttnn.release_trace(mesh, tid)
                print(json.dumps(r_), flush=True)
                res.append(r_)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
