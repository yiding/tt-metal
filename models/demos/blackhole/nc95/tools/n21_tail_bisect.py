# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N21: which program of the <= 16-row indexed MoE chain goes wrong at 9..16 rows (run with NC95_XBANKED=0). Prefix +
tail forwards of N1 corpus cuts (as tools/n16_tail_tf); every MoE call with 9..16 rows is checked on its own inputs:
  route:   route_slots (fused moe_route) dense weights vs route() (composed: sigmoid, topk, mask, renorm)
  experts: experts_slots (the small composed chain) vs experts_idx on 8-row pieces (the same interleaved weights)
  norm:    the latent resid.norm (fused) vs the composed bf16(rms(bf16(acc)) * w)
Per call: max |a - b| / max |b| (chip 0). Writes the per-call table.

    NC95_XBANKED=0 .../hwguard.sh 1800 python models/demos/blackhole/nc95/tools/n21_tail_bisect.py --out x.json
"""

import argparse
import json
import os

import torch

from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cuts", nargs="*", default=["merge_code:32:12", "merge_code:64:9", "merge_code:32:16"],
                    help="id:prefix:tail")
    ap.add_argument("--max-ctx", type=int, default=4096)
    a = ap.parse_args()
    assert os.environ.get("NC95_XBANKED") == "0"
    corpus = {c["id"]: c for c in json.load(open(CORPUS))}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.fused import experts_idx, resid
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def h0(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    def rel(x, y):
        x, y = x.reshape(-1), y.reshape(-1)
        return float((x - y).abs().nan_to_num(1e30).max() / max(float(y.abs().max()), 1e-30))

    rec, cur = [], {}
    o_rs, o_es, o_tail = M.MoELayer.route_slots, M.MoELayer.experts_slots, M.MoELayer._tail

    def route_slots(self, xs, dense=True):  # dense weights always (compared below)
        out = o_rs(self, xs)
        T = int(tuple(xs.shape)[-2])
        if 9 <= T <= 16:
            wc, idx = self.route(xs, want_idx=True)
            cur["route"] = rel(h0(out[0]), h0(wc))
            cur["T"] = T
        return out

    def experts_slots(self, lat, ids, w):
        out = o_es(self, lat, ids, w)
        c = int(tuple(lat.shape)[-2])
        if 9 <= c <= 16:
            k, L = self.k, self.d.latent
            ps = []
            for r0 in range(0, c, 8):
                r1 = min(c, r0 + 8)
                ps.append(h0(experts_idx.run(ttnn.slice(lat, [0, 0, r0, 0], [1, 1, r1, L]),
                                             ttnn.slice(ids, [0, 0, 0, r0 * k], [1, 1, 1, r1 * k]),
                                             ttnn.slice(w, [0, 0, r0 * k, 0], [1, 1, r1 * k, 1]),
                                             self.w1, self.w2, k, self.d.relu2_clamp)).reshape(-1, L))
            pc = torch.cat(ps)
            oc = h0(out).reshape(c, L)
            cur["experts"] = rel(oc, pc)
            cur["experts_rows"] = [round(rel(oc[t], pc[t]), 5) for t in range(c)]
            cur["experts_nonfinite"] = int((~torch.isfinite(oc)).sum())
        return out

    def _tail(self, acc, xf, routing, return_routing, parts=False):
        T = int(tuple(acc.shape)[-2])
        if 9 <= T <= 16 and "T" in cur:
            ops = self.ops
            x = acc if int(tuple(acc.shape)[0]) == 1 else None
            if x is not None:
                f = h0(resid.norm(x, self.lnorm_rep))
                cmp = h0(ops.bf16(ops.rms(ops.f32(ops.bf16(x)), self.lnorm)))
                cur["norm"] = rel(f, cmp)
            rec.append(dict(cur))
            cur.clear()
        return o_tail(self, acc, xf, routing, return_routing, parts)

    M.MoELayer.route_slots, M.MoELayer.experts_slots, M.MoELayer._tail = route_slots, experts_slots, _tail
    out = {"cuts": {}}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        for spec in a.cuts:
            cid, pre, r = spec.split(":")
            pre, r = int(pre), int(r)
            toks = corpus[cid]["tokens"]
            st = m.new_state(mtp=False)
            if pre:
                ttnn.deallocate(m.forward(toks[:pre], st))
            rec.clear()
            h = m.forward(toks[pre:pre + r], st)
            ttnn.deallocate(h)
            out["cuts"][spec] = list(rec)
            for i, x in enumerate(rec):
                print(spec, i, {k: v for k, v in x.items() if k != "experts_rows"}, flush=True)
            del st
    finally:
        R.close_mesh(mesh)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
