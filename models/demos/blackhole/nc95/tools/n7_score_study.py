# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 selection-precision study (simulator): indexer_score_dsa (the indexer LLK: bf16 DEST half-sync, bf16 weights)
on the oracle's real indexer inputs (N5b capture `cpu_idx_long.pt`: `long`, last rows, all 8 DSA layers) vs the fp32
score. Reports per layer how many of the 2048 selected keys differ from the exact fp32 top-2048, next to the N5b rule
(top-2048 of the fp32 score rounded to bf16).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n7_score_study.py \
        --cap /data/q38fn-ws/validation/nc95-n5b/cpu_idx_long.pt --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def sets_topk(s, k):
    """per row: the index set of the k largest finite values (all finite if fewer); ties by torch order."""
    out = []
    for r in s:
        n = int(torch.isfinite(r).sum())
        out.append(set(torch.topk(r, min(k, n)).indices.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", default="/data/q38fn-ws/validation/nc95-n5b/cpu_idx_long.pt")
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cap = torch.load(a.cap)
    mesh = R.open_mesh(1)
    import ttnn

    ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                fp32_dest_acc_en=False, packer_l1_acc=False)
    res = []
    try:
        for li, L in enumerate(cap["layers"]):
            if a.layers and li not in a.layers:
                continue
            pos = L["pos"]
            r0 = next(i for i, p in enumerate(pos.tolist()) if p % 32 == 0)  # tile-aligned chunk start
            qi, wts = L["qi"][r0:].float(), L["wts"][r0:].float()
            qi, wts = qi.reshape(qi.shape[0], 512), wts.reshape(wts.shape[0], 4)
            n = qi.shape[0]
            p0 = int(pos[r0])
            ik = L["ik"].float()
            S = ik.shape[0]
            W = (S + 31) // 32 * 32
            ikp = torch.zeros(W, 128)
            ikp[:S] = ik
            npad = (n + 31) // 32 * 32
            qip = torch.zeros(npad, 512)
            qip[:n] = qi
            wp = torch.zeros(npad, 4)
            wp[:n] = wts
            up = lambda x, dt=ttnn.bfloat16: R.upload(mesh, x, dtype=dt)  # noqa: E731
            qd = up(qip.view(1, npad, 4, 128).permute(0, 2, 1, 3).contiguous())
            sc = ttnn.experimental.indexer_score_dsa(qd, up(ikp.view(1, 1, W, 128)), up(wp.view(1, 1, npad, 4)),
                                                     chunk_start_idx=p0, compute_kernel_config=ck, seq_shard_axes=[0])
            dev = R.to_host(sc, mesh).view(npad, W)[:n, :S]
            # fp32 exact on the bf16-rounded inputs the device sees (qi / ik bf16 as the caches; weights fp32)
            qb, ikb = qi.bfloat16().float(), ik.bfloat16().float()
            raw = torch.einsum("rhd,sd->rhs", qb.view(n, 4, 128), ikb)
            f32 = (raw.relu() * wts.view(n, 4, 1)).sum(1)
            kp = torch.arange(S).view(1, S)
            causal = kp <= torch.arange(p0, p0 + n).view(n, 1)
            f32 = torch.where(causal, f32, torch.tensor(float("-inf")))
            ex = sets_topk(f32.double(), a.topk)
            n5b = sets_topk(f32.bfloat16().float(), a.topk)
            dv = sets_topk(dev, a.topk)
            fin = causal
            rel = ((dev[fin] - f32[fin]).abs() / f32[fin].abs().clamp_min(1e-6))
            r = {"layer": li, "rows": n, "p0": p0, "keys": S,
                 "dev_vs_exact_mean": sum(len(x & y) for x, y in zip(dv, ex)) / n,
                 "dev_vs_exact_min": min(len(x & y) for x, y in zip(dv, ex)),
                 "n5b_vs_exact_mean": sum(len(x & y) for x, y in zip(n5b, ex)) / n,
                 "n5b_vs_exact_min": min(len(x & y) for x, y in zip(n5b, ex)),
                 "dev_vs_n5b_mean": sum(len(x & y) for x, y in zip(dv, n5b)) / n,
                 "causal_ok": bool(torch.isinf(dev[~causal]).all() and torch.isfinite(dev[causal]).all()),
                 "score_rel_median": rel.median().item(), "score_rel_p99": rel.quantile(0.99).item(),
                 "score_maxabs": (dev[fin] - f32[fin]).abs().max().item(), "score_absmax": f32[fin].abs().max().item()}
            print(json.dumps(r), flush=True)
            res.append(r)
    finally:
        json.dump({"args": vars(a), "results": res}, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
