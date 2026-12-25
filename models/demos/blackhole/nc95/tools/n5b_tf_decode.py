# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5b accuracy gate: teacher-forced *decode* (the decode / verify DSA path; prefill TF never reaches it).

Prefill tokens[:start] once per arm, then step through tokens[start:] in device-position steps of `rows` teacher
tokens (eager: the same programs as the traced decode / verify; rows 4 = the verify form with all drafts accepted),
and score every stepped position online against the oracle (final normed hidden from the N1 corpus oracle_h or
tools/n5b_oracle_h.py, fp32 LM head): KL(oracle || device) over the full vocabulary, top-1 agreement with the
oracle's argmax, teacher log-prob. Arms: `composed` (NC95_DSA_SELECT off: the N4 sort path), `select` (N5b) and
the diagnostic `exactsel` (the N5b gather + attention on the exact fp64 top-2048 of the device's own indexer inputs,
computed on the host: separates the selection change from the attention-form change).

    run_py.sh n5b_tf_decode --seq long --start 2048 --rows 1 --out tfd_long_r1.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
ORACLE_H = "/data/q38fn-ws/validation/nc95-n0/n1/oracle_h"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="long")
    ap.add_argument("--tokens", default=None, help="json [{id, tokens}] instead of the corpus")
    ap.add_argument("--oracle-h", default=None, help="oracle hidden .pt (default: the N1 corpus oracle_h/<seq>.pt)")
    ap.add_argument("--start", type=int, default=2048)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--arms", nargs="+", default=["composed", "select"])
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    toks = next(c for c in json.load(open(a.tokens or CORPUS)) if c["id"] == a.seq)["tokens"]
    n = len(toks) if not a.stop else min(len(toks), a.stop)
    h_ref = torch.load(a.oracle_h or f"{ORACLE_H}/{a.seq}.pt").float()
    assert h_ref.shape[0] >= n, (h_ref.shape, n)
    from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

    head = Checkpoint().f32("output.weight")
    max_ctx = a.max_ctx or (n + 1023) // 1024 * 1024
    out = {"args": vars(a), "n": n, "max_ctx": max_ctx, "load_start": load_avg(), "arms": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False)
        st = m.new_state(mtp=False)
        if a.rows > 1:
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    L["mixer"].alloc_verify(st["layers"][bi], a.rows)
        from models.demos.blackhole.nc95.tt.dsa import DSALayer
        smax = DSALayer.smax(next(st["layers"][bi] for bi, L in m.layers.items() if L["kind"] == "dsa"))
        inp = StepInputs(m, a.rows)
        key_ar = m.key_arange(smax)
        from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

        orig_topk, orig_sel = DS.topk, DSA.DSALayer.attend_selected

        def exact_sel(self, q, qi, wts, st, dp):
            c, Sp = int(tuple(q.shape)[-2]), dp.Sp
            host = lambda t: R.card_tensors(t)[0].float()  # noqa: E731
            pos = host(dp.pos_f).reshape(-1)[:c].long()
            qh = host(self.ops.bf16(qi)).reshape(c, self.ih, self.ihd).double()
            wh = host(self.ops.f32(wts)).reshape(c, -1)[:, : self.ih].double()
            ik = host(st["ik"]).reshape(-1, self.ihd)[:Sp].double()
            ex = (torch.relu(torch.einsum("chd,sd->chs", qh, ik)) * wh[:, :, None]).sum(1)
            idx = torch.full((c, self.topk), 0xFFFFFFFF, dtype=torch.int64)
            for r in range(c):
                n = int(pos[r]) + 1
                order = torch.sort(ex[r, :n], descending=True, stable=True).indices[: self.topk]
                idx[r, : order.numel()] = order
            ti = ttnn.from_torch(idx.view(1, 1, c, self.topk), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            DS.topk = lambda scores, bound: ti  # noqa: E731
            try:
                return orig_sel(self, q, qi, wts, st, dp)
            finally:
                DS.topk = orig_topk

        for arm in a.arms:
            DSA.SELECT = arm in ("select", "exactsel")
            DSA.DSALayer.attend_selected = exact_sel if arm == "exactsel" else orig_sel
            m.reset_state(st)
            tb = time.time()
            m.prefill(toks[: a.start], st)
            res = {"pos": [], "kl": [], "top1": [], "argmax": [], "ref_argmax": [], "teacher_lp": [], "ref_teacher_lp": []}
            t1 = time.time()
            for p in range(a.start, n - a.rows, a.rows):
                rows = toks[p : p + a.rows]
                inp.set(m.emb[torch.tensor(rows)].float(), p)
                Sp = bucket(p + a.rows, smax)
                h = m.forward_x(inp.x, st, inp.devpos(key_ar, Sp))
                lg = m.logits(h).float()  # [rows, V]
                lp = lg.log_softmax(-1)
                ref = (h_ref[p : p + a.rows] @ head.t()).log_softmax(-1)
                tgt = torch.tensor(toks[p + 1 : p + 1 + a.rows])[:, None]
                res["pos"] += list(range(p, p + a.rows))
                res["kl"] += (ref.exp() * (ref - lp)).sum(-1).tolist()
                res["argmax"] += lp.argmax(-1).tolist()
                res["ref_argmax"] += ref.argmax(-1).tolist()
                res["teacher_lp"] += lp.gather(1, tgt)[:, 0].tolist()
                res["ref_teacher_lp"] += ref.gather(1, tgt)[:, 0].tolist()
                ttnn.deallocate(h)
                if (p - a.start) % (64 * a.rows) == 0:
                    k = torch.tensor(res["kl"])
                    print(arm, p, f"kl {float(k.mean()):.5f}", f"{time.time() - t1:.0f}s", flush=True)
            k = torch.tensor(res["kl"])
            top1 = (torch.tensor(res["argmax"]) == torch.tensor(res["ref_argmax"])).float()
            res.update({"kl_mean": float(k.mean()), "top1": float(top1.mean()), "prefill_s": t1 - tb,
                        "decode_s": time.time() - t1, "load_end": load_avg()})
            out["arms"][arm] = res
            print(arm, "kl", res["kl_mean"], "top1", res["top1"], flush=True)
            json.dump(out, open(a.out, "w"))
    finally:
        R.close_mesh(mesh)
    if len(out["arms"]) == 2:
        x, y = (torch.tensor(out["arms"][k]["kl"], dtype=torch.float64) for k in a.arms)
        tx, ty = (torch.tensor(out["arms"][k]["argmax"]) == torch.tensor(out["arms"][k]["ref_argmax"]) for k in a.arms)
        nb = 64  # block bootstrap over runs of 64 consecutive positions
        blocks = (x.numel() + nb - 1) // nb
        g = torch.Generator().manual_seed(0)
        idx = torch.randint(0, blocks, (2000, blocks), generator=g)
        bx = torch.stack([x[i * nb:(i + 1) * nb].sum() for i in range(blocks)])
        by = torch.stack([y[i * nb:(i + 1) * nb].sum() for i in range(blocks)])
        btx = torch.stack([tx[i * nb:(i + 1) * nb].double().sum() for i in range(blocks)])
        bty = torch.stack([ty[i * nb:(i + 1) * nb].double().sum() for i in range(blocks)])
        ratio = by[idx].sum(1) / bx[idx].sum(1)
        diff = (bty[idx].sum(1) - btx[idx].sum(1)) / x.numel()
        q = lambda t: [float(t.quantile(0.025)), float(t.quantile(0.975))]  # noqa: E731
        out["paired"] = {"kl_" + a.arms[0]: float(x.mean()), "kl_" + a.arms[1]: float(y.mean()),
                         "kl_ratio": float(y.sum() / x.sum()), "kl_ratio_ci95": q(ratio),
                         "top1_" + a.arms[0]: float(tx.double().mean()), "top1_" + a.arms[1]: float(ty.double().mean()),
                         "top1_diff": float((ty.double().sum() - tx.double().sum()) / x.numel()), "top1_diff_ci95": q(diff),
                         "argmax_agree": float((torch.tensor(out["arms"][a.arms[0]]["argmax"]) == torch.tensor(out["arms"][a.arms[1]]["argmax"])).double().mean())}
        print("paired", json.dumps(out["paired"]), flush=True)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
