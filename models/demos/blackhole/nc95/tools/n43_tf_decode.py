# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N43 accuracy gate: teacher-forced decode with the DSA attention arms `attn0` (the composed chain,
NC95_DSA_FUSED_ATTN=0) and `attn1` (tt/fused/sparse_attend). Adapted from tools/n5a_tf_decode.py (same stepping:
prefill tokens[:start] once per arm, then eager device-position steps of `rows` teacher tokens = the decode /
verify programs; same scoring and block bootstrap).

With an oracle hidden (--oracle-h, e.g. the ctx8k one): KL(oracle || arm) and top-1 per arm, paired KL ratio
attn1 / attn0 with a 95% block-bootstrap CI, top-1 difference. Without one (32k / 262k depth: no oracle exists), the
attn0 arm's logits are the reference: KL(attn0 || attn1) per position, argmax agreement, and the teacher log-prob of
each arm (the oracle-free quality measure), paired difference with CI.

Tokens: --tokens json [{id, tokens}] + --seq id (default the N1 corpus).

    run_py.sh n43_tf_decode --tokens bench_prompts.json --seq ctx8k --oracle-h ctx8k_h.pt --start 6144 --rows 1 --out x.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def block_ci(x, y, nb=64, reps=2000):
    """95% block-bootstrap CI of sum(y) / sum(x) and of mean(y - x) (paired by position)."""
    blocks = (x.numel() + nb - 1) // nb
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, blocks, (reps, blocks), generator=g)
    bx = torch.stack([x[i * nb:(i + 1) * nb].sum() for i in range(blocks)])
    by = torch.stack([y[i * nb:(i + 1) * nb].sum() for i in range(blocks)])
    q = lambda t: [float(t.quantile(0.025)), float(t.quantile(0.975))]  # noqa: E731
    return q(by[idx].sum(1) / bx[idx].sum(1)), q((by[idx].sum(1) - bx[idx].sum(1)) / x.numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="long")
    ap.add_argument("--tokens", default=None)
    ap.add_argument("--oracle-h", default=None)
    ap.add_argument("--start", type=int, default=2048)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--arms", nargs="+", default=["attn0", "attn1"])
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.arms[0] == "attn0" or a.oracle_h, "without an oracle the first arm (the reference) must be attn0"
    torch.set_num_threads(a.threads)
    toks = next(c for c in json.load(open(a.tokens or CORPUS)) if c["id"] == a.seq)["tokens"]
    n = len(toks) if not a.stop else min(len(toks), a.stop)
    h_ref = torch.load(a.oracle_h).float() if a.oracle_h else None
    assert h_ref is None or h_ref.shape[0] >= n, (h_ref.shape, n)
    from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

    head = Checkpoint().f32("output.weight") if h_ref is not None else None
    max_ctx = a.max_ctx or (n + 1023) // 1024 * 1024
    out = {"args": vars(a), "n": n, "max_ctx": max_ctx, "load_start": load_avg(), "arms": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.model import NC95Device

    ref_lp = {}  # no oracle: attn0's log-probs per step start
    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False)
        inp = StepInputs(m, a.rows)
        for arm in a.arms:
            D.FUSED_ATTN = arm == "attn1"
            st = None
            st = m.new_state(mtp=False)
            if a.rows > 1:
                for bi, L in m.layers.items():
                    if L["kind"] == "gdp":
                        L["mixer"].alloc_verify(st["layers"][bi], a.rows)
            from models.demos.blackhole.nc95.tt.dsa import DSALayer
            smax = DSALayer.smax(next(st["layers"][bi] for bi, L in m.layers.items() if L["kind"] == "dsa"))
            key_ar = m.key_arange(smax)
            tb = time.time()
            m.prefill(toks[: a.start], st)
            res = {"pos": [], "kl": [], "argmax": [], "ref_argmax": [], "teacher_lp": []}
            t1 = time.time()
            for p in range(a.start, n - a.rows, a.rows):
                inp.set(m.emb[torch.tensor(toks[p: p + a.rows])].float(), p)
                h = m.forward_x(inp.x, st, inp.devpos(key_ar, Sp := bucket(p + a.rows, smax)))
                lp = m.logits(h).float().log_softmax(-1)
                ttnn.deallocate(h)
                if arm == a.arms[0] == "attn0":
                    ref_lp[p] = lp
                elif p in ref_lp:  # the direct KL(attn0 || this arm)
                    r0 = ref_lp[p]
                    res.setdefault("kl_vs_attn0", []).extend((r0.exp() * (r0 - lp)).sum(-1).tolist())
                if h_ref is not None:
                    ref = (h_ref[p: p + a.rows] @ head.t()).log_softmax(-1)
                else:
                    ref = ref_lp[p]
                tgt = torch.tensor(toks[p + 1: p + 1 + a.rows])[:, None]
                res["pos"] += list(range(p, p + a.rows))
                res["kl"] += (ref.exp() * (ref - lp)).sum(-1).tolist()
                res["argmax"] += lp.argmax(-1).tolist()
                res["ref_argmax"] += ref.argmax(-1).tolist()
                res["teacher_lp"] += lp.gather(1, tgt)[:, 0].tolist()
                if (p - a.start) % (64 * a.rows) == 0:
                    print(arm, p, Sp, f"kl {float(torch.tensor(res['kl']).mean()):.5f}", f"{time.time() - t1:.0f}s", flush=True)
            top1 = (torch.tensor(res["argmax"]) == torch.tensor(res["ref_argmax"])).float()
            res.update({"kl_mean": float(torch.tensor(res["kl"]).mean()), "top1": float(top1.mean()),
                        "teacher_lp_mean": float(torch.tensor(res["teacher_lp"]).mean()), "prefill_s": t1 - tb,
                        "decode_s": time.time() - t1, "load_end": load_avg()})
            out["arms"][arm] = res
            print(arm, "kl", res["kl_mean"], "top1", res["top1"], "teacher_lp", res["teacher_lp_mean"], flush=True)
            json.dump(out, open(a.out, "w"))
            del st
    finally:
        R.close_mesh(mesh)
    if len(out["arms"]) == 2:
        A0, A1 = (out["arms"][k] for k in a.arms)
        t0, t1 = (torch.tensor(r["teacher_lp"], dtype=torch.float64) for r in (A0, A1))
        _, lp_ci = block_ci(t0, t1)
        pr = {"teacher_lp_" + a.arms[0]: float(t0.mean()), "teacher_lp_" + a.arms[1]: float(t1.mean()),
              "teacher_lp_diff": float((t1 - t0).mean()), "teacher_lp_diff_ci95": lp_ci,
              "argmax_agree": float((torch.tensor(A0["argmax"]) == torch.tensor(A1["argmax"])).double().mean())}
        if h_ref is not None:
            x, y = (torch.tensor(r["kl"], dtype=torch.float64) for r in (A0, A1))
            tx, ty = ((torch.tensor(r["argmax"]) == torch.tensor(r["ref_argmax"])).double() for r in (A0, A1))
            ratio_ci, _ = block_ci(x, y)
            _, top1_ci = block_ci(tx, ty)
            pr.update({"kl_" + a.arms[0]: float(x.mean()), "kl_" + a.arms[1]: float(y.mean()),
                       "kl_ratio": float(y.sum() / x.sum()), "kl_ratio_ci95": ratio_ci,
                       "top1_" + a.arms[0]: float(tx.mean()), "top1_" + a.arms[1]: float(ty.mean()),
                       "top1_diff": float((ty - tx).mean()), "top1_diff_ci95": top1_ci})
        if "kl_vs_attn0" in A1:
            pr["kl_attn0_attn1_mean"] = float(torch.tensor(A1["kl_vs_attn0"]).mean())
        out["paired"] = pr
        print("paired", json.dumps(pr), flush=True)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
