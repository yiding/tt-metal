# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 accuracy check: teacher-forced *prefill* of a long sequence, scored on the positions past `--start` against the
oracle (final normed hidden, fp32 LM head): KL(oracle || device), top-1 agreement, paired between arms with a block
bootstrap (64-position blocks). The N1-corpus gate only reaches the DSA prefill select path on `long` past 2048; this
scores many more selected rows (ctx8k: 6144..8175, every row has > 2048 causal keys).

Arms set module switches before each full prefill: `composed` (NC95_DSA_PREFILL_SELECT 0: masked-dense chunks + sort),
`select` (N7 prefill select, sparse_sdpa), `gather` (N7 selection + the decode-form gather / fp32 attention).
With three arms, every arm is paired against the first.

    run_py.sh n7_tf_prefill --seq ctx8k --tokens .../nc95-n4/bench_prompts.json --oracle-h .../nc95-n5b/ctx8k_h.pt \
        --start 6144 --out tfp_8k.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
ORACLE_H = "/data/q38fn-ws/validation/nc95-n0/n1/oracle_h"


ARMS = {"composed": 0, "select": 1, "gather": 3}  # NC95_DSA_PREFILL_SELECT per arm; suffixes _mg: fused moe_grouped, _gp: fused GDP prefill, _rp: fused resid prefill rows, _p2: GDP pre rows v2, _sp: moe_grouped split jobs, _h3: moe_grouped HiFi3, _s<N>: prefill segment rows (N26), _fx: N32 fixed row forms (pad rows, PrefillPos; real rows scored)


def paired(x, y, tx, ty, nb=64, iters=2000):
    blocks = (x.numel() + nb - 1) // nb
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, blocks, (iters, blocks), generator=g)
    bs = lambda t: torch.stack([t[i * nb:(i + 1) * nb].double().sum() for i in range(blocks)])  # noqa: E731
    bx, by, btx, bty = bs(x), bs(y), bs(tx), bs(ty)
    ratio = by[idx].sum(1) / bx[idx].sum(1)
    diff = (bty[idx].sum(1) - btx[idx].sum(1)) / x.numel()
    q = lambda t: [float(t.quantile(0.025)), float(t.quantile(0.975))]  # noqa: E731
    return {"kl_ratio": float(y.sum() / x.sum()), "kl_ratio_ci95": q(ratio),
            "top1_diff": float((ty.double().sum() - tx.double().sum()) / x.numel()), "top1_diff_ci95": q(diff)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="long")
    ap.add_argument("--tokens", default=None, help="json [{id, tokens}] instead of the corpus")
    ap.add_argument("--oracle-h", default=None)
    ap.add_argument("--start", type=int, default=2048)
    ap.add_argument("--seg", type=int, default=2048)
    ap.add_argument("--arms", nargs="+", default=["composed", "select"])
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    toks = next(c for c in json.load(open(a.tokens or CORPUS)) if c["id"] == a.seq)["tokens"]
    n = len(toks)
    h_ref = torch.load(a.oracle_h or f"{ORACLE_H}/{a.seq}.pt").float()
    assert h_ref.shape[0] >= n - 1, (h_ref.shape, n)
    from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

    head = Checkpoint().f32("output.weight")
    max_ctx = a.max_ctx or (n + 1023) // 1024 * 1024
    out = {"args": vars(a), "n": n, "max_ctx": max_ctx, "load_start": load_avg(), "arms": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt import gdp as GDP
    from models.demos.blackhole.nc95.tt import model as MODEL
    from models.demos.blackhole.nc95.tt.fused import gdp_prefill as GDPF
    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MGF
    from models.demos.blackhole.nc95.tt import moe as MOE
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False)
        st = m.new_state(mtp=False)
        for arm in a.arms:
            base, *sfx = arm.split("_")
            DSA.PREFILL_SELECT = ARMS[base]
            MOE.FUSED_GROUPED = "mg" in sfx
            GDP.PREFILL_FUSED = "gp" in sfx
            MODEL.RESID_PREFILL = "rp" in sfx
            GDPF.PRE_V2 = "p2" in sfx
            MGF.SPLIT = "sp" in sfx
            MGF.FIDELITY = ttnn.MathFidelity.HiFi3 if "h3" in sfx else ttnn.MathFidelity.HiFi4
            seg = next((int(x[1:]) for x in sfx if x[:1] == "s" and x[1:].isdigit()), a.seg)  # N26: _s<rows>
            m.reset_state(st)
            res = {"seg": seg, "pos": [], "kl": [], "argmax": [], "ref_argmax": [], "teacher_lp": []}
            tb = time.time()
            fixed = "fx" in sfx
            passes = MODEL.plan_prefill(n - 1, seg, m.cache_rows()) if fixed else \
                [(s0, min(n - 1, s0 + seg) - s0, None) for s0 in range(0, n - 1, seg)]
            res["passes"] = [list(p) for p in passes]
            for s0, nr, F in passes:
                s1 = s0 + nr  # positions s0..s1-1 predict tokens s0+1..s1
                if fixed:  # N32: the serving prefill pass (form F, pad rows past nr)
                    h = m.forward_x(m.embed(toks[s0:s1] + [MODEL.PAD_TOKEN] * (F - nr)), st, m.pass_pos(s0, nr, F, seg))
                    st["pos"] = s1
                    m.masks.clear()
                else:
                    h = m.forward(toks[s0:s1], st)
                p0 = max(s0, a.start)
                if p0 < s1:
                    hs = ttnn.slice(h, [0, 0, p0 - s0, 0], [1, 1, s1 - s0, m.d.dim])
                    lg = m.logits(hs).float()
                    ttnn.deallocate(hs)
                    for c0 in range(0, s1 - p0, 256):
                        c1 = min(s1 - p0, c0 + 256)
                        lp = lg[c0:c1].log_softmax(-1)
                        ref = (h_ref[p0 + c0 : p0 + c1] @ head.t()).log_softmax(-1)
                        tgt = torch.tensor(toks[p0 + c0 + 1 : p0 + c1 + 1])[:, None]
                        res["pos"] += list(range(p0 + c0, p0 + c1))
                        res["kl"] += (ref.exp() * (ref - lp)).sum(-1).tolist()
                        res["argmax"] += lp.argmax(-1).tolist()
                        res["ref_argmax"] += ref.argmax(-1).tolist()
                        res["teacher_lp"] += lp.gather(1, tgt)[:, 0].tolist()
                ttnn.deallocate(h)
            k = torch.tensor(res["kl"])
            top1 = (torch.tensor(res["argmax"]) == torch.tensor(res["ref_argmax"])).float()
            res.update({"kl_mean": float(k.mean()), "top1": float(top1.mean()), "s": time.time() - tb, "load_end": load_avg()})
            out["arms"][arm] = res
            print(arm, "kl", res["kl_mean"], "top1", res["top1"], f"{res['s']:.0f}s", flush=True)
            json.dump(out, open(a.out, "w"))
    finally:
        R.close_mesh(mesh)
    for other in a.arms[1:]:
        if other not in out["arms"] or a.arms[0] not in out["arms"]:
            continue
        A, B = out["arms"][a.arms[0]], out["arms"][other]
        x, y = torch.tensor(A["kl"], dtype=torch.float64), torch.tensor(B["kl"], dtype=torch.float64)
        tx = torch.tensor(A["argmax"]) == torch.tensor(A["ref_argmax"])
        ty = torch.tensor(B["argmax"]) == torch.tensor(B["ref_argmax"])
        out.setdefault("paired", {})[other] = {
                         "kl_" + a.arms[0]: float(x.mean()), "kl_" + other: float(y.mean()),
                         "top1_" + a.arms[0]: float(tx.double().mean()), "top1_" + other: float(ty.double().mean()),
                         **paired(x, y, tx, ty),
                         "argmax_agree": float((torch.tensor(A["argmax"]) == torch.tensor(B["argmax"])).double().mean())}
        print("paired", other, json.dumps(out["paired"][other]), flush=True)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
