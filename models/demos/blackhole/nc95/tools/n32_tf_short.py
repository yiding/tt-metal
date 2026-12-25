# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N32 M-dependence fix accuracy check (card): teacher-forced fixed-form prefill of short prompt prefixes, every
position scored against the oracle (final normed hidden, fp32 LM head; n7_tf_prefill's method): KL(oracle || device)
and top-1 agreement per arm, the arms paired with a block bootstrap (n7_tf_prefill.paired), pooled over all
(prompt, length) cases and per length.

Arms: `pin` (tt/mmcfg on: pinned in0_block_w, PV tail) and `np` (NC95_MM_PIN off: the automatic configs). Each case
prefills the first L tokens as one fixed-form pass (the serving plan) and scores positions 0..L-2.
(N33) arms `sel1` / `sel2`: pinned, with dsa.PREFILL_SELECT 1 (dense first segment) / 2 (select for every row);
--full-max N: every sequence at its full length capped at N (instead of --lens); --tokens / --oracle-h: one sequence
from a prompts json with its oracle hidden file (e.g. bench ctx8k + nc95-n5b/ctx8k_h.pt). Scoring in row chunks.

    run_py.sh nc95-n32 n32_tf_short --seqs code vaccine french --lens 151 187 257 --out tfs.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n7_tf_prefill import CORPUS, ORACLE_H, paired
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["code", "vaccine", "french"])
    ap.add_argument("--lens", type=int, nargs="+", default=[151, 187, 257])
    ap.add_argument("--arms", nargs="+", default=["np", "pin"])
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--full-max", type=int, default=0)
    ap.add_argument("--tokens", default=None, help="prompts json [{id, tokens}] instead of the N1 corpus")
    ap.add_argument("--oracle-h", default=None, help="oracle hidden .pt of the (single) --seqs sequence")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    corpus = {c["id"]: c["tokens"] for c in json.load(open(a.tokens or CORPUS))}
    if a.full_max:
        seqs = list(corpus) if a.seqs == ["all"] else a.seqs
        cases = [(s, min(len(corpus[s]), a.full_max)) for s in seqs]
        a.lens = sorted({L for _, L in cases})
    else:
        cases = [(s, L) for s in a.seqs for L in a.lens if L <= len(corpus[s])]
    max_ctx = a.max_ctx or (max(L for _, L in cases) + 1023) // 1024 * 1024
    out = {"args": vars(a), "cases": cases, "max_ctx": max_ctx, "load_start": load_avg(), "res": {}}
    from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

    head = Checkpoint().f32("output.weight")
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt import mmcfg as MMCFG
    from models.demos.blackhole.nc95.tt import model as MODEL
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False)
        st = m.new_state(mtp=False)
        for seq, L in cases:
            toks = corpus[seq][:L]
            h_ref = torch.load(a.oracle_h or f"{ORACLE_H}/{seq}.pt").float()[: L - 1]
            tgt = torch.tensor(toks[1:L])[:, None]
            for arm in a.arms:
                MMCFG.PIN = arm != "np"
                if arm.startswith("sel"):
                    DSA.PREFILL_SELECT = int(arm[3:])
                m.reset_state(st)
                tb = time.time()
                for s0, nr, F in MODEL.plan_prefill(L - 1, a.seg, m.cache_rows()):
                    assert s0 == 0, "short cases are one pass"
                    h = m.forward_x(m.embed(toks[:nr] + [MODEL.PAD_TOKEN] * (F - nr)), st, m.pass_pos(0, nr, F, a.seg))
                    m.masks.clear()
                r = {"form": F, "kl": [], "argmax": [], "ref_argmax": [], "teacher_lp": []}
                for c0 in range(0, L - 1, 512):  # row chunks: bounded host memory at 8k
                    c1 = min(L - 1, c0 + 512)
                    hs = ttnn.slice(h, [0, 0, c0, 0], [1, 1, c1, m.d.dim])
                    lp = m.logits(hs).float().log_softmax(-1)
                    ttnn.deallocate(hs)
                    ref = (h_ref[c0:c1] @ head.t()).log_softmax(-1)
                    r["kl"] += (ref.exp() * (ref - lp)).sum(-1).tolist()
                    r["argmax"] += lp.argmax(-1).tolist()
                    r["ref_argmax"] += ref.argmax(-1).tolist()
                    r["teacher_lp"] += lp.gather(1, tgt[c0:c1])[:, 0].tolist()
                    del lp, ref
                ttnn.deallocate(h)
                r["s"] = round(time.time() - tb, 2)
                r["kl_mean"] = float(torch.tensor(r["kl"]).mean())
                r["top1"] = float((torch.tensor(r["argmax"]) == torch.tensor(r["ref_argmax"])).double().mean())
                out["res"][f"{seq}@{L}/{arm}"] = r
                print(seq, L, arm, "form", F, "kl", r["kl_mean"], "top1", r["top1"], flush=True)
            json.dump(out, open(a.out, "w"))
    finally:
        R.close_mesh(mesh)

    def pool(keys, arm):
        cat = lambda f: torch.tensor(sum((out["res"][f"{k}/{arm}"][f] for k in keys), []))  # noqa: E731
        return cat("kl").double(), cat("argmax") == cat("ref_argmax"), cat("argmax")

    A, B = a.arms[0], a.arms[-1]
    groups = {"all": [f"{s}@{L}" for s, L in cases]}
    for L in a.lens:
        groups[f"L{L}"] = [f"{s}@{L2}" for s, L2 in cases if L2 == L]
    out["paired"] = {}
    for g, keys in groups.items():
        if not keys:
            continue
        x, tx, ax = pool(keys, A)
        y, ty, ay = pool(keys, B)
        out["paired"][g] = {"n": int(x.numel()), "kl_" + A: float(x.mean()), "kl_" + B: float(y.mean()),
                            "top1_" + A: float(tx.double().mean()), "top1_" + B: float(ty.double().mean()),
                            "rows_bitwise_kl": int((x == y).sum()), "argmax_agree": float((ax == ay).double().mean()),
                            **paired(x, y, tx.float(), ty.float(), nb=16)}
        print("paired", g, json.dumps(out["paired"][g]), flush=True)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
