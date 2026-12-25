# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6b: is a 1-row decode step bitwise the same as row 0 of a 4-row verify step at the same position?

Prefill P tokens of a prompt, run one eager 1-row step at P (token t), keep the per-layer mixer outputs and the final
hidden; reset, prefill again, run one eager 4-row step at P (tokens t, then three teacher tokens), compare row 0.
Arms toggle NC95_DSA_SELECT / NC95_GDP_FUSED in-process. Per DSA layer also compares the selected index sets.

    run_py.sh n6b_rows_check --prompts long_prompts.json --id docqa_8k --out rows.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--id", default="docqa_8k")
    ap.add_argument("--P", type=int, nargs="+", default=[0])
    ap.add_argument("--arms", nargs="+", default=["default", "select0"])
    ap.add_argument("--drafts", type=int, nargs="*", default=None, help="4-row step rows 1..3 = these tokens (rejected drafts) instead of the teacher's")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(a.prompts)) if c["id"] == a.id)["tokens"]
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
    from models.demos.blackhole.nc95.tt.model import NC95Device

    out = {"args": vars(a), "load_start": load_avg(), "res": []}
    cap = {"idx": []}
    orig_topk = DS.topk

    def topk_hook(scores, bound):
        i = orig_topk(scores, bound)
        cap["idx"].append(R.card_tensors(i)[0].to(torch.int64).reshape(-1, DS.TOPK)[0].clone())
        return i

    DS.topk = topk_hook
    try:
        m = NC95Device(mesh, max_ctx=(len(toks) + 1024 + 1023) // 1024 * 1024, load_mtp=False)
        st = m.new_state(mtp=False)
        for bi, L in m.layers.items():
            if L["kind"] == "gdp":
                L["mixer"].alloc_verify(st["layers"][bi], 4)
        from models.demos.blackhole.nc95.tt.dsa import DSALayer
        smax = DSALayer.smax(next(st["layers"][bi] for bi, L in m.layers.items() if L["kind"] == "dsa"))
        key_ar = m.key_arange(smax)
        inps = {r: StepInputs(m, r) for r in (1, 4)}
        for P in [p or len(toks) - 4 for p in a.P]:
            for arm in a.arms:
                DSA.SELECT = arm not in ("select0", "n4")
                for L in m.layers.values():
                    if L["kind"] == "gdp":
                        L["mixer"].fused = arm not in ("gdp0", "n4")
                res = {}
                for rows in (1, 4):
                    m.reset_state(st)
                    m.prefill(toks[:P], st)
                    cap["idx"] = []
                    tr = {}
                    inp = inps[rows]
                    rt = toks[P:P + rows] if rows == 1 or not a.drafts else [toks[P]] + a.drafts
                    inp.set(m.emb[torch.tensor(rt)].float(), P)
                    h = m.forward_x(inp.x, st, inp.devpos(key_ar, bucket(P + rows, smax)), trace=tr)
                    hs = R.card_tensors(h)[0].float().reshape(rows, -1)
                    if rows == 1:  # three more 1-row steps at P+1..P+3 (the verify's rows 1..3)
                        hl = [hs[0]]
                        for j in range(1, 4):
                            inp.set(m.emb[torch.tensor(toks[P + j:P + j + 1])].float(), P + j)
                            hj = m.forward_x(inp.x, st, inp.devpos(key_ar, bucket(P + j + 1, smax)))
                            hl.append(R.card_tensors(hj)[0].float().reshape(1, -1)[0])
                            ttnn.deallocate(hj)
                        rows_h = torch.stack(hl)
                    else:
                        rows_h = hs
                    res[rows] = {"rows_h": rows_h, "h": hs[0], "top": int(m.logits(h)[0].argmax()),
                                 "mix": {k: R.card_tensors(v)[0].float().reshape(-1, R.card_tensors(v)[0].shape[-1])[0]
                                         for k, v in tr.items()},
                                 "idx": [set(x.tolist()) for x in cap["idx"]], "seq": list(cap["idx"])}
                a1, a4 = res[1], res[4]
                first = next((k for k in sorted(a1["mix"], key=lambda t: (t[0], t[1] != "mixer")) if not torch.equal(a1["mix"][k], a4["mix"][k])), None)
                r = {"P": P, "arm": arm, "h_equal": bool(torch.equal(a1["h"], a4["h"])),
                     "h_maxdiff": float((a1["h"] - a4["h"]).abs().max()),
                     "first_diff_site": str(first),
                     "idx_diff": [2048 - len(x & y) for x, y in zip(a1["idx"], a4["idx"])],
                     "idx_order_eq": [bool(torch.equal(x, y)) for x, y in zip(a1["seq"], a4["seq"])],
                     "argmax_equal": a1["top"] == a4["top"],
                     "rows_equal": [bool(torch.equal(a1["rows_h"][j], a4["rows_h"][j])) for j in range(4)],
                     "rows_maxdiff": [float((a1["rows_h"][j] - a4["rows_h"][j]).abs().max()) for j in range(4)]}
                out["res"].append(r)
                print(json.dumps(r), flush=True)
                json.dump(out, open(a.out, "w"))
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
