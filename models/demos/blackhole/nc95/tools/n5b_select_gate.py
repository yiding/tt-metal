# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5b selection gate: on the device's own indexer inputs during real decode / verify steps, compare the key sets
chosen by
- `select`: the N5b path (dsa_select.score -> topk_large_indices; the indices the gather uses),
- `composed`: the N4 path (fp32 composed indexer chain on the device; keep keys >= the 2048th largest, as ttnn.sort
  + ge does),
- `exact`: fp64 CPU math on the same device inputs (qi, wts, IK read back), top-2048 (lowest index among exact ties).

Prefill a prompt prefix of P tokens (`--ctx id:P`), then eager steps of `rows` teacher tokens; every DSA layer of
every checked step is hooked. Per (ctx, rows, step, layer, row): set sizes and overlaps.

    run_py.sh n5b_select_gate --ctx long:4000 ctx8k:8160 ctx32k:32736 --rows 1 4 --steps 3 --out sel.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

SRC = {"long": "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"}
BENCH = "/data/q38fn-ws/validation/nc95-n4/bench_prompts.json"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", nargs="+", default=["long:4000", "ctx8k:8160", "ctx32k:32736"])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--max-ctx", type=int, default=33792)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
    from models.demos.blackhole.nc95.tt.model import NC95Device

    out = {"args": vars(a), "load_start": load_avg(), "records": []}
    cur = {}
    orig_sel = DSA.DSALayer.attend_selected

    def host(t):
        return R.card_tensors(t)[0].float()

    def hooked(self, q, qi, wts, st, dp):
        ops = self.ops
        c = int(tuple(q.shape)[-2])
        Sp = dp.Sp
        pos = host(dp.pos_f).reshape(-1)[:c].long()
        # select
        sc, bound = DS.score(ops.bf16(qi), ops.f32(wts), st["ik"], dp.pos_f, Sp)
        idx = DS.topk(sc, bound)
        sel_idx = R.card_tensors(idx)[0].reshape(c, -1).to(torch.int64)
        sel_sc = host(sc).reshape(c, Sp)
        nb = int(R.card_tensors(bound)[0].reshape(-1)[0])
        ttnn.deallocate(sc), ttnn.deallocate(idx)
        # composed (as DSALayer.attend)
        IK = ttnn.slice(st["ik"], [0, 0, 0, 0], [1, 1, Sp, self.ihd])
        qih = ttnn.permute(ttnn.reshape(qi, (1, c, self.ih, self.ihd)), (0, 2, 1, 3))
        isc = ttnn.matmul(qih, IK, transpose_b=True, dtype=ttnn.float32, memory_config=DSA.DRAM, compute_kernel_config=ops.mm_ck)
        wh = ttnn.reshape(ttnn.permute(ttnn.reshape(wts, (1, c, self.ih, 1)), (0, 2, 1, 3)), (1, self.ih, c, 1))
        isc = ttnn.sum(ttnn.multiply(ttnn.relu(isc), wh), dim=1, keepdim=True, compute_kernel_config=ops.ck["hifi4"])
        comp = host(isc).reshape(c, Sp)
        # exact on the same device inputs
        qi_h = host(ops.bf16(qi)).reshape(c, self.ih, self.ihd).double()
        w_h = host(ops.f32(wts)).reshape(c, -1)[:, : self.ih].double()
        ik_h = host(IK).reshape(Sp, self.ihd).double()
        ex = (torch.relu(torch.einsum("chd,sd->chs", qi_h, ik_h)) * w_h[:, :, None]).sum(1)  # [c, Sp]
        for r in range(c):
            p = int(pos[r])
            n = p + 1
            k = min(self.topk, n)
            s_sel = set(int(i) for i in sel_idx[r].tolist() if i < Sp)
            cr = comp[r, :n]
            thr = torch.topk(cr, k).values[-1]
            s_comp = set(torch.nonzero(cr >= thr).reshape(-1).tolist())
            er = ex[r, :n]
            order = sorted(range(n), key=lambda i: (-float(er[i]), i))[:k] if n < 4096 else None
            if order is None:
                v, i = torch.sort(er, descending=True, stable=True)
                order = i[:k].tolist()
            s_ex = set(order)
            # bf16 equality of the select scores vs the composed fp32 scores rounded to bf16
            eq = float((sel_sc[r, :n] == cr.to(torch.bfloat16).float()).double().mean())
            rec = {"ctx": cur["ctx"], "rows": c, "step": cur["step"], "layer": cur["layer"], "row": r, "pos": p,
                   "Sp": Sp, "bound": nb, "n_sel": len(s_sel), "n_comp": len(s_comp), "n_exact": len(s_ex),
                   "sel_comp": len(s_sel & s_comp), "sel_exact": len(s_sel & s_ex), "comp_exact": len(s_comp & s_ex),
                   "score_bf16_eq": eq}
            out["records"].append(rec)
        cur["layer"] += 1
        for t in (IK, isc):
            ttnn.deallocate(t)
        return orig_sel(self, q, qi, wts, st, dp)

    DSA.DSALayer.attend_selected = hooked
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        st = m.new_state(mtp=False)
        R4 = max(a.rows)
        if R4 > 1:
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    L["mixer"].alloc_verify(st["layers"][bi], R4)
        from models.demos.blackhole.nc95.tt.dsa import DSALayer
        smax = DSALayer.smax(next(st["layers"][bi] for bi, L in m.layers.items() if L["kind"] == "dsa"))
        key_ar = m.key_arange(smax)
        inps = {r: StepInputs(m, r) for r in a.rows}
        for spec in a.ctx:
            cid, P = spec.split(":")
            P = int(P)
            toks = next(c for c in json.load(open(SRC.get(cid, BENCH))) if c["id"] == cid)["tokens"]
            for rows in a.rows:
                m.reset_state(st)
                t0 = time.time()
                m.prefill(toks[:P], st)
                say(cid, "rows", rows, "prefill", P, f"{time.time() - t0:.1f}s")
                p = P
                for s in range(a.steps):
                    cur.update(ctx=cid, step=s, layer=0)
                    inp = inps[rows]
                    inp.set(m.emb[torch.tensor(toks[p : p + rows])].float(), p)
                    h = m.forward_x(inp.x, st, inp.devpos(key_ar, bucket(p + rows, smax)))
                    ttnn.deallocate(h)
                    p += rows
                recs = [x for x in out["records"] if x["ctx"] == cid and x["rows"] == rows]
                agg = {k: (min(x[k] for x in recs), sum(x[k] for x in recs) / len(recs))
                       for k in ("n_sel", "n_comp", "sel_comp", "sel_exact", "comp_exact", "score_bf16_eq")}
                say(cid, "rows", rows, "n", len(recs), json.dumps({k: [round(v[0], 4), round(v[1], 3)] for k, v in agg.items()}))
                json.dump(out, open(a.out, "w"))
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
