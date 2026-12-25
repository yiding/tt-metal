# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N30 A/B of the decode gather from the packed [V | K] cache on real caches (cards, TP2): gather_packed modes
"copy" (default: RISC face copies, both RISCs on different units), "split" (both RISCs on the same units, V half +
mask / K half) and "tilize" (hardware tilize in a compute kernel; not a copy).

Per context (a real prompt prefilled into fresh caches): one 1-row decode step at P and one R-row verify step at P
(R = --rows). In every DSA layer's attend_selected the indexer score + top-k run once, then each mode's gather:
kg / vg / mask compared bitwise with "copy" (diffs classed denormal / -0 / NaN / other), the attention output of the
decode chain on each mode's kg / vg / mask compared bitwise with "copy"'s, and (first --time-layers DSA layers) the
gather timed: --reps back-to-back calls between device syncs, wall / call (enqueue is asynchronous, so this is the
device time per call when that exceeds the host dispatch time). The step continues with "copy"'s output.

    run_py.sh n30_gather_ab --prompts .../nc95-dp11/prompts.json --ids ctx8k ctx32k --out ab.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n30_gather_check import classify
from models.demos.blackhole.nc95.tt import runtime as R


def make_attend_ab(a, mesh, out, ctx):
    """DSALayer.attend_selected replacement: the A/B of a.modes on this layer's selection (see the module doc)."""
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    DRAM = ttnn.DRAM_MEMORY_CONFIG
    bits = lambda t: torch.stack([x.contiguous().view(torch.int16 if t.dtype == ttnn.bfloat16 else torch.int32)  # noqa: E731
                                  for x in (ttnn.to_torch(d) for d in ttnn.get_device_tensors(t))])

    def attend_ab(self, q, qi, wts, st, dp):
        assert "kvp" in st, "n30_gather_ab needs the packed cache (NC95_DSA_KVP=1)"
        ops = self.ops
        c = int(tuple(q.shape)[-2])
        scores, bound = DS.score(ops.bf16(qi), ops.f32(wts), st["ik"], dp.pos_f, dp.Sp)
        idx = DS.topk(scores, bound)
        ttnn.deallocate(scores)

        def chain(kg, vg, kmask):
            qb = ttnn.reshape(q, (1, c, self.Hq, self.hd))
            sc = ttnn.matmul(qb, kg, transpose_b=True, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)
            sc = ttnn.add(ttnn.multiply(sc, self.hd**-0.5), kmask)
            p = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=ops.ck["hifi4"])
            o = ttnn.matmul(p, vg, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)
            return ops.bf16(ttnn.reshape(o, (1, 1, c, self.Hq * self.hd)))

        li = ctx["layer"]
        ctx["layer"] += 1
        rec = {"tag": ctx["tag"], "layer": li, "rows": c, "modes": {}}
        ref = None
        o_ref = None
        for mode in a.modes:
            g = DS.gather_packed(idx, st["kvp"], mode=mode)
            o = chain(*g)
            gb = [bits(t) for t in g]
            ob = bits(o)
            r = {}
            if ref is None:
                ref, o_ref, keep = gb, o, ob
                r["class_counts"] = {n: classify(x, x ^ 1) for n, x in zip(("kg", "vg"), gb[:2])}  # every element by class
            else:
                for n, x, y in zip(("kg", "vg", "mask"), ref, gb):
                    r[n] = bool(torch.equal(x, y))
                    if not r[n] and n != "mask":
                        r[n + "_class"] = classify(x, y)
                r["attn_out"] = bool(torch.equal(keep, ob))
                if not r["attn_out"]:
                    r["attn_out_ndiff"] = int((keep != ob).sum())
                    r["attn_out_maxabs"] = float((keep.view(torch.bfloat16).float() - ob.view(torch.bfloat16).float()).abs().max())
                ttnn.deallocate(o)
            for t in g:
                ttnn.deallocate(t)
            if li < a.time_layers:
                for _ in range(3):  # warm (program cache)
                    for t in DS.gather_packed(idx, st["kvp"], mode=mode):
                        ttnn.deallocate(t)
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    for t in DS.gather_packed(idx, st["kvp"], mode=mode):
                        ttnn.deallocate(t)
                ttnn.synchronize_device(mesh)
                r["us_per_call"] = round((time.perf_counter() - t0) / a.reps * 1e6, 1)
            rec["modes"][mode] = r
        ttnn.deallocate(idx)
        out["runs"].append(rec)
        print(json.dumps(rec), flush=True)
        return o_ref

    return attend_ab


def summary(a, recs):
    summ = {}
    for mode in a.modes[1:]:
        rs = [r["modes"][mode] for r in recs]
        summ[mode] = {"layers": len(rs),
                      "kg_bitwise": sum(r["kg"] for r in rs), "vg_bitwise": sum(r["vg"] for r in rs),
                      "mask_bitwise": sum(r["mask"] for r in rs), "attn_out_bitwise": sum(r["attn_out"] for r in rs),
                      "other_diffs": sum(r.get(n + "_class", {}).get("other", 0) for r in rs for n in ("kg", "vg"))}
    for mode in a.modes:
        for tag in sorted({r["tag"] for r in recs}):
            ts = [r["modes"][mode]["us_per_call"] for r in recs if r["tag"] == tag and "us_per_call" in r["modes"][mode]]
            if ts:
                summ.setdefault(mode, {})[f"us_{tag}"] = round(sum(ts) / len(ts), 1)
    return summ


def sim_layer(a, mesh, out, ctx):
    """--sim: the hook on one DSA layer with random caches (simulator; one card), prefill chunks then 1- and R-row
    steps past 2048 keys (tools/n30_kvp_e2e's setup)."""
    import ttnn

    from models.demos.blackhole.nc95.tools.n7_dsa_prefill_check import host_topk
    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.ops import Ops

    ttnn.experimental.topk_large_indices = host_topk(ttnn, mesh)
    hd, S, hq = 256, 4096, 8
    g = torch.Generator().manual_seed(30)
    up = lambda x, dt=ttnn.bfloat16: R.upload(mesh, x, dtype=dt)  # noqa: E731

    def proj(T, w):
        x = up(torch.randn(1, 1, T, 64, generator=g).bfloat16())
        W = up((torch.randn(1, 1, 64, w, generator=g) * 0.3).bfloat16())
        return ttnn.matmul(x, W, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    lay = D.DSALayer.__new__(D.DSALayer)
    lay.ops, lay.Hq, lay.hd, lay.ihd, lay.ih, lay.topk, lay.max_ctx = Ops(mesh), hq, hd, 128, 4, 2048, S
    st = lay.new_state()
    for pos, T in ((0, 1024), (1024, 1024), (2048, 552)):
        lay.write_cache(st, pos, proj(T, hd), proj(T, hd), proj(T, 128))
    p = 2600
    for Rr in (1, a.rows):
        i32 = [ttnn.from_torch(torch.tensor([p + r], dtype=torch.int32), dtype=ttnn.int32, device=mesh) for r in range(Rr)]
        pf = up(torch.arange(p, p + Rr, dtype=torch.float32).view(1, 1, Rr, 1), ttnn.float32)
        Sp = -(-(p + Rr) // 512) * 512
        m = torch.where(torch.arange(Sp).view(1, -1) <= torch.arange(p, p + Rr).view(-1, 1), 0.0, float("-inf"))
        dp = D.DevPos(i32, up(m.view(1, 1, Rr, Sp), ttnn.float32), Sp, pf)
        lay.write_cache(st, dp, proj(Rr, hd), proj(Rr, hd), proj(Rr, 128))
        ctx.update(layer=0, tag=f"sim/R{Rr}")
        lay.attend_selected(proj(Rr, hq * hd), proj(Rr, 512), up(torch.randn(1, 1, Rr, 4, generator=g) * 0.05, ttnn.float32),
                            st, dp)
        p += Rr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-dp11/prompts.json")
    ap.add_argument("--ids", nargs="+", default=["ctx8k", "ctx32k"])
    ap.add_argument("--modes", nargs="+", default=["copy", "split", "tilize"])
    ap.add_argument("--rows", type=int, default=3, help="verify step rows (besides the 1-row step)")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--time-layers", type=int, default=3)
    ap.add_argument("--sim", action="store_true", help="one random DSA layer on one device (simulator check of the tool)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.modes[0] == "copy", "the first mode is the reference"
    mesh = R.open_mesh(1 if a.sim else 2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as DSA

    out = {"args": vars(a), "load_start": load_avg(), "runs": []}
    ctx = {"layer": 0, "tag": None}
    DSA.DSALayer.attend_selected = make_attend_ab(a, mesh, out, ctx)
    try:
        if a.sim:
            sim_layer(a, mesh, out, ctx)
        else:
            from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
            from models.demos.blackhole.nc95.tt.model import NC95Device

            prompts = {c["id"]: c["tokens"] for c in json.load(open(a.prompts))}
            longest = max(len(prompts[c]) for c in a.ids)
            m = NC95Device(mesh, max_ctx=(longest + 1024 + 1023) // 1024 * 1024, load_mtp=False)
            st = m.new_state(mtp=False)
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    L["mixer"].alloc_verify(st["layers"][bi], a.rows)
            from models.demos.blackhole.nc95.tt.dsa import DSALayer
            smax = DSALayer.smax(next(st["layers"][bi] for bi, L in m.layers.items() if L["kind"] == "dsa"))
            key_ar = m.key_arange(smax)
            inps = {r: StepInputs(m, r) for r in (1, a.rows)}
            for cid in a.ids:
                toks = prompts[cid]
                P = len(toks) - a.rows - 1
                for rows in (1, a.rows):
                    m.reset_state(st)
                    tp = time.time()
                    m.prefill(toks[:P], st)
                    inp = inps[rows]
                    inp.set(m.emb[torch.tensor(toks[P:P + rows])].float(), P)
                    ctx.update(layer=0, tag=f"{cid}/R{rows}")
                    h = m.forward_x(inp.x, st, inp.devpos(key_ar, bucket(P + rows, smax)))
                    ttnn.deallocate(h)
                    print(f"{cid} R{rows} P {P} prefill+step {time.time() - tp:.1f} s", flush=True)
                json.dump(out, open(a.out, "w"), indent=1)
    finally:
        out["load_end"] = load_avg()
        summ = summary(a, out["runs"])
        out["summary"] = summ
        print("summary", json.dumps(summ), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
