# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 stage 1 model check (simulator-sized, TP2): the paged KV pools (tt/paged.py) against today's flat caches on a
block subset with real weights plus the MTP layer, in one process. Per arm, on one sequence state:

1. prefill P1 tokens (with the drafter rows): a pool block boundary inside the prefill chunk;
2. eager decode units of rows 1 and 3 (StepInputs + devpos, _forward_fused_resid, mtp_x): a block boundary inside the
   3-row verify;
3. a row-range prefix-store save (kv_rows through a staging pair, chunk 128 rows: block boundaries inside every chunk);
4. a continuation prefill P2 from there (the indexer's page-table mode and sparse_sdpa on pool rows);
5. the saved image restored into a second state (paged: the other lane, other blocks), the same P2 on it.

Paged arm: block rows 64, a seeded permutation of the pool (two lanes' blocks interleaved; never the identity), the
sequence on lane 1. Pass: every output (next tokens, final hidden rows, drafter hidden, decode h / g) bitwise equal to
the flat arm, each lane's logical cache rows (kvp + ik, every DSA state, both cards) equal to the flat caches', the null
block still zero, and the negative control: P2 after a restore with two of the lane's table entries swapped (writer and
reader disagree) must differ.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n54_model_paged_sim.py --out f.json
"""

import argparse
import hashlib
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=[3])
    ap.add_argument("--p1", type=int, default=126)
    ap.add_argument("--p2", type=int, default=70)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seg", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=128)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2)
    import ttnn

    if getattr(mesh, "nc95_mode", None) == "sim":  # ttsim lacks topk_large_indices' LLK: the host stand-in (same ids
        from models.demos.blackhole.nc95.tools.n7_dsa_prefill_check import host_topk  # in both arms)

        ttnn.experimental.topk_large_indices = host_topk(ttnn, mesh)
        out["host_topk"] = True

    from models.demos.blackhole.nc95.tt import paged
    from models.demos.blackhole.nc95.tt import prefix_store as PS
    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.dsa import DSALayer
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def live(t):
        if t is None:
            return None
        if isinstance(t, tuple):
            return [live(x) for x in t]
        rows = int(tuple(t.shape)[-2])
        parts = []
        for d in ttnn.get_device_tensors(t):
            x = d.cpu().to_torch_with_padded_shape()[..., :rows, :].contiguous()
            parts.append(hashlib.sha1(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32).numpy().tobytes()).hexdigest()[:16])
        return parts

    def logical(st, rows):
        """every DSA state's kvp / ik logical rows < rows, per card (bits)"""
        res = []
        for s in PS.dsa_states(m, st):
            for key in ("kvp", "ik"):
                for d in ttnn.get_device_tensors(s[key]):
                    x = PS.lane_rows(s, ttnn.to_torch(d), rows, "logical").contiguous()
                    res.append(x.view(torch.int16))
        return res

    def prefill(st, n_end):
        nt, g = m.prefill(toks[:n_end], st, seg=a.seg, mtp=True)
        return {"tok": int(nt), "h_last": live(st.get("h_last")), "g": live(g)}

    t0 = time.time()
    res = {}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=2)
        NC95Device.paged_bs, NC95Device.paged_order = a.bs, a.seed
        sg = PS.RowStaging(mesh, len(m.layers) - sum(L["kind"] == "gdp" for L in m.layers.values()) + 1, 512, chunk=a.chunk)
        T = PS.Transfers(mesh, staging=sg)
        for arm in ("flat", "paged"):
            paged.PAGED = arm == "paged"
            st2 = m.new_state(mtp=True)  # paged: lane 0 (the restore target)
            st = m.new_state(mtp=True)  # paged: lane 1
            if paged.PAGED:
                ids = m._pools.pool.lanes
                out["lane_blocks"] = {l: v[:8] for l, v in ids.items()}
                assert st["lane"] == 1 and sorted(ids[0] + ids[1]) != ids[0] + ids[1]
            smax = DSALayer.smax(st["layers"][next(bi for bi, L in m.layers.items() if L["kind"] == "dsa")])
            key_ar = m.key_arange(smax)
            r = res[arm] = {}
            r["p1"] = prefill(st, a.p1)
            p, hs = a.p1, []
            for R_ in a.rows:
                inp = StepInputs(m, R_)
                inp.set(m.emb[torch.tensor(toks[p:p + R_])].float(), p)
                dp = inp.devpos(key_ar, bucket(p + R_, smax))
                h = m._forward_fused_resid(ttnn.multiply(inp.x, m.ones3), st, dp)
                g = m.mtp_x(inp.x, h, st, dp)
                hs.append((live(h), live(g)))
                p += R_
            r["decode"] = hs
            st["pos"] = p
            print(arm, "decode done at", p, "wall", round(time.time() - t0, 1), flush=True)
            image = T.save_kv(PS.dsa_states(m, st), p)
            r["p2"] = prefill(st, p + a.p2)
            print(arm, "p2 done wall", round(time.time() - t0, 1), flush=True)
            T.restore_kv(image, PS.dsa_states(m, st2))
            st2["pos"] = p
            r["p2_restored"] = prefill(st2, p + a.p2)
            r["cache"] = logical(st, p + a.p2)
            r["cache2"] = logical(st2, p + a.p2)
            if paged.PAGED:
                P = m._pools
                null = [ttnn.to_torch(d)[..., :a.bs, :] for i in range(len(P.kvp)) for d in ttnn.get_device_tensors(P.kvp[i])]
                out["null_block_zero"] = all(bool((x == 0).all()) for x in null)
                # negative control: restore, then swap two of lane 0's blocks below p in the table only
                T.restore_kv(image, PS.dsa_states(m, st2))
                st2["pos"] = p
                ids = P.pool.lanes[0]
                ids[0], ids[1] = ids[1], ids[0]
                P.sync()
                r["neg"] = prefill(st2, p + a.p2)
                ids[0], ids[1] = ids[1], ids[0]
                P.sync()
            print(arm, "done wall", round(time.time() - t0, 1), flush=True)
        f, g = res["flat"], res["paged"]
        out["eq"] = {k: f[k] == g[k] for k in ("p1", "decode", "p2", "p2_restored")}
        out["restored_eq_p2"] = {arm: res[arm]["p2"] == res[arm]["p2_restored"] for arm in res}
        out["cache_eq"] = all(torch.equal(x, y) for x, y in zip(f["cache"], g["cache"])) and len(f["cache"]) == len(g["cache"])
        out["cache2_eq"] = all(torch.equal(x, y) for x, y in zip(f["cache2"], g["cache2"]))
        out["neg_differs"] = g["neg"] != g["p2_restored"]
        out["neg"] = g["neg"]
        out["outputs"] = {k: f[k] for k in ("p1", "p2")}
        out["ok"] = bool(all(out["eq"].values()) and all(out["restored_eq_p2"].values()) and out["cache_eq"]
                         and out["cache2_eq"] and out["null_block_zero"] and out["neg_differs"])
    finally:
        paged.PAGED = False
        R.close_mesh(mesh)
    out["wall_s"] = round(time.time() - t0, 1)
    out["load_end"] = load_avg()
    print(json.dumps({k: v for k, v in out.items() if k not in ("args",)}), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
