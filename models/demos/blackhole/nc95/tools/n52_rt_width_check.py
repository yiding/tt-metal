# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 run-time width check (simulator: score only; card: + top-k): dsa_select.score with rt (the bucket computed on
the device from a base position tile, the score tensor ceil2048(smax) wide) against the compiled form at the host's
bucket Sp = bucket(base + add, smax).

Per (base, rows R, add): the rt form's search length must equal the compiled form's (ceil2048(Sp)), and its score
columns [0, that) must be bitwise the compiled form's. --topk (card): the top-k indices (order and set) of both forms
must be equal, and a tie-heavy synthetic case compares topk_large_indices at width ceil2048(smax) with search length W
against width W (the columns past W hold +large values, so any read past the search length would show).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n52_rt_width_check.py \
        --smax 8192 --bases 1 2000 2045 2046 3000 4093 4094 6000 --rows 1 3 --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=8192)
    ap.add_argument("--bases", type=int, nargs="+", default=[2045, 2046, 3000, 4093, 4094, 6000])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--chain", action="store_true", help="also a 1-row unit at base + 2 with add = R (chain rows)")
    ap.add_argument("--short", action="store_true",
                    help="(mode 2) also buckets <= 2048: the rt form against the compiled form at 2048; with --topk, "
                         "every causal key selected and the rest a contiguous sentinel tail")
    ap.add_argument("--topk", action="store_true", help="also the top-k (card only; ttsim lacks it)")
    ap.add_argument("--ties", type=int, nargs="*", default=[], help="(card) tie-heavy top-k widths W to compare")
    ap.add_argument("--min-bucket", type=int, default=None, help="must match NC95_MIN_BUCKET (default: decode's)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import bucket
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    g = torch.Generator().manual_seed(a.seed)
    res = {"args": vars(a), "cases": [], "ties": []}
    ok = True
    try:
        up = lambda x, dt, lay=ttnn.TILE_LAYOUT: R.upload(mesh, x, dtype=dt, layout=lay)  # noqa: E731
        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
        ik = (torch.randn(a.smax, 128, generator=g)).bfloat16()
        ik_d = up(ik.view(1, 1, a.smax, -1), ttnn.bfloat16)
        units = []
        for Rr in a.rows:
            for b in a.bases:
                units.append((Rr, b, Rr, [b + r for r in range(Rr)]))
                if a.chain and Rr > 1:  # a chain row: its own position (inside the step's rows), the step's base + R
                    units.append((1, b, Rr, [b + Rr - 1]))
        for Rr, base, add, pos in units:
            if max(pos) >= a.smax or base + add > a.smax:
                continue
            Sp = bucket(base + add, a.smax)
            if Sp < DS.TOPK and not a.short:
                continue  # the dense path (mode 1 never selects there)
            Sc = max(Sp, DS.TOPK)  # the compiled form's bucket (its score asserts >= topk)
            qi = (torch.randn(Rr, 512, generator=g) * 0.2).bfloat16()
            wts = torch.randn(Rr, 4, generator=g) * 0.05
            qi_d, w_d = up(qi.view(1, 1, Rr, 512), ttnn.bfloat16), up(wts.view(1, 1, Rr, 4), ttnn.float32)
            pos_d = up(torch.tensor(pos, dtype=torch.float32).view(1, 1, Rr, 1), ttnn.float32)
            base_d = up(torch.tensor([base + r for r in range(max(Rr, 1))], dtype=torch.float32).view(1, 1, -1, 1),
                        ttnn.float32)
            s0, b0 = DS.score(qi_d, w_d, ik_d, pos_d, Sc)
            s1, b1 = DS.score(qi_d, w_d, ik_d, pos_d, 0, rt=(base_d, add, a.smax))
            W0 = int(tuple(s0.shape)[-1])
            sc0, sc1 = host(s0).view(Rr, -1), host(s1).view(Rr, -1)
            n0, n1 = int(host(b0).view(-1)[0]), int(host(b1).view(-1)[0])
            same = bool(torch.equal(sc0[:, :n0].view(torch.int16), sc1[:, :n0].view(torch.int16))) if n0 == n1 else False
            item = {"rows": Rr, "base": base, "add": add, "pos": pos, "Sp": Sp, "W0": W0, "W1": int(tuple(s1.shape)[-1]),
                    "len0": n0, "len1": n1, "scores_bitwise": same}
            if a.topk and Sp <= DS.TOPK:  # mode 2's short rows: all causal keys, then the sentinel tail
                i1 = host(DS.topk(s1, b1)).to(torch.int64).view(Rr, -1) & 0xFFFFFFFF
                good_sel = []
                for r_, p_ in enumerate(pos):
                    live = i1[r_][i1[r_] != 0xFFFFFFFF]
                    tail_ok = bool((i1[r_][len(live):] == 0xFFFFFFFF).all())
                    good_sel.append(tail_ok and sorted(live.tolist()) == list(range(p_ + 1)))
                item["topk_all_causal_then_sentinels"] = all(good_sel)
                item["topk_order_equal"] = item["topk_all_causal_then_sentinels"]
            elif a.topk:
                i0, i1 = (host(DS.topk(s, b)).to(torch.int64).view(Rr, -1) & 0xFFFFFFFF for s, b in ((s0, b0), (s1, b1)))
                item["topk_order_equal"] = bool(torch.equal(i0, i1))
                item["topk_set_equal"] = bool(torch.equal(i0.sort(-1).values, i1.sort(-1).values))
            good = n0 == n1 == W0 and same and item.get("topk_order_equal", True)
            ok &= good
            item["ok"] = good
            print(json.dumps(item), flush=True)
            res["cases"].append(item)
            for t in (s0, b0, s1, b1):
                ttnn.deallocate(t)
        if a.ties:
            Wf = -(-a.smax // DS.TOPK) * DS.TOPK
            for W in a.ties:
                for Rr in a.rows:
                    data = (torch.randn(Rr, W, generator=g) * 0.05).to(torch.bfloat16)  # bf16 rounding: many ties
                    data[:, W - 40:] = float("-inf")
                    full = torch.full((Rr, Wf), 1e4, dtype=torch.bfloat16)  # past W: large values (never to be read)
                    full[:, :W] = data
                    rm = ttnn.ROW_MAJOR_LAYOUT
                    blen = up(torch.tensor([W], dtype=torch.int64).view(1, 1, 1, 1), ttnn.uint32, rm)
                    i0 = host(DS.topk(up(data.view(1, 1, Rr, W), ttnn.bfloat16, rm), blen)).to(torch.int64).view(Rr, -1) & 0xFFFFFFFF
                    i1 = host(DS.topk(up(full.view(1, 1, Rr, Wf), ttnn.bfloat16, rm), blen)).to(torch.int64).view(Rr, -1) & 0xFFFFFFFF
                    t = {"W": W, "Wf": Wf, "rows": Rr, "order_equal": bool(torch.equal(i0, i1)),
                         "max_idx": int(i1[i1 != 0xFFFFFFFF].max()) if (i1 != 0xFFFFFFFF).any() else -1}
                    ok &= t["order_equal"] and t["max_idx"] < W
                    print(json.dumps(t), flush=True)
                    res["ties"].append(t)
    finally:
        res["ok"] = bool(ok)
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("N52 rt width check", "PASS" if ok else "FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
