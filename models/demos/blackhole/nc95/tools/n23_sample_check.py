# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23 check: tt/fused/head_sample (rows / residual) against the bit-exact host mirror (tt/sampling.py), one device
(simulator or card). Each "card" of a tp-2 layout is run on the one device in turn with its vocab slice and offset; the
gathered inputs (pairs, stats) are fabricated [tp, 1, rows, *] tensors, as the all-gather would leave them.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n23_sample_check.py
"""

import argparse
import json
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

PARAMS = {
    "rec": S.RECOMMENDED,
    "t07": S.SamplingParams(temperature=0.7, min_p=0.05, seed=12345678901234),
    "t13": S.SamplingParams(temperature=1.3, min_p=0.0, seed=(1 << 63) + 77),
    "greedy": S.GREEDY,
}


def logits_pattern(kind, T, V, g):
    if kind == "normal":
        x = torch.randn(T, V, generator=g) * 3
    elif kind == "flat":
        x = torch.randn(T, V, generator=g) * 0.01
    elif kind == "peaked":
        x = torch.randn(T, V, generator=g) * 2
        x[:, 7] += 25
    else:  # ties / signed zeros / a few levels
        x = torch.tensor([0.0, -0.0, -1.0, -3.0, -6.0])[torch.randint(0, 5, (T, V), generator=g)]
    return x.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vc", type=int, default=4096, help="vocab columns per card")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--cores", type=int, nargs="*", default=[4, 3])
    ap.add_argument("--patterns", nargs="*", default=["normal", "flat", "peaked", "levels"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_sample

    g = torch.Generator().manual_seed(a.seed)
    D = ttnn.DRAM_MEMORY_CONFIG
    tp, Vc = a.tp, a.vc
    V = tp * Vc

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=D)

    def u32(words, n):
        v = [0] * n
        for i, x in enumerate(words):
            v[i] = ((int(x) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000  # the uint32 bits as int32
        return dev(torch.tensor(v, dtype=torch.int32).view(1, 1, 1, n), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def i32(x):
        return dev(torch.tensor([x], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    def out_rows(t, O):
        h = ttnn.to_torch(t).reshape(-1, 16)[:O, :8].double()
        return [(int(r[2]) + (int(r[3]) << 24), int(r[1]), int(r[4]) + (int(r[5]) << 24), int(r[6]) + (int(r[7]) << 24))
                for r in h]

    ar = [dev(torch.arange(c * Vc, (c + 1) * Vc, dtype=torch.float32).view(1, 1, 1, Vc)) for c in range(tp)]
    results, bad = [], 0
    t_start = time.time()
    configs = [(1, 3, 2, ("rec",)), (2, 4, 3, ("t07", "greedy")), (2, 3, 2, ("rec", "t13")), (1, 1, 2, ("t13",))]
    if a.quick:
        configs = configs[:2]
    for cores in a.cores:
        for (B, Rr, K, lanes) in configs:
            for pat in a.patterns:
                T = B * Rr
                full = logits_pattern(pat, T, V, g)
                bits = S.f32_bits(full.numpy())
                pv = [PARAMS[n] for n in lanes] + [PARAMS[lanes[-1]]] * (B - len(lanes))
                words = []
                for p in pv:
                    words += p.words()
                sp = u32(words, 64)
                drafts = [int(torch.randint(0, V, (1,), generator=g)) for _ in range(B * K)]
                if pat == "peaked":
                    drafts[0] = 7
                n_pick = int(torch.randint(0, K, (1,), generator=g))
                dr = u32(drafts + [0] * (31 - len(drafts)) + [n_pick], 32)
                p0 = [int(torch.randint(0, 100000, (1,), generator=g)) for _ in range(B)]
                pos = [i32(x) for x in p0]
                # gathered pairs: card c's row max (value) and argmax (unused)
                pair = torch.zeros(tp, 1, T, 2)
                for c in range(tp):
                    sl = full[:, c * Vc : (c + 1) * Vc]
                    pair[c, 0, :, 0] = sl.max(-1).values
                    pair[c, 0, :, 1] = (sl.argmax(-1) + c * Vc).float()
                pair_d = dev(pair)
                mbits = [int(S.f32_bits(full[t].max().reshape(1).numpy())[0]) for t in range(T)]
                Wfull = [S.weights(bits[t], mbits[t], pv[t // Rr]) if not pv[t // Rr].greedy else np.zeros(V, np.int64)
                         for t in range(T)]
                for draft in (False, True):
                    if draft and Rr != 1:
                        continue
                    qc = dev(torch.zeros(1, 1, 32, Vc)) if draft else None
                    exp_all, got_all = [], []
                    for c in range(tp):
                        lg = dev(full[:, c * Vc : (c + 1) * Vc].reshape(1, 1, T, Vc))
                        o = head_sample.rows(lg, pair_d, sp, dr, ar[c], pos, B=B, R=Rr, K=K, draft=draft,
                                             probe=not draft, qc=qc, cores=cores)
                        got = out_rows(o, T)
                        for t in range(T):
                            l, r = t // Rr, t % Rr
                            p = pv[l]
                            if p.greedy:
                                exp = (0, c * Vc, 0, 0)
                            else:
                                Wc = Wfull[t][c * Vc : (c + 1) * Vc]
                                posk = p0[l] + ((1 if n_pick == 0 else 2) if draft else r + 1)
                                dc, dcc, _ = S.DOMS["drf" if draft else "tgt"]
                                s, tl = S.card_draw(Wc, p.seed, posk, S.key_row(t, Rr), c, cores, dc, dcc)
                                d = drafts[l * K + r] if (not draft and r < K) else -1
                                wpr = int(Wc[d - c * Vc]) if c * Vc <= d < (c + 1) * Vc else 0
                                exp = (s, c * Vc + tl, int(Wc[tl]) if s else 0, wpr)
                            exp_all.append(exp)
                            got_all.append(got[t])
                        if draft:  # qcache rows l*K + n = the lane's logits
                            qh = ttnn.to_torch(qc).reshape(32, Vc)
                            for l in range(B):
                                if n_pick < K and not torch.equal(qh[l * K + n_pick], full[l, c * Vc : (c + 1) * Vc]):
                                    exp_all.append("qcache"), got_all.append(("qcache mismatch", c, l))
                    ok = exp_all == got_all
                    bad += not ok
                    results.append({"mode": "draft" if draft else "rows", "cores": cores, "B": B, "R": Rr, "K": K,
                                    "lanes": lanes, "pattern": pat, "ok": ok,
                                    "kept": [int((w > 0).sum()) for w in Wfull]})
                    if not ok:
                        results[-1]["exp"], results[-1]["got"] = exp_all, got_all
                    print(json.dumps({k: v for k, v in results[-1].items() if k not in ("exp", "got")}), flush=True)
                # residual: per lane a rejection row a (or a == K), q valid or point mass
                if Rr != K + 1:
                    continue
                acc = [int(torch.randint(0, K + 1, (1,), generator=g)) for _ in range(B)]
                valid = [int(torch.randint(0, 2, (1,), generator=g)) for _ in range(B)]
                ql = {}
                for l in range(B):
                    for j in range(K):
                        ql[(l, j)] = (full[l * Rr + j] + torch.randn(V, generator=g) * 0.7).float()
                qcache = torch.zeros(tp, 32, Vc)
                qwords = [0] * 64
                stats = torch.zeros(tp, 1, T, 16)
                for t in range(T):
                    for c in range(tp):
                        s = int(Wfull[t][c * Vc : (c + 1) * Vc].sum())
                        stats[c, 0, t, 2], stats[c, 0, t, 3] = s & 0xFFFFFF, s >> 24
                Wq = {}
                for (l, j), q in ql.items():
                    for c in range(tp):
                        qcache[c, l * K + j] = q[c * Vc : (c + 1) * Vc]
                    qm = int(S.f32_bits(q.max().reshape(1).numpy())[0])
                    Wq[(l, j)] = S.weights(S.f32_bits(q.numpy()), qm, pv[l]) if not pv[l].greedy else np.zeros(V, np.int64)
                    sq = int(Wq[(l, j)].sum())
                    base = (l * K + j) * 8
                    qwords[base : base + 5] = [valid[l], sq & 0xFFFFFFFF, sq >> 32, 0, qm]
                qb = u32(qwords, 64)
                ab = u32(acc, 32)
                st = dev(stats)
                exp_all, got_all = [], []
                for c in range(tp):
                    lg = dev(full[:, c * Vc : (c + 1) * Vc].reshape(1, 1, T, Vc))
                    qcd = dev(qcache[c].reshape(1, 1, 32, Vc))
                    o = head_sample.residual(lg, pair_d, sp, dr, ar[c], pos, B=B, R=Rr, K=K, qc=qcd, abuf=ab, qbuf=qb,
                                             stats=st, cores=cores)
                    got = out_rows(o, B)
                    for l in range(B):
                        p, aa = pv[l], acc[l]
                        if p.greedy or aa >= K:
                            exp = (0, c * Vc, 0, 0)
                        else:
                            Wp = Wfull[l * Rr + aa]
                            q = Wq[(l, aa)] if valid[l] else None
                            Rw = S.residual_weights(Wp, q, int(Wp.sum()), int(q.sum()) if q is not None else 0, drafts[l * K + aa])
                            Rc = Rw[c * Vc : (c + 1) * Vc]
                            s, tl = S.card_draw(Rc, p.seed, p0[l] + aa + 1, 0, c, cores, S.DOM_RES_CORE, S.DOM_RES_CARD)
                            exp = (s, c * Vc + tl, int(Rc[tl]) if s else 0, 0)
                        exp_all.append(exp)
                        got_all.append(got[l])
                ok = exp_all == got_all
                bad += not ok
                results.append({"mode": "residual", "cores": cores, "B": B, "K": K, "lanes": lanes, "pattern": pat,
                                "acc": acc, "valid": valid, "ok": ok})
                if not ok:
                    results[-1]["exp"], results[-1]["got"] = exp_all, got_all
                print(json.dumps({k: v for k, v in results[-1].items() if k not in ("exp", "got")}), flush=True)
    R.close_mesh(mesh)
    summ = {"cases": len(results), "bad": bad, "wall_s": time.time() - t_start}
    print(json.dumps(summ), flush=True)
    if a.out:
        json.dump({"ok": bool(results) and not bad, "summary": summ, "results": results}, open(a.out, "w"), indent=1)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
