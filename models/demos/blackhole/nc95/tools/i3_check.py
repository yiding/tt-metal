# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_argmax and head_sample (rows, drafts with their qcache copy, residual) against the host's law (tt/sampling.py), one device
(simulator or card): maxima, sums, tokens, weights and probes bit for bit, and every other number of the output tiles 0. The cases are
the hard ones: ties in a chunk, across chunks and across cards, signed zeros, -inf, cuts at a slice's edge, many and few kept columns.

The two cards of the TP2 layout run in turn on the one device (own vocab slice and offset); the gathered pairs and stats
are built from the device's own per-card outputs. Rows >= T of every logit tile are NaN.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/i3_check.py --out x.json
"""

import argparse
import json
import os
import time
import zlib

import numpy as np
import torch

from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

LG1 = "/data/q38fn-ws/validation/nc95-lg1/asst_logits_bf16.pt"
N23 = "/data/q38fn-ws/validation/nc95-n23/rows.pt"
P = S.SamplingParams
PARAMS = {"rec": P(1.0, 1.0, 0.005, 0, 20261222), "t07": P(0.7, 1.0, 0.05, 0, 12345678901234),
          "t13_mp0": P(1.3, 1.0, 0.0, 0, (1 << 63) + 77), "mp0": P(1.0, 1.0, 0.0, 0, 5), "mp1": P(1.0, 1.0, 1.0, 0, 9),
          "t2": P(2.0, 1.0, 0.005, 0, 77), "greedy": S.GREEDY}
KEPT = 64  # columns of a core's slice that are kept in the cases "kept": so many, one fewer, one more, twice as many


def shaped(T, V, g):
    """noise shaped like the real rows: bulk N(4, 3), a peak ~ 25"""
    x = torch.randn(T, V, generator=g) * 3 + 4
    x[torch.arange(T), torch.randint(0, V, (T,), generator=g)] = 25.0
    return x


def cases(Vc, cores, cap, g):
    """(name, rows fn(T) -> [T, 2 Vc], params names, row counts)"""
    V, W = 2 * Vc, Vc // cores  # W: columns of one core's slice

    def ties(offs):
        def f(T):
            x = shaped(T, V, g)
            for t in range(T):
                for o in offs:
                    x[t, (o + 3 * t) % V] = 27.0
            return x
        return f

    def kept(n, spread):
        """exactly n kept columns in core 1's slice of card 0 (the last one its last column), the rest far below"""
        def f(T):
            x = shaped(T, V, g) - 60.0
            for t in range(T):
                c = torch.randperm(W - 1, generator=g)[: n - 1].tolist() + [W - 1]
                x[t, W + torch.tensor(c)] = 20.0 - spread * torch.rand(n, generator=g)
            return x
        return f

    def neginf(T):
        x = torch.full((T, V), float("-inf"))
        for t in range(T):
            if t % 3 != 2:  # every third row: nothing finite but one column
                x[t, torch.randint(0, V, (40,), generator=g)] = torch.randn(40, generator=g)
            else:
                x[t, 17 + t] = -2.5
        return x

    def late(T):
        x = torch.sort(shaped(T, V, g).reshape(T, 2 * cores, W), -1).values.reshape(T, V)  # rises over every slice
        return x

    def levels(T):
        return torch.tensor([0.0, -0.0, -1.0, -3.0, -6.0])[torch.randint(0, 5, (T, V), generator=g)]

    def zero_cut(T):  # a cut exactly at / around zero: signed zeros on both sides of the prefilter
        x = levels(T)
        x[:, 5] = float(-np.log(0.005))
        return x

    q = Vc // 4  # one head chunk
    al = [1, 3, 4, 6]
    return [
        ("tie_in_chunk", ties([5, 5 + 32, W + 7]), ["rec"], al),
        ("tie_across_chunks", ties([q - 1, q, 3 * q + 9]), ["rec"], al),
        ("tie_across_cards", ties([V - 40, 40]), ["rec"], al),
        ("neginf", neginf, ["rec", "mp0"], al),
        ("late_max", late, ["rec", "t2"], al),
        ("levels", levels, ["rec", "mp1"], al),
        ("zero_cut", zero_cut, ["rec"], [3]),
        ("all_negative", lambda T: shaped(T, V, g) - 40.0, ["rec", "t07"], [1, 6]),
        ("kept-1", kept(cap - 1, 2.0), ["rec"], [1, 6]),
        ("kept", kept(cap, 2.0), ["rec"], al),
        ("kept+1", kept(cap + 1, 2.0), ["rec"], al),
        ("kept+1_flat", kept(cap + 1, 0.0), ["rec", "mp1"], [1, 3]),
        ("kept_2x", kept(2 * cap, 2.0), ["rec"], [3]),
        ("flat", lambda T: torch.full((T, V), 1.25), ["rec", "mp1"], [1, 3]),
        ("flat_noise", lambda T: torch.randn(T, V, generator=g) * 0.01, ["rec", "t13_mp0"], [3, 6]),
        ("shaped", lambda T: shaped(T, V, g), ["rec", "t07", "t13_mp0", "mp0", "mp1", "t2"], [3]),
        ("mixed_lanes", lambda T: shaped(T, V, g), [("greedy", "rec"), ("rec", "greedy"), ("t07", "t2")], [2, 6]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vc", type=int, default=131072)
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--rows", type=int, nargs="*", default=None, help="row counts instead of the cases' own")
    ap.add_argument("--draws", type=int, default=1, help="repeats per case with new positions (new random draws)")
    ap.add_argument("--real", type=int, default=0, help="real-row tiles of 6 rows (lg1 decode rows, then n23 rows)")
    ap.add_argument("--real-rows", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2, help="NX1: lanes for row counts it divides (else 2 or 1, as before)")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_argmax as HA
    from models.demos.blackhole.nc95.tt.fused import head_sample as HS

    D, Vc, V = ttnn.DRAM_MEMORY_CONFIG, a.vc, 2 * a.vc
    g = torch.Generator().manual_seed(a.seed)

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=D)

    def u32(words, n):
        v = [((int(x) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000 for x in words] + [0] * (n - len(words))
        return dev(torch.tensor(v, dtype=torch.int32).view(1, 1, 1, n), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def i32(x):
        return dev(torch.tensor([x], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    def bits(t):
        return ttnn.to_torch(t).float().contiguous().view(torch.int32)

    def tile(t):
        """all of a tile, with what lies behind the tensor's rows and columns"""
        return bits(ttnn.reshape(t, ttnn.Shape([1, 1, 32, 32]), ttnn.Shape([1, 1, 32, 32])))

    def logits(x):
        T = x.shape[0]
        full = torch.full((1, 1, 32, Vc), float("nan"))
        full[0, 0, :T] = x
        return ttnn.reshape(dev(full), ttnn.Shape([1, 1, T, Vc]), ttnn.Shape([1, 1, 32, Vc]))

    def law(W, p, pos, row, card, dom, probe=-1):
        """the 32 numbers of an output row: a draw from a card's weights W, and the weight of the column `probe`"""
        s, at = S.card_draw(W, p.seed, pos, row, card, a.cores, *dom[:2])
        w, x = int(W[at]) if s else 0, int(W[probe]) if 0 <= probe < Vc else 0
        return [0, card * Vc + at, *(h for v in (s, w, x) for h in (v & 0xFFFFFF, v >> 24))]

    def differ(got, want):
        """rows of a card's tile that aren't these numbers; -0 is no 0"""
        full = torch.zeros(32, 32, dtype=torch.float32)
        full[: len(want), : len(want[0])] = torch.tensor(want, dtype=torch.float64).float()
        return (got.reshape(32, 32) != full.view(torch.int32)).any(-1).nonzero().flatten().tolist()

    ar = [dev(torch.arange(c * Vc, (c + 1) * Vc, dtype=torch.float32).view(1, 1, 1, Vc)) for c in range(2)]
    todo = [(n, f, ps, T) for n, f, pss, Ts in cases(Vc, a.cores, KEPT, g) if not a.only or n in a.only
            for ps in pss for T in (a.rows or Ts)]
    if a.real:
        assert V == 262144
        rows = torch.load(LG1, weights_only=False, mmap=True)["decode"]
        n23 = torch.stack([r["dec"] for r in torch.load(N23, weights_only=False)["rows"]])
        for i in range(a.real):
            src = n23 if i % 4 == 3 else rows
            idx = torch.randint(0, src.shape[0], (a.real_rows,), generator=g)
            todo.append((f"real{i}" + ("_n23" if i % 4 == 3 else "_lg1"), (lambda T, s=src, j=idx: s[j].float()), "rec", a.real_rows))
    res = {"args": vars(a), "load": os.getloadavg(), "results": []}
    bad, draws, t0 = 0, 0, time.time()
    try:
        for name, fn, ps, T in todo:
            g.manual_seed(zlib.crc32(f"{a.seed} {name} {ps} {T}".encode()))  # a case is the same without the others
            x = fn(T).float()
            B = a.lanes if T % a.lanes == 0 else (2 if T % 2 == 0 else 1)
            Rr = T // B
            K = max(1, Rr - 1)
            pn = [ps[l % len(ps)] for l in range(B)] if isinstance(ps, tuple) else [ps] * B
            pv = [PARAMS[n] for n in pn]
            words = sum((p.words() for p in pv), [])
            sp = u32(words, 64)
            lg = [logits(x[:, c * Vc : (c + 1) * Vc]) for c in range(2)]
            xb = S.f32_bits(x.numpy())
            Wf = [S.weights(xb[t], int(xb[t][int(x[t].argmax())]), pv[t // Rr]) if not pv[t // Rr].greedy
                  else np.zeros(V, np.int64) for t in range(T)]
            for rep in range(a.draws):
                p0 = [int(torch.randint(0, 1 << 20, (1,), generator=g)) for _ in range(B)]
                pos = [i32(p) for p in p0]
                drafts = []  # half the time a kept column (a probe weight), else any
                for l in range(B):
                    for j in range(K):
                        nz = np.nonzero(Wf[l * Rr + min(j, Rr - 1)])[0]
                        kept = len(nz) and int(torch.randint(0, 2, (1,), generator=g))
                        drafts.append(int(nz[int(torch.randint(0, len(nz), (1,), generator=g))]) if kept
                                      else int(torch.randint(0, V, (1,), generator=g)))
                npick = int(torch.randint(0, K, (1,), generator=g))
                dr = u32(drafts + [0] * (31 - len(drafts)) + [npick], 32)
                acc = [int(torch.randint(0, K, (1,), generator=g)) for _ in range(B)]  # every lane rejects a draft
                valid = [(rep + l) % 2 for l in range(B)]
                q = x[[l * Rr + j for l in range(B) for j in range(min(K, Rr))]] if Rr > 1 else x[:B]
                q = q + torch.where(torch.isfinite(q), torch.randn(q.shape, generator=g) * 0.7, torch.zeros(()))
                qrow = torch.zeros(2, 1, 1, 32, Vc)
                qw, Wq = [0] * 64, []
                for i in range(q.shape[0]):
                    p = pv[i // K]
                    qm = q[i].max()
                    qmb = int(S.f32_bits(qm.reshape(1).numpy())[0])
                    Wq.append(S.weights(S.f32_bits(q[i].numpy()), qmb, p) if not p.greedy else np.zeros(V, np.int64))
                    sq = int(Wq[-1].sum())
                    qw[8 * i : 8 * i + 5] = [valid[i // K], sq & 0xFFFFFFFF, sq >> 32, 0, qmb]
                    for c in range(2):
                        qrow[c, 0, 0, i] = q[i, c * Vc : (c + 1) * Vc]
                qcd, qb, ab = [dev(qrow[c]) for c in range(2)], u32(qw, 64), u32(acc, 32)
                bad_rows = {}

                def check(what, c, t, want):
                    if wrong := differ(tile(t), want):
                        bad_rows[f"{what}, card {c}"] = wrong

                pr = [HA.run(lg[c], ar[c]) for c in range(2)]
                for c in range(2):
                    top = [int((sl == sl.max()).nonzero()[0]) for sl in x[:, c * Vc : (c + 1) * Vc]]
                    check("pair", c, pr[c], [[float(x[t, c * Vc + i]) + 0.0, c * Vc + i] for t, i in enumerate(top)])
                pair = dev(torch.cat([ttnn.to_torch(p) for p in pr], 0))
                st = [HS.rows(lg[c], pair, sp, dr, ar[c], pos, B=B, R=Rr, K=K, probe=True, cores=a.cores) for c in range(2)]
                for c in range(2):
                    check("rows", c, st[c], [law(Wf[t][c * Vc : (c + 1) * Vc], pv[t // Rr], p0[t // Rr] + t % Rr + 1, t % Rr, c, S.DOMS["tgt"],
                                                 drafts[t // Rr * K + t % Rr] - c * Vc if t % Rr < K else -1) for t in range(T)])
                draws += 2 * T
                if Rr > 1:
                    stats = dev(torch.cat([ttnn.to_torch(s) for s in st], 0))
                    rs = [HS.residual(lg[c], pair, sp, dr, ar[c], pos, B=B, R=Rr, K=K, qc=qcd[c], abuf=ab, qbuf=qb, stats=stats, cores=a.cores) for c in range(2)]
                    left = []
                    for l in range(B):
                        Wp, i = Wf[l * Rr + acc[l]], l * K + acc[l]
                        q_ = Wq[i] if valid[l] else None
                        left.append(np.zeros(V, np.int64) if pv[l].greedy else S.residual_weights(Wp, q_, int(Wp.sum()), int(q_.sum()) if valid[l] else 0, drafts[i]))
                    for c in range(2):
                        check("residual", c, rs[c], [law(left[l][c * Vc : (c + 1) * Vc], pv[l], p0[l] + acc[l] + 1, 0, c, S.DOMS["res"]) for l in range(B)])
                else:
                    qo = [dev(torch.zeros(1, 1, 32, Vc)) for _ in range(2)]
                    ds = [HS.rows(lg[c], pair, sp, dr, ar[c], pos, B=B, R=1, K=K, draft=True, qc=qo[c], cores=a.cores) for c in range(2)]
                    for c in range(2):
                        check("draft", c, ds[c], [law(Wf[l][c * Vc : (c + 1) * Vc], pv[l], p0[l] + (1 if npick == 0 else 2), 0, c, S.DOMS["drf"]) for l in range(B)])
                        kept = torch.zeros(32, Vc)
                        kept[[l * K + npick for l in range(B)]] = x[:, c * Vc : (c + 1) * Vc]
                        if not torch.equal(bits(qo[c]).reshape(32, Vc), kept.contiguous().view(torch.int32)):
                            bad_rows[f"qcache, card {c}"] = True
                ok = not bad_rows
                bad += not ok
                r_ = {"case": name, "params": pn, "T": T, "B": B, "rep": rep, "ok": ok, "acc": acc, "valid": valid,
                      "max_per_core": max(int((w.reshape(2 * a.cores, -1) > 0).sum(1).max()) for w in Wf)}
                if not ok:
                    r_["bad"] = bad_rows
                res["results"].append(r_)
                print("CASE", json.dumps(r_), f"{time.time() - t0:.0f}s", flush=True)
                for t in [*pos, dr, *qcd, qb, ab]:
                    ttnn.deallocate(t)
            for t in lg:
                ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
        res.update(ok=not bad and len(res["results"]) == len(todo) * a.draws, bad=bad, draws=draws, wall_s=time.time() - t0, load_end=os.getloadavg())
        open(a.out, "w").write(json.dumps(res, indent=1) + "\n")
    print("RESULT", "ALL OK" if not bad and len(res["results"]) else "BAD", len(res["results"]), "cases", bad, "bad", draws, "draws", flush=True)
    raise SystemExit(1 if bad or not res["results"] else 0)


if __name__ == "__main__":
    main()
