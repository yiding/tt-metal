# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Does a kernel of the sampler use rows of the logits or of the draft laws (qcache) that hold nothing? One device, simulator or card.

Rows without data, as the server has them: rows T to 31 of the logits' tiles, which head_unshard leaves as they were allocated, and
of qcache every row but that of a lane's rejected draft with a law (samp_ctl's qbuf slot is valid). They are filled with 0, and then
with each of --fills; head_argmax, head_sample's rows, residual and draft forms run on them, each on the outputs of the one before.
All output tiles, their unused rows too, must be those with 0, bit for bit. The logits and qcache must stay as they are, but for the
rows that a draft call writes: those must be the logits' rows, and the fill must still be around them.

  nan    0x7FC00000. As an integer it is above every number, so that a maximum would take it
  -nan   0xFFC00000. Below every number, and greater than every number if the sign is forgotten
  -inf   a token that isn't permitted: weight 0. A sum that has read it doesn't show it, a row that is taken for another one does
  big    3e38: finite, so that a maximum, a weight and a sum would all show it

Forms: those of the server, --lanes 1 to 4 with 1 row (plain and draft, both picks) and 3 rows (verify), k = 2, all places of a lane's
draft laws (qbase), accepted 0, 1 or all drafts, with laws and without.

Control: the same with a row that is used filled with nan, the last one of the logits and the rejected draft's in qcache. The check
must notice each. "missed" counts those that it didn't.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/stale_rows_check.py --vc 4096 --cores 4 --out x.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.i3_check import PARAMS, shaped
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

FILLS = {"0": 0, "nan": 0x7FC00000, "-nan": 0xFFC00000, "-inf": 0xFF800000, "big": 0x7F61B1E6}
K = 2
MIXES = (("rec",) * 4, ("t07", "greedy", "mp0", "rec"))  # each lane's parameters


def signed(x):
    return ((int(x) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000


def with_rows(rows, at, fill):
    """rows [n, V] (fp32) as the rows `at` of a 32-row tile row, the others with the bits `fill`"""
    x = torch.full((32, rows.shape[1]), signed(fill), dtype=torch.int32)
    x[list(at)] = rows.contiguous().view(torch.int32)
    return x.view(torch.float32)


def used_laws(accepted, valid, qbase):
    """rows of qcache that a residual call needs: {lane: row}"""
    return {l: qbase + l * K + a for l, (a, v) in enumerate(zip(accepted, valid)) if a < K and v}


def compare(base, got):
    return [k for k in base if not torch.equal(base[k], got[k])]


class Bench:
    def __init__(self, mesh, vc, cores, seed):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import head_argmax, head_sample

        self.ttnn, self.mesh, self.HA, self.HS, self.vc, self.cores = ttnn, mesh, head_argmax, head_sample, vc, cores
        self.g = torch.Generator().manual_seed(seed)
        self.ar = [self.dev(torch.arange(c * vc, (c + 1) * vc, dtype=torch.float32).view(1, 1, 1, vc)) for c in range(2)]

    def dev(self, x, dtype=None, layout=None):
        t = self.ttnn
        return t.from_torch(x.contiguous(), dtype=dtype or t.float32, layout=layout or t.TILE_LAYOUT, device=self.mesh, memory_config=t.DRAM_MEMORY_CONFIG)

    def words(self, words, n):
        v = torch.tensor([signed(x) for x in words] + [0] * (n - len(words)), dtype=torch.int32).view(1, 1, 1, n)
        return self.dev(v, self.ttnn.uint32, self.ttnn.ROW_MAJOR_LAYOUT)

    def tiles(self, x, rows=None):
        """[32, V] on the device; rows: a tensor of so many, the rest is padding"""
        t = self.dev(x.view(1, 1, 32, -1))
        whole = self.ttnn.Shape([1, 1, 32, x.shape[1]])
        return t if rows is None else self.ttnn.reshape(t, self.ttnn.Shape([1, 1, rows, x.shape[1]]), whole)

    def bits(self, t):
        """all 32 rows and all columns of the tiles"""
        whole = self.ttnn.Shape([1, 1, 32, -(-int(tuple(t.shape)[-1]) // 32) * 32])
        return self.ttnn.to_torch(self.ttnn.reshape(t, whole, whole)).float().contiguous().view(torch.int32).reshape(32, -1)

    def chain(self, c, fill, lg_plant=None, qc_plant=None):
        """all calls of case c with the unused rows filled: {what: bits}. *_plant: this row gets nan, too"""
        ttnn, HS, B, Rr, vc = self.ttnn, self.HS, c["B"], c["R"], self.vc
        T, out, keep = B * Rr, {}, []

        def poison(x, row):
            x = x.clone()
            if row is not None:
                x.view(torch.int32)[row] = signed(FILLS["nan"])
            return x

        half = lambda x, card: x[:, card * vc : (card + 1) * vc]  # noqa: E731
        hosts = [poison(with_rows(half(c["x"], i), range(T), fill), lg_plant) for i in range(2)]
        lg = [self.tiles(h, T) for h in hosts]
        pr = [self.HA.run(lg[i], self.ar[i], cores=self.cores) for i in range(2)]
        pair = self.dev(torch.cat([ttnn.to_torch(p) for p in pr], 0))
        common = lambda i, dr: (lg[i], pair, c["sp"], dr, self.ar[i], c["pos"])  # noqa: E731
        st = [HS.rows(*common(i, c["drafts"]), B=B, R=Rr, K=K, probe=Rr > 1, cores=self.cores, qbase=c["qbase"]) for i in range(2)]
        for i in range(2):
            out[f"pair {i}"], out[f"rows {i}"] = self.bits(pr[i]), self.bits(st[i])
        keep += [*lg, *pr, pair, *st]
        if Rr > 1:
            rows = used_laws(c["accepted"], c["valid"], c["qbase"])
            laws = [poison(with_rows(half(c["q"], i)[list(rows)], rows.values(), fill), qc_plant) for i in range(2)]
            qc = [self.tiles(x) for x in laws]
            stats = self.dev(torch.cat([ttnn.to_torch(s) for s in st], 0))
            rs = [HS.residual(*common(i, c["drafts"]), B=B, R=Rr, K=K, qc=qc[i], abuf=c["abuf"], qbuf=c["qbuf"], stats=stats, cores=self.cores,
                              qbase=c["qbase"]) for i in range(2)]
            for i in range(2):
                out[f"residual {i}"] = self.bits(rs[i])
                out[f"qcache unchanged {i}"] = self.bits(qc[i]) == laws[i].contiguous().view(torch.int32)
            keep += [*qc, stats, *rs]
        else:
            for n in range(K):
                old = with_rows(torch.zeros(0, vc), [], fill)
                qc, dr = [self.tiles(old) for _ in range(2)], self.words([0] * 31 + [n], 32)
                ds = [HS.rows(*common(i, dr), B=B, R=1, K=K, draft=True, qc=qc[i], cores=self.cores, qbase=c["qbase"]) for i in range(2)]
                for i in range(2):
                    want = with_rows(half(c["x"], i), [c["qbase"] + l * K + n for l in range(B)], fill).contiguous().view(torch.int32)
                    out[f"draft {n} {i}"], out[f"qcache as said {n} {i}"] = self.bits(ds[i]), self.bits(qc[i]) == want
                keep += [*qc, dr, *ds]
        for i in range(2):
            out[f"logits unchanged {i}"] = self.bits(lg[i]) == hosts[i].contiguous().view(torch.int32)
        for t in keep:
            ttnn.deallocate(t)
        return out

    def case(self, B, Rr, qbase, accepted, valid, mix):
        g, V, T = self.g, 2 * self.vc, B * Rr
        x, q = shaped(T, V, g), shaped(B, V, g)
        params = [PARAMS[n] for n in mix[:B]]
        slots = [0] * 64
        for l in range(B):
            if accepted[l] < K:
                q[l] = x[l * Rr + min(accepted[l], Rr - 1)] + torch.randn(V, generator=g) * 0.7
                top = int(S.f32_bits(q[l].max().reshape(1).numpy())[0])
                s = 0 if params[l].greedy else int(S.weights(S.f32_bits(q[l].numpy()), top, params[l]).sum())
                at = 8 * (qbase + l * K + accepted[l])
                slots[at : at + 5] = [valid[l], s & 0xFFFFFFFF, s >> 32, 0, top]
        drafts = [int(x[min(l * Rr + j, T - 1)].topk(5).indices[j + 1]) for l in range(B) for j in range(K)]
        positions = [torch.tensor([int(torch.randint(0, 1 << 20, (1,), generator=g))], dtype=torch.int32) for _ in range(B)]
        return {"B": B, "R": Rr, "qbase": qbase, "accepted": accepted, "valid": valid, "x": x, "q": q,
                "sp": self.words(sum((p.words() for p in params), []), 64), "qbuf": self.words(slots, 64), "abuf": self.words(accepted, 32),
                "drafts": self.words(drafts + [0] * (31 - len(drafts)) + [1], 32),
                "pos": [self.dev(p, self.ttnn.int32, self.ttnn.ROW_MAJOR_LAYOUT) for p in positions]}

    def free(self, c):
        for t in (c["sp"], c["qbuf"], c["abuf"], c["drafts"], *c["pos"]):
            self.ttnn.deallocate(t)


def held(out):
    """the comparisons that `chain` made itself: names of those that failed"""
    return [k for k, v in out.items() if v.dtype == torch.bool and not bool(v.all())]


def forms(lanes):
    """(B, R, qbase, accepted, valid, mix)"""
    for B in lanes:
        for mix in MIXES:
            yield B, 1, 0, [0] * B, [1] * B, mix
            yield B, 3, 0, [l % 2 for l in range(B)], [1] * B, mix
            yield B, 3, 0, [(l + 1) % 3 for l in range(B)], [l % 2 for l in range(B)], mix  # all accepted, no law
    if 1 in lanes:
        for lane in (1, 2, 3):
            yield 1, 1, lane * K, [0], [1], MIXES[0]
            yield 1, 3, lane * K, [lane % 2], [1], MIXES[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vc", type=int, default=131072)
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--fills", nargs="*", default=["nan", "-nan", "-inf", "big"], choices=list(FILLS))
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    res, t0 = {"args": vars(a), "cases": [], "ok": False}, time.time()
    try:
        b = Bench(mesh, a.vc, a.cores, a.seed)
        for form in forms(a.lanes):
            c = b.case(*form)
            T, laws = c["B"] * c["R"], used_laws(c["accepted"], c["valid"], c["qbase"]) if c["R"] > 1 else {}
            base = b.chain(c, FILLS["0"])
            r = {"B": c["B"], "R": c["R"], "qbase": c["qbase"], "accepted": c["accepted"], "valid": c["valid"], "mix": form[-1][: c["B"]], "bad": {}, "missed": []}
            if bad := held(base):
                r["bad"]["0"] = bad
            for f in a.fills:
                got = b.chain(c, FILLS[f])
                if bad := sorted({*compare(base, got), *held(got)}):
                    r["bad"][f] = bad
            if not a.no_control:
                if not any(k.startswith("pair") for k in compare(base, b.chain(c, FILLS["0"], lg_plant=T - 1))):
                    r["missed"].append("logits")
                used = [row for l, row in laws.items() if form[-1][l] != "greedy"]  # a greedy lane has no residual
                if used and not any(k.startswith("residual") for k in compare(base, b.chain(c, FILLS["0"], qc_plant=used[-1]))):
                    r["missed"].append("qcache")
                r["controls"] = 1 + bool(used)
            b.free(c)
            res["cases"].append(r)
            print("CASE", json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
        res["ok"] = bool(res["cases"]) and not any(r["bad"] or r["missed"] for r in res["cases"])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", len(res["cases"]), "cases,", len(a.fills), "fills", flush=True)
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
