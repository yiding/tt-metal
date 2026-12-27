# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N31 check: the column-chunked DRAM-sharded head (tt/head.ChunkedHead + fused/head_unshard) against the interleaved
head, one device (simulator or card), one card's head [3072, Vc] bf8 with random weights. Per spec and row count:

  logits      rows < T of lg bitwise the interleaved ttnn.matmul's (T > 32: the rebuilt interleaved program)
  argmax      head_argmax.run pairs identical
  rows        head_sample.rows (plain / verify probe rows, R = T) and draft rows (+ qcache copy) identical
  residual    head_sample.residual (B lanes, R = T / B) identical, every lane at a random rejection row

The DRAM under the head's lg is poisoned first (a freed NaN / junk tensor of the same size), so a consumer reading a
row >= T would differ.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n31_head_check.py \
        --specs 16:16:r2w2 --rows 1 3 6 --out x.json
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--specs", nargs="*", default=["16:16:r2w2"])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--lanes", type=int, nargs="*", default=None, help="B per row count (default: 2 if T even else 1)")
    ap.add_argument("--vc", type=int, default=131072)
    ap.add_argument("--no-consumers", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--rank", type=int, default=2, help="weight rank (2 = the model's W['head'] [K, Vc])")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import head as H
    from models.demos.blackhole.nc95.tt import mmcfg
    from models.demos.blackhole.nc95.tt.fused import head_argmax, head_sample

    D = ttnn.DRAM_MEMORY_CONFIG
    ck = R.compute_configs(mesh)["hifi4"]
    k, vc = 3072, a.vc
    g = torch.Generator().manual_seed(a.seed)
    res = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg(), "args": vars(a),
           "sim": bool(os.environ.get("TT_METAL_SIMULATOR")), "results": []}
    bad = 0

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=D)

    def u32(words, n):
        v = [0] * n
        for i, x in enumerate(words):
            v[i] = ((int(x) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
        return dev(torch.tensor(v, dtype=torch.int32).view(1, 1, 1, n), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def i32(x):
        return dev(torch.tensor([x], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    def host(t):
        return ttnn.to_torch(t).float()

    def poison(T):
        junk = torch.full((1, 1, T, vc), float("nan"))
        junk[..., ::7] = 3.0e38
        t = dev(junk)
        addr = t.buffer_address()
        ttnn.deallocate(t)
        return addr

    wt = torch.randn(1, 1, k, vc, generator=g) * 0.05
    w_ref = ttnn.from_torch(wt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=D)
    ar = dev(torch.arange(vc, dtype=torch.float32).view(1, 1, 1, vc))
    params = [S.RECOMMENDED, S.SamplingParams(temperature=0.7, min_p=0.05, seed=12345678901234)]
    try:
        for spec in a.specs:
            w = ttnn.from_torch(wt.reshape(*([1] * (a.rank - 2)), k, vc), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=D)
            head = H.ChunkedHead(w, spec)
            for i, T in enumerate(a.rows):
                B = a.lanes[i] if a.lanes else (2 if T % 2 == 0 and T > 1 else 1)
                Rr = T // B
                row = {"spec": spec, "rows": T, "B": B}
                x = dev((torch.randn(1, 1, T, k, generator=g) * 1.0).to(torch.bfloat16), ttnn.bfloat16)
                pc = mmcfg.linear_config(x, w_ref) if T > 32 else None  # as Ops.linear's interleaved path
                ref = ttnn.matmul(x, w_ref, dtype=ttnn.float32, memory_config=D, compute_kernel_config=ck, program_config=pc)
                junk_addr = poison(T)
                got = head(x, ttnn.float32, ck)
                row["poison_under_lg"] = got.buffer_address() == junk_addr
                hr, hg = host(ref), host(got)
                row["logits_bitwise"] = bool(torch.equal(hr.view(torch.int32), hg.view(torch.int32)))
                row["logits_max_abs"] = float((hr - hg).abs().max())
                ok = row["logits_bitwise"]
                if not a.no_consumers and T <= 16:
                    pr, pg = head_argmax.run(ref, ar), head_argmax.run(got, ar)
                    row["argmax_same"] = bool(torch.equal(host(pr), host(pg)))
                    ok &= row["argmax_same"]
                    K = max(1, Rr - 1)
                    words = []
                    for l in range(B):
                        words += params[l % 2].words()
                    sp = u32(words, 64)
                    drafts = [int(torch.randint(0, vc, (1,), generator=g)) for _ in range(B * K)]
                    dr = u32(drafts + [0] * (31 - len(drafts)) + [0], 32)
                    pos = [i32(int(torch.randint(0, 100000, (1,), generator=g))) for _ in range(B)]
                    o = [head_sample.rows(t, p, sp, dr, ar, pos, B=B, R=Rr, K=K, probe=True) for t, p in ((ref, pr), (got, pg))]
                    row["rows_same"] = bool(torch.equal(host(o[0]), host(o[1])))
                    ok &= row["rows_same"]
                    posd = [i32(int(torch.randint(0, 100000, (1,), generator=g))) for _ in range(T)]
                    qcs = [dev(torch.zeros(1, 1, 32, vc)) for _ in range(2)]
                    o = [head_sample.rows(t, p, sp, dr, ar, posd, B=T, R=1, K=K, draft=True, qc=q) if T <= 16 and T * K <= 8 else None
                         for t, p, q in ((ref, pr, qcs[0]), (got, pg, qcs[1]))]
                    if o[0] is not None:
                        row["draft_same"] = bool(torch.equal(host(o[0]), host(o[1])))
                        row["qcache_same"] = bool(torch.equal(host(qcs[0]), host(qcs[1])))
                        ok &= row["draft_same"] and row["qcache_same"]
                    if Rr == K + 1:
                        st = o_rows = [head_sample.rows(t, p, sp, dr, ar, pos, B=B, R=Rr, K=K, probe=True)
                                       for t, p in ((ref, pr), (got, pg))]
                        acc = [int(torch.randint(0, K, (1,), generator=g)) for _ in range(B)]
                        qwords = [0] * 64
                        for l in range(B):
                            for j in range(K):
                                qwords[(l * K + j) * 8: (l * K + j) * 8 + 5] = [0, 0, 0, 0, 0]  # q invalid: point mass
                        qb, ab = u32(qwords, 64), u32(acc, 32)
                        qc0 = dev(torch.zeros(1, 1, 32, vc))
                        o = [head_sample.residual(t, p, sp, dr, ar, pos, B=B, R=Rr, K=K, qc=qc0, abuf=ab, qbuf=qb, stats=s)
                             for t, p, s in ((ref, pr, st[0]), (got, pg, st[1]))]
                        row["residual_same"] = bool(torch.equal(host(o[0]), host(o[1])))
                        row["residual_tokens"] = host(o[1]).reshape(-1, 16)[:B, 1].tolist()
                        ok &= row["residual_same"]
                        del o_rows
                row["ok"] = bool(ok)
                bad += not ok
                print("ROW", json.dumps(row), flush=True)
                res["results"].append(row)
                for t in (x, ref, got):
                    ttnn.deallocate(t)
            for c in head.chunks:
                ttnn.deallocate(c)
    finally:
        R.close_mesh(mesh)
        res["bad"], res["ok"] = bad, not bad and len(res["results"]) == len(a.specs) * len(a.rows)
        res["load_end"] = os.getloadavg()
        open(a.out, "w").write(json.dumps(res, indent=1) + "\n")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
