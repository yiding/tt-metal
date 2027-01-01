# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The attention kernel (tt/fused/sparse_attend) alone against float64, on made-up rows; one device, a card or the simulator.

16 rows that share a pool, with heads from flat to sharp scores and lists of 0 to 2048 keys. Before each run all free L1 is NaN, as are the output's
memory, the padding rows of q and the pool's rows that no list has.
- right: each row alone, each head's relative error against what the kernel's arithmetic gives: `judge`. 0 for a row without keys
- same: the same bits with 2 to 16 rows, in other orders, other calls and again
- padding: the output's other rows are 0, all bits
- finite: NaN and infinity in the query of one head stay in that row and head, and show there

What a right kernel's error is made of: the output in bf16 (0.17 % of a head, all of the error in most heads), and the FPU's sums of products, which are
off at random by SCORES of the sum of the products' sizes, here as in ttnn.matmul, from which SCORES was measured. That sum / 16 is 19 in real heads
(median), 36 (99 %) and 50 (most); the heads here go from 10 to 55, with a few at 84 and some flat ones.

    python models/demos/blackhole/nc95/tools/sparse_attend_check.py --out x.json [--rows 1 --parts right]
"""

import argparse
import json
import sys

PARTS = ("right", "same", "finite")
KEYS = [2048, 1, 2048, 0, 2000, 129, 128, 127, 33, 2048, 2047, 65, 32, 31, 2048, 1024]
POOL = 6144  # rows; the last 1024 are in no list
SCORES = 3.5e-5  # the largest of 48 heads, made up and real: 2.8e-5 to 3.5e-5
P = 2.0**-11 / 3**0.5  # the weights have 10 bits behind the first one
SIGMAS = 4  # a head's limit: random noise on the host came to 0.92 of it, in 5760 heads
MEAN = 1.02  # the limit for the mean over all heads of error / predicted error; on the host 0.955 to 0.978, and 1.04 with 1.5 times the noise


def rows(seed: int):
    """q [16, 2048], the pool [POOL, 512] and ids [16, 2048]"""
    import torch

    g = torch.Generator().manual_seed(seed)
    sharp = torch.tensor([1, 1.5, 2, 2.7, 3.4, 4, 4.7, 5.3]).repeat(16, 1)
    sharp[2::5, 0] = 0.1
    sharp[0::5, 7] = 8
    q = (torch.randn(16, 8, 256, generator=g) * sharp[:, :, None]).reshape(16, 2048).to(torch.bfloat16)
    pool = torch.randn(POOL, 512, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(POOL - 1024, generator=g)[:2048] for _ in KEYS]).to(torch.int32)
    for r, n in enumerate(KEYS):
        ids[r, n:] = -1
    return q, pool, ids


def judge(q, kv, out):
    """Of each head: the relative error of out against float64, the predicted one (rms), and the limit"""
    import torch

    k, v, out = kv[:, 256:].double(), kv[:, :256].double(), out.double().reshape(8, 256)
    products = torch.einsum("hd,kd->hkd", q.double().reshape(8, 256), k) / 16
    w, size = products.sum(-1).softmax(-1), products.abs().sum(-1)
    exact = w @ v
    norm = exact.norm(dim=-1)
    far = (v[None] - exact[:, None]).pow(2).sum(-1)
    noise2 = (w**2 * ((SCORES * size) ** 2 + P**2) * far).sum(-1) / norm**2
    bf16 = (exact.to(torch.bfloat16).double() - exact).norm(dim=-1) / norm
    return (out - exact).norm(dim=-1) / norm, (bf16**2 + noise2).sqrt(), ((1.1 * bf16) ** 2 + SIGMAS**2 * noise2).sqrt()



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="*", default=list(PARTS), choices=PARTS)
    ap.add_argument("--rows", type=int, default=16, help="right: only the first ones")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA

    nan = float("nan")
    q, pool, ids = rows(a.seed)
    pool[POOL - 1024 :] = nan
    g = torch.Generator().manual_seed(a.seed)
    mesh, bad = ttnn.open_mesh_device(ttnn.MeshShape(1, 1)), []
    size = mesh.compute_with_storage_grid_size()
    cores = int(size.x) * int(size.y)

    def say(name, ok, more=""):
        print("ok   " if ok else "WRONG", name, more, flush=True)
        if not ok:
            bad.append(name)

    def up(x, dtype, layout):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def dirty():
        ts = [ttnn.from_torch(torch.full((1, 1, 32 * cores * 8, 256), nan), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                              memory_config=ttnn.L1_MEMORY_CONFIG) for _ in range(5)]
        for t in ts:
            ttnn.deallocate(t)

    def run(q, ids, calls=None):
        R = len(q)
        calls = calls or [min(4, R - i) for i in range(0, R, 4)]
        full = torch.full((32, 2048), nan, dtype=torch.bfloat16)
        full[:R] = q
        tq = ttnn.reshape(up(full[None, None], ttnn.bfloat16, ttnn.TILE_LAYOUT), ttnn.Shape([1, 1, R, 2048]), ttnn.Shape([1, 1, 32, 2048]))
        tk = up(pool[None, None], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        at = [sum(calls[:i]) for i in range(len(calls))]
        ti = [up(ids[r : r + n][None, None], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) for r, n in zip(at, calls)]
        dirty()
        # The output takes the memory that this leaves
        ttnn.deallocate(up(torch.full((1, 1, 32, 2048), nan), ttnn.bfloat16, ttnn.TILE_LAYOUT))
        o = SA.attend_lanes(tq, ti, tk, 8, list(zip(at, calls)))
        got = o.cpu().to_torch_with_padded_shape()[0, 0].to(torch.bfloat16)
        for t in (o, tq, tk, *ti):
            ttnn.deallocate(t)
        if int(got[R:].contiguous().view(torch.int16).abs().max()) != 0:
            say(f"padding of {R} rows", False)
        return got[:R]

    def same(x, y):
        return torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))

    try:
        n = a.rows if a.parts == ["right"] else 16
        alone = [run(q[r : r + 1], ids[r : r + 1])[0] for r in range(n)]
        if "right" in a.parts:
            ratios = []
            for r in range(n):
                if KEYS[r] == 0:
                    say(f"row {r}, no keys: 0", same(alone[r], torch.zeros(2048, dtype=torch.bfloat16)))
                    continue
                err, rms, limit = judge(q[r], pool[ids[r, : KEYS[r]].long()], alone[r])
                h = int((err - limit).argmax())
                ratios += [float(e / p) for e, p in zip(err, rms) if p > 0]
                say(f"row {r}, {KEYS[r]} keys", bool((err <= limit).all()), f"errors up to {100 * err.max():.3f} %; nearest to its limit: head {h}, {100 * err[h]:.3f} of {100 * limit[h]:.3f} %")
            if ratios:
                mean = sum(ratios) / len(ratios)
                say("all heads", mean <= MEAN, f"mean of error / predicted error {mean:.3f}, at most {MEAN}")
        if "same" in a.parts:
            for R in (2, 3, 4, 6, 7, 9, 12, 13, 16):
                o = run(q[:R], ids[:R])
                say(f"{R} rows as alone", all(same(o[r], alone[r]) for r in range(R)))
            for s, calls in enumerate((None, [1, 5, 4, 6], [6, 6, 3, 1])):
                p = torch.randperm(16, generator=g)
                o = run(q[p], ids[p], calls)
                say(f"16 rows in another order, calls {calls}", all(same(o[i], alone[int(p[i])]) for i in range(16)))
            say("5 repeats", all(same(run(q[:9], ids[:9]), torch.stack(alone[:9])) for _ in range(5)))
        if "finite" in a.parts:
            for what in (nan, float("inf"), float("-inf")):
                x = q[:3].clone()
                x[0, 2 * 256 + 9] = what
                o = run(x, ids[:3])
                heads = [not bool(torch.isfinite(h).all()) for h in o[0].reshape(8, 256)]
                say(f"{what} in the query of head 2", heads == [h == 2 for h in range(8)] and all(same(o[r], alone[r]) for r in (1, 2)), heads)
    finally:
        ttnn.close_mesh_device(mesh)
        json.dump({"args": vars(a), "bad": bad}, open(a.out, "w"))
    print(f"FAILED {bad}" if bad else "RESULT OK")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
