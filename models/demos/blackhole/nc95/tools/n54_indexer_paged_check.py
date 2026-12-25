# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 check (a) (simulator x2 or a card): `indexer_score_dsa` page-table mode at key_compression_ratio 1 with
seq_shard_axes=[0] (nc95's prefill call) against today's flat call on the first W rows of a contiguous IK cache.

The same keys are laid out twice: flat [1, 1, S, 128] (the lane's logical rows) and in a block pool [NB, 1, bs, 128]
through a PERMUTED page table whose rows interleave two lanes' blocks (never the identity). The chunk crosses a block
boundary. Every case must be bitwise equal (all W output columns, the -inf ones included). Negative control: one
swapped table entry must make the output differ.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n54_indexer_paged_check.py --out r.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

IH, IHD = 4, 128


def tables(nblocks_per_lane: int, lanes: int, seed: int) -> tuple[list[list[int]], int]:
    """Permuted, lane-interleaved block ids (block 0 = null, never used); returns (rows, pool blocks)."""
    g = torch.Generator().manual_seed(seed)
    n = nblocks_per_lane * lanes
    perm = (torch.randperm(n, generator=g) + 1).tolist()
    rows = [perm[l::lanes] for l in range(lanes)]  # lane l takes every lanes-th id of a shuffled list: interleaved
    for r in rows:
        assert r != sorted(r) or len(r) == 1, "identity-like table"
    return rows, n + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4, help="blocks per lane (S = blocks * bs)")
    ap.add_argument("--cases", default="352:64:512,0:96:256,448:32:512,128:128:384",
                    help="start:rows:W (W = key width, multiple of 32, <= S)")
    ap.add_argument("--seed", type=int, default=54)
    a = ap.parse_args()
    out = {"args": vars(a), "load_start": load_avg(), "cases": []}
    mesh = R.open_mesh(2)
    import ttnn

    ok_all = True
    t0 = time.time()
    try:
        bs, S = a.bs, a.bs * a.blocks
        rows, NB = tables(a.blocks, 2, a.seed)
        tw = (a.blocks + 1 + 15) // 16 * 16  # table width, padded; unused entries 0 (null)
        pt = torch.zeros(1, 1, 32, tw, dtype=torch.int32)
        for l in range(32):
            pt[0, 0, l, : a.blocks] = torch.tensor(rows[l % 2], dtype=torch.int32)
        g = torch.Generator().manual_seed(a.seed + 1)
        keys = [torch.randn(S, IHD, generator=g) for _ in range(2)]  # the two lanes' logical rows
        pool = torch.randn(NB, 1, bs, IHD, generator=g)  # garbage everywhere a lane does not own
        for l in range(2):
            for j, b in enumerate(rows[l]):
                pool[b, 0] = keys[l][j * bs:(j + 1) * bs]
        ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                    math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False)
        up = lambda x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT: R.upload(mesh, x, dt, lay)  # noqa: E731
        pool_t = up(pool)
        pt_t = up(pt, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        bad = pt.clone()
        bad[0, 0, :, [1, 2]] = bad[0, 0, :, [2, 1]]  # negative control: two entries of every row swapped
        bad_t = up(bad, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        flat_t = [up(k.view(1, 1, S, IHD)) for k in keys]
        for lane in (0, 1):
            for spec in a.cases.split(","):
                start, n, W = (int(x) for x in spec.split(":"))
                assert W % 32 == 0 and W <= S and start + n <= W, spec
                q = torch.randn(1, IH, n, IHD, generator=g)
                w = torch.randn(1, 1, n, IH, generator=g)
                qt, wt = up(q), up(w)
                IK = flat_t[lane] if W == S else ttnn.slice(flat_t[lane], [0, 0, 0, 0], [1, 1, W, IHD])
                kw = dict(chunk_start_idx=start, compute_kernel_config=ck, seq_shard_axes=[0])
                ref = ttnn.experimental.indexer_score_dsa(qt, IK, wt, **kw)
                pg = dict(page_table=pt_t, paged_block_rows=bs, paged_user_rows=W, cache_batch_idx=lane)
                got = ttnn.experimental.indexer_score_dsa(qt, pool_t, wt, **kw, **pg)
                neg = ttnn.experimental.indexer_score_dsa(qt, pool_t, wt, **kw, **{**pg, "page_table": bad_t})
                c = {"lane": lane, "start": start, "rows": n, "W": W,
                     "crosses_block": (start // bs) != ((start + n - 1) // bs)}
                rc, gc, nc = (R.card_tensors(t) for t in (ref, got, neg))
                c["shape_ref"], c["shape_got"] = list(rc[0].shape), list(gc[0].shape)
                c["equal_cards"] = [bool(torch.equal(x, y)) for x, y in zip(rc, gc)]
                # the swapped entries cover key rows bs..3bs: the control must differ wherever those keys are causal
                c["neg_differs"] = [not torch.equal(x, y) for x, y in zip(rc, nc)]
                c["neg_expected"] = start + n > bs
                c["finite_cols"] = int(torch.isfinite(rc[0][0, 0, -1]).sum())
                ok = all(c["equal_cards"]) and (all(c["neg_differs"]) or not c["neg_expected"])
                c["ok"] = ok
                ok_all &= ok
                out["cases"].append(c)
                print(json.dumps(c), flush=True)
                for t in (qt, wt, ref, got, neg):
                    ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    out.update(ok=ok_all, wall_s=round(time.time() - t0, 1), load_end=load_avg())
    json.dump(out, open(a.out, "w"), indent=1)
    print("N54 indexer paged:", "PASS" if ok_all else "FAIL", flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
