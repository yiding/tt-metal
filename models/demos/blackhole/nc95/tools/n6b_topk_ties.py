# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6b: does topk_large_indices pick the same tied keys for a row whatever the row count / split / bound?

A decode step (1 row at position p, bound ceil32(p+1), 32 row splits) and a verify step (4 rows at p..p+3, bound
ceil32(p+4), 16 splits) score the same keys for position p; N5b's tie rule is "whatever the merge network keeps".
For bf16-rounded normal scores (ties as in the real indexer), compare row p's selected set across configurations,
and against the lowest-index rule. Card only (the op does not run on the simulator).

    run_py.sh n6b_topk_ties --sp 8192 33792 --out ties.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

K = 2048


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp", type=int, nargs="+", default=[8192, 33792])
    ap.add_argument("--positions", type=int, default=6)
    ap.add_argument("--time-iters", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(2)
    import ttnn

    rep = ttnn.ReplicateTensorToMesh(mesh)
    out = {"args": vars(a), "load_start": load_avg(), "cases": [], "timing": []}

    def up(x, dt):
        return ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def topk(sc, bound, splits):
        b = up(torch.tensor([bound], dtype=torch.int64).view(1, 1, 1, 1), ttnn.uint32)
        i = ttnn.experimental.topk_large_indices(sc, k=K, valid_length_tensor=b, num_row_splits=splits)
        r = R.card_tensors(i)[0].to(torch.int64).reshape(-1, K)
        ttnn.deallocate(i), ttnn.deallocate(b)
        return r

    ceil32 = lambda n: (n + 31) // 32 * 32  # noqa: E731
    ceilG = lambda n: (n + 2047) // 2048 * 2048  # noqa: E731
    try:
        g = torch.Generator().manual_seed(0)
        for Sp in a.sp:
            for t in range(a.positions):
                p = int(torch.randint(K + 64, Sp - 2100, (1,), generator=g))
                if t % 2 == 0:  # straddle a 32 boundary: decode bound ceil32(p+1) != verify bound ceil32(p+4)
                    p = p // 32 * 32 + 30
                base = torch.randn(Sp, generator=g).to(torch.bfloat16).float()
                rows = torch.full((4, Sp), float("-inf"))
                for r in range(4):
                    rows[r, : p + r + 1] = base[: p + r + 1]
                ref = set(torch.sort(rows[0], descending=True, stable=True).indices[:K].tolist())  # lowest index
                thr = torch.sort(rows[0], descending=True).values[K - 1]
                tie = int((rows[0] == thr).sum())
                s1 = up(rows[:1].reshape(1, 1, 1, Sp).to(torch.bfloat16), ttnn.bfloat16)
                s4 = up(rows.reshape(1, 1, 4, Sp).to(torch.bfloat16), ttnn.bfloat16)
                cfg = {
                    "r1_s32_b1": (s1, ceil32(p + 1), 32),     # N5b decode
                    "r4_s16_b4": (s4, ceil32(p + 4), 16),     # N5b verify (row 0)
                    "r1_s16_b1": (s1, ceil32(p + 1), 16),
                    "r1_s32_b4": (s1, ceil32(p + 4), 32),
                    "r1_s16_b4": (s1, ceil32(p + 4), 16),
                    "r1_s32_bSp": (s1, Sp, 32),
                    "r4_s16_bSp": (s4, Sp, 16),
                    "r1_s32_bG": (s1, ceilG(p + 1), 32),
                    "r4_s16_bG": (s4, ceilG(p + 4), 16),
                }
                seqs = {k: topk(sc, b, sp)[0] for k, (sc, b, sp) in cfg.items()}
                sets = {k: set(v.tolist()) for k, v in seqs.items()}
                ttnn.deallocate(s1), ttnn.deallocate(s4)
                c = {"Sp": Sp, "p": p, "tie_bucket": tie, "above": int((rows[0] > thr).sum()),
                     "vs_lowest": {k: K - len(v & ref) for k, v in sets.items()},
                     "vs_decode": {k: K - len(v & sets["r1_s32_b1"]) for k, v in sets.items()},
                     "order_eq_decode": {k: bool(torch.equal(v, seqs["r1_s32_b1"])) for k, v in seqs.items()},
                     "order_eq_r1G": bool(torch.equal(seqs["r4_s16_bG"], seqs["r1_s32_bG"])),
                     "set_eq_r1G": sets["r4_s16_bG"] == sets["r1_s32_bG"]}
                out["cases"].append(c)
                print(json.dumps(c), flush=True)
        # timing (wall per call, synchronised, includes dispatch)
        for Sp in a.sp:
            for R_, sp in ((1, 32), (1, 16), (4, 16)):
                x = up(torch.randn(1, 1, R_, Sp).to(torch.bfloat16), ttnn.bfloat16)
                b = up(torch.tensor([Sp], dtype=torch.int64).view(1, 1, 1, 1), ttnn.uint32)
                for _ in range(3):
                    ttnn.deallocate(ttnn.experimental.topk_large_indices(x, k=K, valid_length_tensor=b, num_row_splits=sp))
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                for _ in range(a.time_iters):
                    ttnn.deallocate(ttnn.experimental.topk_large_indices(x, k=K, valid_length_tensor=b, num_row_splits=sp))
                ttnn.synchronize_device(mesh)
                us = 1e6 * (time.time() - t0) / a.time_iters
                out["timing"].append({"Sp": Sp, "rows": R_, "splits": sp, "us_per_call_wall": us})
                print("timing", Sp, R_, sp, f"{us:.1f} us", flush=True)
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
