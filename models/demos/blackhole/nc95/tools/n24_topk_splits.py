# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N24: does topk_large_indices return a row's indices in the same order for every (rows, num_row_splits) the decoder
uses? dsa_select.topk passes num_row_splits = 32 (R = 1) / max(2, 64 // R) (R > 1); the op's effective split count
is min(request, 64, cores / rows, chunks = W / 2048), and tied scores come back in the order of the split tree.

Each case: R rows of bf16-rounded scores (many ties, like the indexer's bf16 scores), row j = the same data in every
case; search length W (the fixed-width rule). Row j's indices are compared with case 0's (order and set).

    run_py.sh n24_topk_splits --w 34816 --cases 1:32 3:21 4:16 4:32 1:16 --out s.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

K = 2048


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, nargs="+", default=[34816])
    ap.add_argument("--cases", nargs="+", default=["1:32", "3:21", "4:16"], help="rows:splits (splits 'auto' = dsa_select)")
    ap.add_argument("--scale", type=float, default=1.0, help="score scale before bf16 rounding (smaller = more ties)")
    ap.add_argument("--live", type=int, default=0, help="live keys (rest -inf); 0 = W - 40")
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time", type=int, default=0, help="traced timing: calls per trace (card)")
    ap.add_argument("--save", help="torch.save {(W, case): idx} for pairwise comparisons")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(a.devices, trace_region_size=(16 << 20) if a.time else 0)
    import ttnn

    rep = ttnn.ReplicateTensorToMesh(mesh)
    out = {"args": vars(a), "load_start": load_avg(), "res": []}
    saved = {}

    def up(x, dt):
        return ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    try:
        g = torch.Generator().manual_seed(a.seed)
        for W in a.w:
            live = a.live or W - 40
            data = (torch.randn(8, W, generator=g) * a.scale).to(torch.bfloat16)
            data[:, live:] = float("-inf")
            ref = None
            for c in a.cases:
                rows, sp = c.split(":")
                rows = int(rows)
                splits = (32 if rows == 1 else max(2, 64 // rows)) if sp == "auto" else int(sp)
                sc = up(data[:rows].reshape(1, 1, rows, W), ttnn.bfloat16)
                b = up(torch.tensor([W], dtype=torch.int64).view(1, 1, 1, 1), ttnn.uint32)
                i = ttnn.experimental.topk_large_indices(sc, k=K, valid_length_tensor=b, num_row_splits=splits)
                idx = ttnn.to_torch(ttnn.get_device_tensors(i)[0]).to(torch.int64).reshape(rows, K)
                r_ = {"W": W, "case": c, "splits": splits, "chunks": -(-W // K)}
                saved[(W, c)] = idx.clone()
                if ref is None:
                    ref = idx
                else:
                    n = min(rows, ref.shape[0])
                    r_["order_equal"] = [bool(torch.equal(idx[j], ref[j])) for j in range(n)]
                    r_["set_equal"] = [bool(torch.equal(idx[j].sort().values, ref[j].sort().values)) for j in range(n)]
                    r_["npos_diff"] = [int((idx[j] != ref[j]).sum()) for j in range(n)]
                if a.time:
                    import time

                    ttnn.deallocate(i)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    for _ in range(a.time):
                        ttnn.experimental.topk_large_indices(sc, k=K, valid_length_tensor=b, num_row_splits=splits)
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    t0 = time.perf_counter()
                    for _ in range(5):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    ttnn.release_trace(mesh, tid)
                    r_["us"] = round((time.perf_counter() - t0) / (5 * a.time) * 1e6, 2)
                # ties at the threshold: how many keys share the 2048th value
                v = data[0].float()
                thr = v.topk(K).values[-1]
                r_["ties_at_thr_row0"] = int((v == thr).sum())
                print(json.dumps(r_), flush=True)
                out["res"].append(r_)
    finally:
        R.close_mesh(mesh)
    json.dump(out, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(saved, a.save)


if __name__ == "__main__":
    main()
