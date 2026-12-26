# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What limits the prompt form of the residual program (tt/fused/resid run_rows): the time of a call as it is, and of
variants that leave out one part each, on one card.

- base: as the model runs it; base2: the same at the end of the round, the difference is the noise
- no_read, no_write, neither: the streams and the block output are not read, nothing is written, both ("neither" is the
  time of the compute threads and of L1). Their numbers mean nothing
- spread: each core begins at another DRAM bank; spread_no_write, spread_no_read: with only the reads, only the writes
- rust, rust2, rust_spread: the kernels in Rust (NC95_RESID_ROWS_RUST)
- kc8, kc8_spread: 8 columns between two barriers instead of 4

ms per call: median over --reps rounds of --calls calls, enqueued one after the other. base2 must have the bits of base,
kc8 as well; spread adds the squares in another order: the same streams, and reads of which at most 1 in 1000 differs.

    tt-hw -n rows-limits python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/rows_limits.py --out r.json
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

READ, WRITE, SPREAD = "ROWS_NO_READ", "ROWS_NO_WRITE", "ROWS_SPREAD"
ARMS = {"base": (4, ()), "no_read": (4, (READ,)), "no_write": (4, (WRITE,)), "neither": (4, (READ, WRITE)), "spread": (4, (SPREAD,)),
        "spread_no_write": (4, (SPREAD, WRITE)), "spread_no_read": (4, (SPREAD, READ)), "kc8": (8, ()), "kc8_spread": (8, (SPREAD,)),
        "base2": (4, ()), "rust": (4, ()), "rust_spread": (4, (SPREAD,)), "rust2": (4, ())}
NUMBERS = {"base2": 0.0, "rust": 0.0, "rust_spread": 1e-3, "rust2": 0.0, "kc8": 0.0, "spread": 1e-3, "kc8_spread": 1e-3}  # arm: the part of the reads that may differ from base
FORMS = {"w1": (True, 1), "w2": (True, 2), "r2": (False, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[8192, 7040, 1024], help="7040 is 2 row tiles for each of 110 cores")
    ap.add_argument("--forms", nargs="*", default=["w1", "w2"], choices=list(FORMS), help="w: write of 2 gathered parts, then 1 or 2 reads; r2: 2 reads")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--calls", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid
    from models.demos.blackhole.nc95.tt.fused.resid import rust

    res, D = {"args": vars(a), "grid": str(mesh.compute_with_storage_grid_size()), "runs": []}, 3072
    g = torch.Generator().manual_seed(0)
    dev = lambda x: ttnn.from_torch(x.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
    fs = ((0.2, 0.5, 0.9), (0.6, 0.1, 0.33))
    try:
        nw = [resid.replicate_rows((1 + 0.1 * torch.randn(D, generator=g)).bfloat16().float(), mesh) for _ in fs]
        for rows in a.rows:
            some = torch.randn(1, 1, min(rows, 512), D, generator=g).repeat(1, 1, -(-rows // 512), 1)[:, :, :rows]
            S = dev(torch.cat([some, 3 * some.flip(-1), 0.3 * some.roll(77, -1)], 1))
            y = dev(torch.cat([2 * some.roll(5, -1), some.roll(9, -1)], 0))
            for form in a.forms:
                write, n = FORMS[form]

                def call(arm):
                    resid.ROWS_KC, resid.ROWS_DEFINES = ARMS[arm]
                    os.environ["NC95_RESID_ROWS_RUST"] = str(int(arm.startswith("rust")))
                    if arm.startswith("rust"):
                        resid.ROWS_DEFINES, rust.ROWS_SPREAD = (), arm == "rust_spread"
                    Sn, outs = resid.run_rows(S, y=y if write else None, ret=(0.9, 1.1, 0.7), wr=(0.3, 0.5, 1.2),
                                              reads=[(f, w) for f, w in zip(fs[:n], nw)])
                    return ([Sn] if write else []) + outs

                r = {"rows": rows, "form": form, "load": load_avg(), "ms": {}, "differ": {}, "bad": [], "refused": {}}
                first, arms = None, []
                for arm in a.arms:
                    try:
                        out = call(arm)
                    except RuntimeError as e:  # e.g. the buffers of 8 columns don't fit in L1
                        r["refused"][arm] = str(e)[:300]
                        continue
                    arms.append(arm)
                    if arm == "base" or arm in NUMBERS:
                        x = [ttnn.to_torch(t) for t in out]
                        first = first or x
                        part = [float((p != q).float().mean()) for p, q in zip(first, x)]
                        r["differ"][arm] = part
                        if any(p > (0.0 if write and i == 0 else NUMBERS.get(arm, 0.0)) for i, p in enumerate(part)):
                            r["bad"].append(arm)
                    for t in out:
                        ttnn.deallocate(t)
                entries, ms = mesh.num_program_cache_entries(), {n: [] for n in arms}
                for rep in range(a.reps + 1):  # the first round does not count
                    for arm in arms:
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        for _ in range(a.calls):
                            for t in call(arm):
                                ttnn.deallocate(t)
                        ttnn.synchronize_device(mesh)
                        if rep:
                            ms[arm].append((time.perf_counter() - t0) * 1e3 / a.calls)
                r["ms"] = {n: round(sorted(x)[len(x) // 2], 4) for n, x in ms.items()}
                r["new_programs"] = mesh.num_program_cache_entries() - entries
                res["runs"].append(r)
                print("LIMITS", json.dumps(r), flush=True)
            for t in (S, y):
                ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    res["ran"] = rust.RAN["rows"]
    res["ok"] = all(not r["bad"] and r["new_programs"] == 0 and "base" in r["ms"] for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
