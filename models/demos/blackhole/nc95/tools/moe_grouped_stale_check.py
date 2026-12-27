# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Can a stale row of the C++ moe_grouped change a result? (simulator or card; note "2026-12-27 - nc95 moe_grouped in rust")

Two kinds of rows are left with what memory held before: the x rows of a job behind its last token (gemm_reader.cpp skips
them, and they go through both products), and the sorted buffer's rows behind each expert's last one (gemm_writer.cpp
skips them). The reader is built from a copy of its source that stores a value in exactly these x rows, and the sorted buffer
holds the same value everywhere before the call. The result has to have the bits of a call with zeros there, and the sorted rows that no
token has must still hold the value, else it wasn't there. `control`: the value in the x row of each job's last token has to
change the result.

    python models/demos/blackhole/nc95/tools/moe_grouped_stale_check.py --work DIR --cases 40:64 33:96 --out x.json
"""

import argparse
import json
import os
import shutil
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

VALUES = {"zero": (0x0000, 0.0), "nan": (0x7FC0, float("nan")), "inf": (0x7F80, float("inf")), "3e38": (0x7F61, 2.99e38), "-3e38": (0xFF61, -2.99e38)}
SKIP = "                    if (t != no_token) {\n                        noc_async_read(lat.get_noc_addr(t), dst + i * row_bytes, row_bytes);\n                    }\n"


def variant(work, name, half, control):
    """The reader that stores `half` in each x row without a token; control: in the last row with one as well"""
    from models.demos.blackhole.nc95.tt import fused as F

    root = F.REPO_ROOT / F.KERNEL_ROOT
    to = os.path.join(work, name)
    for d in ("moe_grouped", "xlayout"):
        shutil.copytree(root / d / "kernels", os.path.join(to, d, "kernels"), dirs_exist_ok=True)
    path = os.path.join(to, "moe_grouped", "kernels", "gemm_reader.cpp")
    text = open(path).read()
    assert text.count(SKIP) == 1
    fill = ("{\n                        volatile tt_l1_ptr uint32_t* stale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + i * row_bytes);\n"
            f"                        for (uint32_t w = 0; w < row_bytes / 4; ++w) {{ stale[w] = {half << 16 | half:#x}u; }}\n                    }}\n")
    new = SKIP.rstrip("\n") + " else " + fill
    if control:  # after the row's own read, so it needs its own barrier
        new += "                    if (t != no_token && (i == 31 || tok[r * 32 + i + 1] == no_token)) {\n                        noc_async_read_barrier();\n                    " + fill + "                    }\n"
    open(path, "w").write(text.replace(SKIP, new))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="an own folder for the built kernels")
    ap.add_argument("--cases", nargs="*", default=["40:64"], help="tokens that count : rows of the form")
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--owned", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI
    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    E, K, g = a.experts, MG.TOP_K, torch.Generator().manual_seed(a.seed)
    source, allocate = MG.F.kernel_source, MG.F.allocate
    mesh, res = R.open_mesh(1), {"args": vars(a), "runs": []}
    try:
        dev = lambda x, dt, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, device=mesh)  # noqa: E731
        w1, w2 = (dev(torch.randn(1, E, *s, generator=g) * 0.05, ttnn.bfloat4_b) for s in ((MG.LATENT, MG.HIDDEN), (MG.HIDDEN, MG.LATENT)))
        w1, w2 = XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, XI.Q, 0))
        owner = torch.zeros(1, 512, dtype=torch.int32)
        owner[0, :E] = 1
        owner = dev(owner, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        paths = {(v, c): variant(a.work, f"{v}_{int(c)}", VALUES[v][0], c) for v in VALUES for c in (False, True) if not c or v == "nan"}
        for case in a.cases:
            n, T = (int(x) for x in case.split(":"))
            lat = (torch.randn(T, MG.LATENT, generator=g) * 2.0).bfloat16()
            idx, rl = torch.zeros(T, K, dtype=torch.int64), torch.zeros(T, E)
            for t in range(T):
                own = [0] + (1 + torch.randperm(E - 1, generator=g)[: a.owned - 1]).tolist()
                idx[t] = torch.tensor(own + (E + torch.randperm(512 - E, generator=g)[: K - len(own)]).tolist())[torch.randperm(K, generator=g)]
                rl[t, own] = torch.rand(len(own), generator=g) * 0.5 + 0.05
            ins = dev(lat.view(1, 1, T, -1), ttnn.bfloat16), dev(idx.view(1, 1, T, K).int(), ttnn.uint16), dev(rl.view(1, 1, T, E), ttnn.float32)
            counts = torch.bincount(idx[:n].flatten(), minlength=512)[:E]

            def call(value, control=False):
                fill = VALUES[value][1]
                MG.F.kernel_source = lambda name, f: paths[value, control] if f == "gemm_reader.cpp" else source(name, f)

                def filled(shape, dtype, layout, m):
                    if dtype != ttnn.float32:
                        return allocate(shape, dtype, layout, m)
                    return dev(torch.full(tuple(shape), fill), dtype, layout)

                MG.F.allocate, keep = filled, {}
                try:
                    o = MG.routed(*ins, owner, w1, w2, clamp=16.0, real=n, keep=keep)
                    out = ttnn.to_torch(o).view(T, -1)
                    d = keep["dispatch"]
                    tokens = ttnn.to_torch(d.sorted_tokens).long().view(-1) & 0xFFFFFFFF
                    return out, ttnn.to_torch(keep["sorted"]).view(-1, MG.LATENT), tokens, d.geo
                finally:
                    MG.F.kernel_source, MG.F.allocate = source, allocate

            bits = lambda x: x.contiguous().view(torch.int32)  # noqa: E731
            t0 = time.time()
            ref, ref_sorted, tokens, geo = call("zero")
            tiles = int((-(-counts // 32)).sum())
            live = torch.zeros(ref_sorted.shape[0], dtype=torch.bool)
            live[: tiles * 32] = tokens[: tiles * 32] != 0xFFFFFFFF
            stale = int((~live[: tiles * 32]).sum())
            for value, control in [(v, False) for v in VALUES if v != "zero"] + [("nan", True)]:
                out, rows, _, _ = call(value, control)
                kept = bits(rows[~live]) == bits(torch.tensor(VALUES[value][1]).float().view(1))
                r = {"n": n, "rows": T, "value": value, "control": control, "job rows without a token": stale, "live sorted rows": int(live.sum()), "chunks": geo.cores,
                     "other bits in the result": int((bits(out) != bits(ref)).sum()), "of": ref.numel(), "other bits in live sorted rows": int((bits(rows[live]) != bits(ref_sorted[live])).sum()),
                     "rows without a token still hold the value": bool(kept.all()), "result not finite": int((~torch.isfinite(out)).sum()), "rows behind the last token are 0": bool((bits(out[n:]) == 0).all())}
                same = r["other bits in the result"] == 0 and r["other bits in live sorted rows"] == 0
                r["ok"] = stale > 0 and int(live.sum()) == int(counts.sum()) and r["rows without a token still hold the value"] and same != control
                res["runs"].append(r)
                print(json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
    finally:
        R.close_mesh(mesh)
    res["ok"] = bool(res["runs"]) and all(r["ok"] for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
