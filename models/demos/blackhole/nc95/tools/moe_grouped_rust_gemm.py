# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's gemm.rs against the C++ kernels, on one card: every bit of the sorted rows, and with --time the us of a launch.

C++ is as served: jobs of up to RMAX tile rows. Rust gets those that rust.dispatch deals, with the limit that map.rs chooses. The sorted rows are the
same ones in both, so they can be compared one by one. --limits: also with each of these limits, whatever the size, as the arms "limit 1" ... Rows that no token has have to be 0 in Rust; C++ doesn't write them, nor does either write the pages behind the last expert's.
The latent comes as in the model, tiles that to_layout makes rows. In each fourth row its numbers have any finite bf16
pattern, in half of these below 128, as a huge number hides the small ones of its row.

The routes are those of the model: --dump has the ids of a prompt for each layer; without it they are random. The weights are random.
--time: each arm gets a trace of --calls launches, and the traces are replayed in turns: C++, Rust, the limits, Rust, C++. The job fails if a bit
differs, or if in one of the sizes --judge the layers together are longer in Rust than in C++ by more than the noise of the sums.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import NONE, OLD, Bench, routes
from models.demos.blackhole.nc95.tools.moe_grouped_rust_time import Recorder, compared, longer, measure, weights
from models.demos.blackhole.nc95.tt import runtime as R


def latent(rows, seed):
    """[rows, 768] bf16: normal numbers, in rows 3, 11, .. any finite pattern, in rows 7, 15, .. those below 128"""
    x = (torch.randn(rows, 768, generator=torch.Generator().manual_seed(seed)) * 2.0).bfloat16()
    p = np.random.default_rng(seed).integers(0, 1 << 16, (len(x[3::4]), 768))
    exponent, most = p >> 7 & 255, np.where(np.arange(len(p)) % 2, 134, 255)[:, None]
    p = np.where(exponent >= most, p & 0x807F | exponent % most << 7, p).astype(np.uint16).astype(np.int16)
    x[3::4] = torch.from_numpy(p).view(torch.bfloat16)
    return x


def differences(cpp, rust, tokens, used):
    """cpp, rust: the bits [rows, 768] of the sorted rows; tokens: [rows], NONE for a row without a token; used: how many rows the
    experts have. What is wrong"""
    live, inside = tokens != NONE, np.arange(len(tokens)) < used
    bad = {"other bits": int((cpp[live] != rust[live]).sum()), "rows without a token": int((rust[inside & ~live] != 0).sum()), "rows of no expert": int((rust[~inside] != OLD).sum())}
    if not live.any() or not (cpp[live] & 0x7FFFFFFF).any() or (cpp[live] == OLD).all():
        bad["nothing to compare"] = 1
    return {k: v for k, v in bad.items() if v}


def over(runs, sizes):
    """[rows, C++, Rust] of the sizes whose layers together are longer in Rust than in C++"""
    bad = []
    for rows in dict.fromkeys(r["rows"] for r in runs if r["rows"] in sizes):
        of = [r for r in runs if r["rows"] == rows]
        x = compared({"us": {a: {"median": sum(r["us"][a]["median"] for r in of)} for a in ("cpp", "rust", "rust2", "cpp2")}})
        if longer(x):
            bad.append([rows, x["cpp"], x["rust"]])
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="", help="prompt_ids [tokens, layers, 10] of a prompt")
    ap.add_argument("--layers", type=int, nargs="*", default=[2, 12, 22])
    ap.add_argument("--sizes", type=int, nargs="*", default=[8192, 1024, 256, 32])
    ap.add_argument("--routes", default="mixed", help="without --dump")
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--limits", type=int, nargs="*", default=[], choices=[1, 2, 3])
    ap.add_argument("--judge", type=int, nargs="*", default=[8192, 1024])
    ap.add_argument("--calls", type=int, default=10)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--expect-diff", action="store_true", help="for TT_METAL_RUST_FLAGS=--wrong")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh, res = R.open_mesh(1, trace_region_size=96 << 20), {"args": vars(a), "runs": [], "ok": False}
    try:
        b = Bench(mesh, 0, a.experts)
        t, MG, rust, rec = b.ttnn, b.MG, b.rust, Recorder(b)
        ids_of = torch.load(a.dump, map_location="cpu", weights_only=False)["prompt_ids"].long().numpy() & 511 if a.dump else None
        if a.dump:
            b.own(np.arange(a.experts))
        w = weights(b)
        for rows in a.sizes:
            lat = t.to_layout(t.from_torch(latent(rows, rows).view(1, 1, rows, 768), dtype=t.bfloat16, layout=t.TILE_LAYOUT, device=mesh), t.ROW_MAJOR_LAYOUT)
            rl = t.from_torch(torch.rand(1, 1, rows, b.E) * 0.5 + 0.05, dtype=t.float32, layout=t.TILE_LAYOUT, device=mesh)
            for layer in a.layers if a.dump else [0]:
                real = min(rows, len(ids_of)) if a.dump else rows
                ids = np.zeros((rows, 10), np.int64)
                ids[:real] = ids_of[:real, layer] if a.dump else routes(a.routes, rows, b.owned, b.rng)
                geo, x, arms, got, jobs = b.geometry(rows, real), b.ids(ids, real, False), {}, {}, {}
                used, limits = [], {f"limit {n}": n for n in a.limits}
                for arm in ("cpp", "rust", *limits):
                    os.environ[rust.SWITCH] = "0" if arm == "cpp" else "dispatch,gemm"
                    d = MG.Dispatch(geo, *rust.dispatch(x, b.owner, geo, limits[arm])) if arm in limits else MG.dispatch(x, b.owner, geo)
                    s = t.from_torch(torch.full((1, 1, geo.cap_rows, 768), OLD, dtype=torch.int32).view(torch.float32), dtype=t.float32, layout=t.ROW_MAJOR_LAYOUT, device=mesh)
                    (arms[arm],), _ = rec.record(lambda: MG.gemm(lat, d, rl, *w, s, pass_index=0, clamp=16.0))
                    got[arm] = t.to_torch(s).contiguous().view(torch.int32).numpy().reshape(-1, 768).astype(np.int64) & NONE
                    page = b.read(d.schedule)[: geo.columns]
                    jobs[arm] = {"jobs": int(page[:, 0].sum()), "most jobs of a core": int(page[:, 0].max()), "most tile rows": int(page[:, 1].max())}
                    tokens = b.read(d.sorted_tokens)[: geo.cap_tiles].reshape(-1)
                    used += [s, d.row_map, d.sorted_tokens, d.schedule, d.passes]
                # Pages of tile rows that no expert has are never written.
                tiles = int(page[:, 1].sum())
                tokens[tiles * 32 :] = NONE
                r = {"rows": rows, "layer": layer, "tile rows": tiles, "jobs": jobs, "limit": rust.chosen(tiles, geo.columns),
                     "bad": {arm: z for arm in ("rust", *limits) if (z := differences(got["cpp"], got[arm], tokens, tiles * 32))}, "numbers": int((tokens != NONE).sum()) * 768}
                if a.time:
                    r = compared(r | measure(b, {n: arms[n.rstrip("2")] for n in ("cpp", "rust", *limits, "rust2", "cpp2")}, a.calls, a.reps))
                res["runs"].append(r)
                print("GEMM", json.dumps(r), flush=True)
                rec.free()
                for y in (x, *used):
                    t.deallocate(y)
            t.deallocate(lat)
            t.deallocate(rl)
        res["ran"], res["plans"] = rust.RAN, rust.STATS
        res["longer"] = over(res["runs"], a.judge) if a.time else []
        same = [not r["bad"] for r in res["runs"]]
        bits = bool(same) and (not any(same) if a.expect_diff else all(same))
        res["ok"] = bits and not res["longer"] and rust.RAN["gemm"]["rust"] == len(same) * (1 + len(a.limits)) and not rust.RAN["gemm"]["cpp_because"] and all(r.get("new_programs", 0) == 0 for r in res["runs"])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", len(res["runs"]), "cases", res.get("ran"), "longer:", res.get("longer"), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
