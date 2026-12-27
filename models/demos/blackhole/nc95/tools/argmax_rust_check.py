# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_argmax in Rust (tt/fused/head_argmax/rust.py) against the C++ kernels and the host, one device, simulator or card.

Every number of rows from 1 to 16, and numbers of cores that don't divide the tiles. All 1024 numbers of the output tile must be the
same bits. The logits hold what the model never gives, too: rows of one number, both zeros, subnormal numbers, infinities, NaN of both
signs among the others or alone. The rows after the last one are NaN with a sign that an integer maximum would take.
Each form runs twice with other tensors, so the kept program runs with new addresses. i3_check has the calls after it.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/argmax_rust_check.py --forms 4096x3 --out x.json

With TT_METAL_RUST_FLAGS=--wrong the kernel takes the last of equal logits: then this has to fail.
"""

import argparse
import json
import os
import time

import numpy as np

KINDS = ("plain", "one number", "zeros", "levels", "tiny", "rising", "-inf", "few", "nan", "-nan", "all nan", "all -nan", "all -max nan")


def made(kind, V, g):
    """a row of V logits as bits"""
    x = (g.standard_normal(V) * 3 + 4).astype(np.float32)
    b = x.view(np.uint32)
    some = g.integers(0, V, max(1, V // 50))
    if kind == "one number":
        x[:] = g.choice([1.25, -7.5])
    elif kind == "zeros":
        x[:] = -1
        b[some] = g.choice([0, 1 << 31], len(some))
    elif kind == "levels":
        x[:] = g.choice([5, 4.5, -3], V)
    elif kind == "tiny":
        b[:] = g.integers(0, 5, V) | g.integers(0, 2, V) << 31
    elif kind == "rising":
        x.sort()
    elif kind in ("-inf", "few"):
        x[:] = -np.inf
        if kind == "few":
            x[some[:3]] = -2.5
    elif kind in ("nan", "-nan"):
        b[some] = g.integers(0x7F800001, 1 << 31, len(some)) | (kind == "-nan") << 31
    elif kind.startswith("all"):
        b[:] = {"all nan": 0x7FC00000, "all -nan": 0xFFC00000, "all -max nan": 0xFFFFFFFF}[kind]
    return b.copy()


def expected(rows, first):
    """the tile [32, 32] as bits. rows: a list of rows as bits. The law: sampling.py's order, the first of the largest"""
    tile = np.zeros((32, 32), np.uint32)
    for i, b in enumerate(rows):
        b = np.where(b == 1 << 31, 0, b).astype(np.uint32)
        order = np.where(b >> 31, ~(b & 0x7FFFFFFF), b).astype(np.uint32).view(np.int32)
        at = int(order.argmax())
        # A row in which nothing is above the smallest integer has no column.
        top, at = (0xFFFFFFFF, 0xFFFFFFFF) if order[at] == -(1 << 31) else (b[at], at)
        tile[i, 0] = top
        tile[i, 1] = (np.float32(first) + np.float32(at)).view(np.uint32)
    return tile


def judge(want, got):
    """names of the results that aren't `want`"""
    return [n for n, x in got.items() if not np.array_equal(want, x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="*", default=["131072x64", "131072x110"], help="columns x cores")
    ap.add_argument("--rows", type=int, nargs="*", default=list(range(1, 17)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import head_argmax, sampler_rust

    mesh = R.open_mesh(1)
    res, t0 = {"args": vars(a), "ok": False, "calls": 0, "bad": []}, time.time()
    try:
        g, kind = np.random.default_rng(a.seed), 0
        dev = lambda b: ttnn.from_torch(torch.from_numpy(b.astype(np.uint32).view(np.float32).copy())[None, None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
        whole = lambda t: ttnn.to_torch(ttnn.reshape(t, ttnn.Shape([1, 1, 32, 32]), ttnn.Shape([1, 1, 32, 32]))).float().contiguous().view(torch.int32).numpy().view(np.uint32).reshape(32, 32)  # noqa: E731
        for form in a.forms:
            V, cores = map(int, form.split("x"))
            for T in a.rows:
                for card in range(2):
                    kinds = [KINDS[(kind + i) % len(KINDS)] for i in range(T)]
                    kind += T
                    rows = [made(k, V, g) for k in kinds]
                    padded = np.full((32, V), 0x7FFFFFFF, np.uint32)
                    padded[:T] = rows
                    lg = ttnn.reshape(dev(padded), ttnn.Shape([1, 1, T, V]), ttnn.Shape([1, 1, 32, V]))
                    tokens = dev(np.arange(card * V, (card + 1) * V, dtype=np.float32).view(np.uint32)[None])
                    out = {}
                    for name, switch in (("cpp", "0"), ("rust", "argmax")):
                        os.environ[sampler_rust.SWITCH] = switch
                        t = head_argmax.run(lg, tokens, cores=cores)
                        assert tuple(t.shape) == (1, 1, T, 2)
                        out[name] = whole(t)
                        ttnn.deallocate(t)
                    res["calls"] += 1
                    if bad := judge(expected(rows, card * V), out):
                        res["bad"].append({"form": form, "rows": T, "card": card, "kinds": kinds, "who": bad})
                        print("BAD", res["bad"][-1], flush=True)
                    for t in (lg, tokens):
                        ttnn.deallocate(t)
            print("form", form, res["calls"], "calls", len(res["bad"]), "bad", f"{time.time() - t0:.0f}s", flush=True)
        ran = sampler_rust.RAN["argmax"]
        res["ok"] = not res["bad"] and res["calls"] > 0 and ran == {"rust": res["calls"], "cpp": res["calls"], "cpp_because": {}}
    finally:
        R.close_mesh(mesh)
        res["ran"] = sampler_rust.RAN
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", res["calls"], "calls", len(res["bad"]), "bad", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
