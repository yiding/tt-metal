# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx with its Rust kernels (tt/fused/experts_idx/rust.py) against the C++ program, every bit of the output
with its padding rows, and both against a float64 host reference (relative error, information). Simulator or card.

Cases: rows 1 to 12 x distinct experts on the card (0, 1, few, the most) x shapes ("all": every slot valid,
"miss": a third with weight 0) x forms (tile, rows; --tp 2: the gather). Repeated experts span rows and lanes. Before
every launch the free L1 and the inputs' padding hold NaN, inf or 3e38, another one for each launch (--clean: not).
The calls of one form after the first have other slots and come from the program cache: a miss there is a failure.
--trace: each form also as a trace, replayed with other inputs.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
    TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python python models/demos/blackhole/nc95/tools/rs_xidx_check.py --out x.json

--expect-diff: the run is a planted error (TT_METAL_RUST_FLAGS=--wrong): ok if every case with a slot on the card is
different. --flags in the json records TT_METAL_RUST_FLAGS.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import time

import torch

from models.demos.blackhole.nc95.tools.xi1_sweep_check import H, K, L, case_ids

PLANTS = (float("nan"), 3e38, float("inf"))


def reference(lat, ids, ws, w1, w2, clamp=16.0):
    """float64, with bf16 where the kernels round (the first product and relu^2)"""
    T = lat.shape[0]
    out = torch.zeros(T, L, dtype=torch.float64)
    for s in range(T * K):
        if ws[s] == 0:
            continue
        h = (lat[s // K].double() @ w1[int(ids[s])]).float().bfloat16().double()
        h = (torch.relu(clamp * torch.tanh(h / clamp)) ** 2).float().bfloat16().double()
        out[s // K] += float(ws[s]) * (h @ w2[int(ids[s])])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 6, 8, 9, 12])
    ap.add_argument("--groups", type=int, nargs="*", default=[0, 1, 5, 1000], help="more than there can be: the most")
    ap.add_argument("--shapes", nargs="*", default=["all", "miss"])
    ap.add_argument("--forms", nargs="*", default=["tile", "rows"])
    ap.add_argument("--tp", type=int, default=1, help="2: the rows form with the gather to both cards")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(a.tp, trace_region_size=64 << 20 if a.trace else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    rng = random.Random(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    TILE, RM, DRAM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    plants = itertools.cycle(PLANTS)
    res = {"args": vars(a), "flags": os.environ.get("TT_METAL_RUST_FLAGS", ""), "load_start": os.getloadavg(), "cases": []}
    t0 = time.time()

    def host(x, dtype, layout, per_card=False):
        mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if per_card else ttnn.ReplicateTensorToMesh(mesh)
        return ttnn.from_torch(x, dtype=dtype, layout=layout, mesh_mapper=mapper)

    def padded(x, v):
        """host tiles of x with v in the padding"""
        shape = [x.shape[0], 1, -(-x.shape[2] // 32) * 32, -(-x.shape[3] // 32) * 32]
        full = torch.full(shape, 0.0 if a.clean else v)
        full[:, :, : x.shape[2], : x.shape[3]] = x
        return full

    def dirty_l1(v):
        held, n = [], 2048
        while n >= 32:
            try:
                held.append(ttnn.full([1, 1, n, 1024], v, dtype=ttnn.float32, layout=TILE, device=mesh,
                                      memory_config=ttnn.L1_MEMORY_CONFIG))
            except Exception:  # noqa: BLE001 - no room of this size
                n //= 2
        ttnn.synchronize_device(mesh)
        for t in held:
            ttnn.deallocate(t)

    def inputs(lat, ids, ws, v):
        """host tensors; the tensors on the cards have the logical shape, and v in the padding"""
        return (host(padded(lat.view(1, 1, -1, L), v), ttnn.bfloat16, TILE), host(ids.view(1, 1, 1, -1), ttnn.uint16, RM),
                host(padded(ws.view(ws.shape[0], 1, -1, 1), v), ttnn.float32, TILE, per_card=True))

    def shaped(dev, T):
        lat, ids, ws = dev
        return ttnn.reshape(lat, ttnn.Shape([1, 1, T, L]), ttnn.Shape([1, 1, 32, L])), ids, ttnn.reshape(
            ws, ttnn.Shape([1, 1, T * K, 1]), ttnn.Shape(tuple(ws.padded_shape)))

    def bits(o):
        """all of the output, with padding, of every card"""
        return [x.cpu().to_torch_with_padded_shape().contiguous().view(torch.int32) for x in ttnn.get_device_tensors(o)]

    try:
        kw = dict(device=mesh, layout=TILE, memory_config=DRAM)
        w1 = ttnn.rand([1, a.experts, L, H], dtype=ttnn.bfloat4_b, low=-0.08, high=0.08, seed=a.seed + 1, **kw)
        w2 = ttnn.rand([1, a.experts, H, L], dtype=ttnn.bfloat4_b, low=-0.03, high=0.03, seed=a.seed + 2, **kw)
        q1, q2 = (ttnn.to_torch(ttnn.get_device_tensors(w)[0])[0].double() for w in (w1, w2))
        w1b, w2b = XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0))
        ttnn.deallocate(w1)
        ttnn.deallocate(w2)
        print(f"weights {time.time() - t0:.0f} s", flush=True)

        missed = {}

        def launch(dev, form, rust):
            before, entries = dict(experts_idx.XR.RAN), mesh.num_program_cache_entries()
            o = experts_idx.run(*dev, w1b, w2b, K, 16.0, rows_out=form != "tile", gather=a.tp == 2, rust=rust)
            path = "rust" if rust else "cpp"
            assert experts_idx.XR.RAN[path] == before[path] + 1, (experts_idx.XR.RAN, "the other program ran")
            missed[path] = mesh.num_program_cache_entries() != entries
            if os.environ.get("TT_METAL_DEVICE_PROFILER") == "1":
                for _ in range(300 if os.environ.get("TT_METAL_SIMULATOR") else 0):  # its clock runs while the host talks to it
                    ttnn.to_torch(ttnn.get_device_tensors(dev[1])[0])
                ttnn.ReadDeviceProfiler(mesh)
            return o

        def draw(T, groups, shape):
            """the same slots on every card, each valid on one of them at most (tp 2), or on this one (tp 1)"""
            most = min(a.experts, T * K if shape == "all" else 2 * T * K // 3)
            ids, w = case_ids(T, min(groups, most), shape, a.experts, rng)
            ws = w[None] if a.tp == 1 else torch.stack([w * (on := torch.rand(len(w), generator=g) < 0.5), w * ~on])
            return torch.randn(T, L, generator=g).bfloat16().float(), ids, ws

        for T in a.rows:
            for form in a.forms if a.tp == 1 else ["rows"]:
                first_call = True
                for shape, groups in itertools.product(a.shapes, a.groups):
                    lat, ids, ws = case = draw(T, groups, shape)
                    got = []
                    for rust in (False, True):
                        v = next(plants)
                        dev = shaped([ttnn.to_device(t, mesh, memory_config=DRAM) for t in inputs(*case, v)], T)
                        if not a.clean:
                            dirty_l1(next(plants))
                        o = launch(dev, form, rust)
                        got.append(bits(o))
                        for t in (*dev, o):
                            ttnn.deallocate(t)
                    want = torch.cat([reference(lat, ids, w, q1, q2) for w in ws])
                    live = [x[0].view(torch.float32).reshape(-1, L)[: want.shape[0]].double() for x in got]
                    pad = [int((y.view(torch.float32).reshape(-1, L)[want.shape[0]:].contiguous().view(torch.int32) != 0).sum())
                           for x in got for y in x]
                    r = {"rows": T, "form": form, "shape": shape, "groups": [len(set(ids[w != 0].tolist())) for w in ws],
                         "different": sum(int((x != y).sum()) for x, y in zip(*got)), "of": sum(x.numel() for x in got[0]),
                         "padding_not_0": sum(pad), "finite": all(bool(x.isfinite().all()) for x in live),
                         "err": [float((x - want).abs().max() / want.abs().max().clamp(min=1e-30)) for x in live],
                         "cache_miss": not first_call and any(missed.values())}
                    first_call = False
                    r["ok"] = not r["padding_not_0"] and not r["cache_miss"] and (
                        (r["different"] > 0) == bool((ws != 0).any()) if a.expect_diff
                        else r["different"] == 0 and r["finite"])
                    res["cases"].append(r)
                    print(json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
                if a.trace:
                    first, then = draw(T, 5, "miss"), draw(T, 1000, "all")
                    dev = shaped([ttnn.to_device(t, mesh, memory_config=DRAM) for t in inputs(*first, next(plants))], T)
                    outs, got = [], {}
                    for t in (0, 1):
                        ttnn.deallocate(launch(dev, form, bool(t)))
                    n = mesh.num_program_cache_entries()
                    for t in (0, 1):
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        outs.append((tid, launch(dev, form, bool(t))))
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    for i, case in enumerate((first, then, first)):
                        for h, d in zip(inputs(*case, next(plants)), dev):
                            h = h if d.layout == RM else ttnn.reshape(h, ttnn.Shape(tuple(d.shape)), ttnn.Shape(tuple(d.padded_shape)))
                            ttnn.copy_host_to_device_tensor(h, d)
                        for t, (tid, o) in enumerate(outs):
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                            got[i, t] = bits(o)
                    eq = lambda x, y: all(torch.equal(p, q) for p, q in zip(x, y))
                    r = {"rows": T, "form": form, "trace": True, "as_cpp": [eq(got[i, 0], got[i, 1]) for i in range(3)],
                         "again": eq(got[0, 1], got[2, 1]), "inputs_matter": not eq(got[0, 1], got[1, 1]),
                         "cache_miss": mesh.num_program_cache_entries() != n}
                    r["ok"] = all(r["as_cpp"]) and r["again"] and r["inputs_matter"] and not r["cache_miss"]
                    res["cases"].append(r)
                    print(json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
                    for tid, o in outs:
                        ttnn.release_trace(mesh, tid)
                        ttnn.deallocate(o)
                    for t in dev:
                        ttnn.deallocate(t)
    finally:
        res.update(ran=experts_idx.XR.RAN, ok=bool(res["cases"]) and all(r["ok"] for r in res["cases"]), n=len(res["cases"]),
                   finished=False, load_end=os.getloadavg(), wall_s=round(time.time() - t0, 1))
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    res["finished"] = True
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{res['n']} cases, ok {res['ok']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
