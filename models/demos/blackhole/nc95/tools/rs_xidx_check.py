# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx (tt/fused/experts_idx) against its recorded results (recorded.py), every bit of the output with its padding rows, and against a
float64 host reference: the relative error may be --bound. Simulator or card.

Cases: rows 1 to 12 x distinct experts (0, 1, few, the most) x shapes ("all": every slot valid,
"miss": a third with weight 0) x forms (tile, rows; --tp 2: the gather). Repeated experts span rows and lanes. Before
every launch the free L1 and the inputs' padding hold NaN, inf or 3e38, another one for each launch (--clean: not).
The calls of one form after the first have other slots and come from the program cache: a miss there is a failure.
--trace: each form also as a trace, replayed with other inputs.
Each card has half of the hidden columns of every expert, and all slots; one card alone has the first half. Rows 13 to 16 are the layer's call (MoELayer.experts_slots: pieces of 8 rows, tiles, no gather), not recorded.
--alone: each case once more with every second row changed, which must not change a bit of the others.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
    TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python python models/demos/blackhole/nc95/tools/rs_xidx_check.py --out x.json

--expect-diff: the run is a planted error (TT_METAL_RUST_FLAGS=--wrong): ok if every case with a slot is
different. --flags in the json records TT_METAL_RUST_FLAGS. --record: write the results down instead of comparing them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
import zlib
from types import SimpleNamespace

import torch

from models.demos.blackhole.nc95.tools.recorded import Records
from models.demos.blackhole.nc95.tools.unused_rows import UnusedRows, wrong

K, L, H = 10, 768, 4096
PLANTS = (float("nan"), 3e38, float("inf"))
# The matrix unit's sums of 768 products are less exact with longer weights: 1.8e-4 with bf4 and 3.2e-4 with bf8 before h is rounded, by ttnn.matmul too.
# With ttnn's first product in the reference 3.0e-3 becomes 2.3e-4 (bf8, 6 rows, "miss", 1 expert).
BOUND = {"bf4": 3e-3, "bf8": 5e-3}


def case_ids(rows: int, groups: int, shape: str, E: int, rng: random.Random):
    """ids [S], ws [S] with exactly `groups` distinct experts among the valid slots"""
    S = rows * K
    if groups == 0:  # every weight 0 (the reader's nu = 0 path)
        return torch.tensor([rng.randrange(E) for _ in range(S)], dtype=torch.int32), torch.zeros(S)
    experts = rng.sample(range(E), groups)
    valid = list(range(S))
    if shape == "miss":
        rng.shuffle(valid)
        valid = sorted(valid[: max(groups, (2 * S) // 3)])
    ids = [rng.randrange(E) for _ in range(S)]
    ws = [0.0] * S
    order = list(valid)
    rng.shuffle(order)
    for j, s in enumerate(order):  # every group gets at least one slot
        ids[s] = experts[j % groups]
        ws[s] = rng.uniform(0.01, 0.3)
    return torch.tensor(ids, dtype=torch.int32), torch.tensor(ws, dtype=torch.float32)


def reference(lat, ids, ws, w1, w2, clamp=16.0):
    """float64, with bf16 where the kernels round (the first product and relu^2). w1, w2: what the card has"""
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
    ap.add_argument("--format", choices=["bf4", "bf8"], default="bf4", help="of the experts' weights")
    ap.add_argument("--fidelity", choices=["LoFi", "HiFi2", "HiFi3", "HiFi4"], help="not the one that the kernel runs with (xlayout.FIDELITY)")
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 6, 8, 9, 12])
    ap.add_argument("--groups", type=int, nargs="*", default=[0, 1, 5, 1000], help="more than there can be: the most")
    ap.add_argument("--shapes", nargs="*", default=["all", "miss"])
    ap.add_argument("--forms", nargs="*", default=["tile", "rows"])
    ap.add_argument("--tp", type=int, default=1, help="2: the rows form with the gather to both cards")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--plant", choices=["read", "leak"], help="a planted read of the rows that no product reads (tools/unused_rows.py), which finds nothing; leak: the kernel leaves them as they were, and a case has to be different if NaN or inf was in L1 and its first and last row aren't equal, else the same")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--unrecorded", action="store_true", help="also cases that aren't recorded, judged by the reference alone")
    ap.add_argument("--alone", action="store_true", help="also: a row's result doesn't depend on the other rows")
    ap.add_argument("--bound", type=float, help="the largest error against float64, relative to the largest number (default: BOUND)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.bound = BOUND[a.format] if a.bound is None else a.bound
    if a.plant and (a.clean or "tile" in a.forms and a.tp == 1):
        ap.error("--plant needs what --clean leaves out, and only the forms with rows have it")

    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(a.tp, trace_region_size=64 << 20 if a.trace else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL
    from models.demos.blackhole.nc95.tt.moe import MoELayer

    bits8, dtype = a.format == "bf8", ttnn.bfloat8_b if a.format == "bf8" else ttnn.bfloat4_b
    if a.fidelity:
        XL.FIDELITY[8 if bits8 else 4] = getattr(ttnn.MathFidelity, a.fidelity)
    unused = UnusedRows(None, ("buffers",) if a.plant == "read" else (), "buffers" if a.plant == "leak" else None).install()
    records = Records("experts_idx", a.record, a.unrecorded)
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
        """all of the output, with padding, of every card. Without a gather a card has its part alone: put together as a gather does, the
        padding after the rows"""
        out = [x.cpu().to_torch_with_padded_shape().contiguous().view(torch.int32) for x in ttnn.get_device_tensors(o)]
        if a.tp == 1 or tuple(o.shape)[0] == a.tp:
            return out
        T, out = int(tuple(o.shape)[2]), [x.reshape(-1, L) for x in out]
        return [torch.cat([x[:T] for x in out] + [x[T:] for x in out])]

    try:
        def weights(*shape, high):  # by the host, so that they are the same on the simulator and on the cards
            x = torch.empty(1, a.experts, *shape).uniform_(-high, high, generator=g)
            return ttnn.from_torch(x, dtype=dtype, layout=TILE, device=mesh, memory_config=DRAM, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

        w1, w2 = weights(L, H, high=0.08), weights(H, L, high=0.03)
        q1, q2 = (ttnn.to_torch(ttnn.get_device_tensors(w)[0])[0].double() for w in (w1, w2))
        mats = [(q1[..., c * H // 2 : (c + 1) * H // 2], q2[:, c * H // 2 : (c + 1) * H // 2]) for c in range(a.tp)]  # what each card has
        for w in (w1, w2):
            ttnn.deallocate(w)
        w1, w2 = (ttnn.to_device(host(torch.stack([m[i] for m in mats]).float(), dtype, TILE, per_card=True), mesh, memory_config=DRAM) for i in (0, 1))
        back = [[ttnn.to_torch(t)[0].double() for t in ttnn.get_device_tensors(w)] for w in (w1, w2)]
        assert all(torch.equal(back[i][c], mats[c][i]) for i in (0, 1) for c in range(a.tp)), "the halves were rounded again"
        w1b, w2b = XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, w1.shape[-1] // 1024, 0))
        ttnn.deallocate(w1)
        ttnn.deallocate(w2)
        print(f"weights {time.time() - t0:.0f} s", flush=True)

        layer = MoELayer.__new__(MoELayer)
        layer.ops, layer.k, layer.w1, layer.w2 = SimpleNamespace(tp=a.tp), K, w1b, w2b
        layer.d = SimpleNamespace(latent=L, relu2_clamp=16.0)

        def launch(dev, form):
            """the output, and whether the program was built for it"""
            entries = mesh.num_program_cache_entries()
            if int(tuple(dev[0].shape)[2]) > experts_idx.MAX_ROWS:
                o = layer.experts_slots(*dev, rows=form != "tile")
            else:
                o = experts_idx.run(*dev, w1b, w2b, K, 16.0, rows_out=form != "tile", gather=a.tp == 2)
            missed = mesh.num_program_cache_entries() != entries
            if os.environ.get("TT_METAL_DEVICE_PROFILER") == "1":
                for _ in range(300 if os.environ.get("TT_METAL_SIMULATOR") else 0):  # its clock runs while the host talks to it
                    ttnn.to_torch(ttnn.get_device_tensors(dev[1])[0])
                ttnn.ReadDeviceProfiler(mesh)
            return o, missed

        def draw(T, groups, shape, other=""):
            """the same slots on every card. The numbers of a case don't depend on the cases before it, as the recorded results have to fit any choice of them"""
            seed = zlib.crc32(f"{a.seed} {T} {groups} {shape}{other}".encode())
            rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
            most = min(a.experts, T * K if shape == "all" else 2 * T * K // 3)
            ids, w = case_ids(T, min(groups, most), shape, a.experts, rng)
            return torch.randn(T, L, generator=g).bfloat16().float(), ids, w[None].repeat(a.tp, 1)

        for T in a.rows:
            for form in a.forms if a.tp == 1 else ["rows"]:
                first_call = True
                for shape, groups in itertools.product(a.shapes, a.groups):
                    lat, ids, ws = case = draw(T, groups, shape)
                    dev = shaped([ttnn.to_device(t, mesh, memory_config=DRAM) for t in inputs(*case, next(plants))], T)
                    if not a.clean:
                        dirty_l1(old := next(plants))
                    o, missed = launch(dev, form)
                    got = bits(o)
                    for t in (*dev, o):
                        ttnn.deallocate(t)
                    want = torch.cat([reference(lat, ids, w, *m) for w, m in zip(ws, mats)])
                    live = got[0].view(torch.float32).reshape(-1, L)[: want.shape[0]].double()
                    pad = [int((y.view(torch.float32).reshape(-1, L)[want.shape[0]:].contiguous().view(torch.int32) != 0).sum()) for y in got]
                    r = {"rows": T, "form": form, "shape": shape, "groups": [len(set(ids[w != 0].tolist())) for w in ws],
                         "same": records.same(f"tp{a.tp} E{a.experts} seed{a.seed} halves rows{T} {form} {shape} {groups}" + " bf8" * bits8, [lat, ids, ws, q1[0], q2[0]], got),
                         "padding_not_0": sum(pad), "finite": bool(live.isfinite().all()),
                         "err": float((live - want).abs().max() / want.abs().max().clamp(min=1e-30)),
                         "cache_miss": not first_call and missed}
                    if a.tp == 2:  # what the layer gives in the end
                        whole = reference(lat, ids, ws[0], q1, q2)
                        r["err_sum"] = float((live[:T] + live[T:] - whole).abs().max() / whole.abs().max().clamp(min=1e-30))
                    first_call = False
                    if a.alone:  # every second row and its slots are others, the rest has to stay bit for bit
                        lat2, ids2, ws2 = (x.clone() for x in case)
                        lat3, ids3, ws3 = draw(T, 1000, "miss", " others")
                        change = torch.arange(T) % 2 == (T > 1)
                        slots = change.repeat_interleave(K)
                        if T > 1:
                            lat2[change], ids2[slots], ws2[:, slots] = lat3[change], ids3[slots], ws3[:, slots]
                        dev = shaped([ttnn.to_device(t, mesh, memory_config=DRAM) for t in inputs(lat2, ids2, ws2, next(plants))], T)
                        o, _ = launch(dev, form)
                        rows = [(x.reshape(-1, L), y.reshape(-1, L)) for x, y in zip(got, bits(o))]
                        for t in (*dev, o):
                            ttnn.deallocate(t)
                        stay = [i + T * c for c in range(a.tp) for i in range(T) if T == 1 or not change[i]]
                        rest = [i + T * c for c in range(a.tp) for i in range(T) if i + T * c not in stay]
                        r["alone"] = all(torch.equal(x[stay], y[stay]) for x, y in rows)
                        r["others_changed"] = T == 1 or not any(torch.equal(x[rest], y[rest]) for x, y in rows)
                    ends = want.reshape(len(ws), T, L) if a.plant else None
                    seen = a.plant and bool((ends[:, 0] != ends[:, -1]).any())  # the planted read puts row 0 in the place of the last one
                    r["ok"] = not r["padding_not_0"] and not r["cache_miss"] and r.get("alone", True) and r.get("others_changed", True) and (
                        r["same"] != (not math.isfinite(old) and seen) if a.plant == "leak"
                        else r["same"] != bool((ws != 0).any()) if a.expect_diff
                        else r["same"] and r["finite"] and r["err"] <= a.bound)
                    res["cases"].append(r)
                    print(json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
                if a.trace:
                    first, then = draw(T, 5, "miss"), draw(T, 1000, "all")
                    dev = shaped([ttnn.to_device(t, mesh, memory_config=DRAM) for t in inputs(*first, next(plants))], T)
                    eager = []  # the same three calls without a trace
                    def write(case):
                        for h, d in zip(inputs(*case, next(plants)), dev):
                            h = h if d.layout == RM else ttnn.reshape(h, ttnn.Shape(tuple(d.shape)), ttnn.Shape(tuple(d.padded_shape)))
                            ttnn.copy_host_to_device_tensor(h, d)
                    for case in (first, then, first):
                        write(case)
                        o, _ = launch(dev, form)
                        eager.append(bits(o))
                        ttnn.deallocate(o)
                    n = mesh.num_program_cache_entries()
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    o, _ = launch(dev, form)
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    got = []
                    for case in (first, then, first):
                        write(case)
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        got.append(bits(o))
                    eq = lambda x, y: all(torch.equal(p, q) for p, q in zip(x, y))
                    r = {"rows": T, "form": form, "trace": True, "as_eager": [eq(x, y) for x, y in zip(got, eager)],
                         "again": eq(got[0], got[2]), "inputs_matter": not eq(got[0], got[1]),
                         "cache_miss": mesh.num_program_cache_entries() != n}
                    r["ok"] = all(r["as_eager"]) and r["again"] and r["inputs_matter"] and not r["cache_miss"]
                    res["cases"].append(r)
                    print(json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
                    ttnn.release_trace(mesh, tid)
                    ttnn.deallocate(o)
                    for t in dev:
                        ttnn.deallocate(t)
        counts = {k: v for k, v in unused.counts().items() if k == "buffers"}
        res.update(counts=counts, counted=[x for x in wrong(counts, unused.leak) if x.startswith("buffers")])  # moe_grouped doesn't run here
        print("rows that no product reads", counts, res["counted"], flush=True)
    finally:
        records.close()
        res.update(ok=bool(res["cases"]) and all(r["ok"] for r in res["cases"]) and res.get("counted") == [], n=len(res["cases"]),
                   finished=False, load_end=os.getloadavg(), wall_s=round(time.time() - t0, 1))
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    res["finished"] = True
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{res['n']} cases, ok {res['ok']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
