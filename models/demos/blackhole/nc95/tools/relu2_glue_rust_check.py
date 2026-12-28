# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""relu2 and dsa_glue, one device, simulator or card: the same bits as those that the first kernels, in C++, gave (recorded.py).

Inputs of any bits: infinity, NaN and denormal numbers too. What an output doesn't get from the kernel is 0 (rows of the last tiles behind those of
relu2's x) or stays as it is (o_unpack's other rows). Before each launch L1 has NaN and infinity in it, and the output's memory other bits.
- step: relu2.run, also with the shard for the next product.  prompt: relu2.run_rows.  q, o: q_pack and o_unpack

TT_METAL_RUST_FLAGS=--wrong has to make each part fail."""

import argparse
import json
import sys
import time

PARTS = ("step", "prompt", "q", "o")


def main():
    from models.demos.blackhole.nc95.tools import recorded

    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=list(PARTS), choices=PARTS)
    ap.add_argument("--small", action="store_true", help="only sizes for the simulator")
    ap.add_argument("--folder", help="of the records, instead of tools/recorded")
    ap.add_argument("--out", required=True)
    recorded.arguments(ap)
    a = ap.parse_args()
    recorded.FOLDER = a.folder or recorded.FOLDER
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import dsa_glue, l1_fill, relu2

    TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    records = recorded.Records("relu2_glue", a.record, a.unrecorded)
    res, t0 = {"args": vars(a), "ok": False, "results": []}, time.time()
    mesh = R.open_mesh(1)

    def anything(key, *shape):
        """bf16: a quarter any bits, the rest usual numbers"""
        g = torch.Generator().manual_seed(sum(map(ord, key)))
        x = (torch.randn(shape, generator=g) * 12).bfloat16().view(torch.int16)
        return torch.where(torch.rand(shape, generator=g) < 0.25, torch.randint(-(1 << 15), 1 << 15, shape, generator=g, dtype=torch.int16), x).view(torch.bfloat16)

    def up(x, layout=TILE, config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=mesh, memory_config=config)

    def down(t):
        """with the padding"""
        full = ttnn.Shape(list(t.padded_shape))
        return ttnn.to_torch(ttnn.reshape(t, full, full) if t.layout == TILE and list(t.shape) != list(t.padded_shape) else t).contiguous().view(torch.int16)

    def dirty(*like):
        """other bits in L1 and in the memory that the next tensors get"""
        old = [up(torch.full(shape, 0x7FC0, dtype=torch.int16).view(torch.bfloat16), layout, config) for shape, layout, config in like]
        l1_fill.fill(mesh)
        for t in old:
            ttnn.deallocate(t)

    def case(key, inputs, run, results):
        """run(): the kernel's outputs. results(outputs): ([what is compared with the records], whether all else is as it should be)"""
        out = run()
        got, rest = results([down(t) for t in out])
        row = {"case": key, "bits": records.same(key, inputs, got), "rest": bool(rest) or a.record}
        for t in out:
            ttnn.deallocate(t)
        res["results"].append(row)
        print("CASE", row, f"{time.time() - t0:.0f}s", flush=True)

    def relu(part, rows, hidden, cores=None):
        key = f"{part} {rows} {hidden} {cores}"
        x = anything(key, 1, 1, -(-rows // 32) * 32, hidden)
        t = ttnn.reshape(up(x), ttnn.Shape([1, 1, rows, hidden]), ttnn.Shape(list(x.shape)))
        shard = dsmm.act_config(hidden, cores) if cores else None

        def run():
            dirty((x.shape, TILE, ttnn.DRAM_MEMORY_CONFIG), *([(x.shape, TILE, shard)] if cores else []))
            out = relu2.run_rows(t, 16.0) if part == "prompt" else relu2.run(t, 16.0, shard=shard)
            return out if cores else [out]

        case(key, [x[:, :, :rows]], run, lambda got: ([g[:, :, :rows] for g in got], all(not g[:, :, rows:].any() for g in got)))
        ttnn.deallocate(t)

    def q(rows, heads):
        key = f"q {rows} {heads}"
        x = anything(key, 1, 1, rows, heads * 256)
        t = up(x)
        case(key, [x], lambda: (dirty(((1, 16, rows, 512), RM, ttnn.DRAM_MEMORY_CONFIG)), [dsa_glue.q_pack(t, heads)])[1], lambda got: (got, True))
        ttnn.deallocate(t)

    def o(rows, heads, start, all_rows):
        key = f"o {rows} {heads} {start} {all_rows}"
        x, before = anything(key, 1, 16, rows, 256), anything(key + "before", 1, 1, all_rows, heads * 256)
        t = up(x, RM)

        def run():
            out = up(before)
            dirty()
            return [dsa_glue.o_unpack(t, out, start, heads)]

        def results(got):
            rest = torch.ones(all_rows, dtype=torch.bool)
            rest[start : start + rows] = False
            return [got[0][:, :, ~rest]], torch.equal(got[0][:, :, rest], down_of(before)[:, :, rest])

        down_of = lambda y: y.contiguous().view(torch.int16)  # noqa: E731
        case(key, [x], run, results)
        ttnn.deallocate(t)

    try:
        n = mesh.num_program_cache_entries()
        programs = {}
        for part, cases, f in (
            ("step", [(1, 2048), (3, 2048, 8), (16, 2048, 8), (9, 6144, 16), (12, 6144), (32, 1024), (17, 2048)], lambda *c: relu("step", *c)),
            ("prompt", [(64, 192), (90, 2048)] + ([] if a.small else [(1000, 2048), (8192, 2048), (8192, 6144)]), lambda *c: relu("prompt", *c)),
            ("q", [(32, 4), (96, 4), (64, 16)] + ([] if a.small else [(2048, 4), (8192, 4)]), q),
            ("o", [(32, 4, 32, 96), (64, 4, 0, 64)] + ([] if a.small else [(2048, 4, 4096, 8192), (8192, 4, 0, 8192)]), o)):
            if part in a.parts:
                for c in cases:
                    f(*c)
                programs[part], n = mesh.num_program_cache_entries() - n, mesh.num_program_cache_entries()
        res["programs"] = programs  # with those of the check itself
        res["ok"] = len(res["results"]) > 0 and all(r["bits"] and r["rest"] for r in res["results"])
        records.close()
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", len(res["results"]), "cases, different:", [r["case"] for r in res["results"] if not (r["bits"] and r["rest"])], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
