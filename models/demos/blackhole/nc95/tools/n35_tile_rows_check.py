# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: kv_write.tile_rows against the slice + fill_cache pair it replaces in DSA._write_rows_kvp (the small tile K / V
caches, pos < small < pos + T), with and without front rows (kv_write.keep_front first), several (pos, T, small) and
both widths; plus the program count: tile_rows adds at most one program per width, whatever pos and T.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python .../n35_tile_rows_check.py --out f.json   (or a card)

PASS: every cache bitwise equal to the reference (rows < pos and >= small untouched), exit 0; else exit 1.
"""

import argparse
import json
import sys
import time

import torch

CASES = [  # (pos, T, small, front)
    (32, 2048, 2048, 0),
    (32, 2048, 2048, 1),
    (64, 2048, 2048, 31),
    (672, 1536, 2048, 28),
    (992, 1536, 2048, 8),
    (1984, 256, 2048, 16),
    (2016, 64, 2048, 0),
    (0, 4096, 2048, 0),
    (128, 512, 512, 5),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs="*", default=[128, 256])
    ap.add_argument("--out")
    a = ap.parse_args()
    from models.demos.blackhole.nc95.tools.common import load_avg
    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import kv_write

    out = {"load_start": load_avg(), "cases": [], "ok": True}
    t_all = time.time()
    g = torch.Generator().manual_seed(0)

    def dev(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def host(t):
        return ttnn.to_torch(t).contiguous().view(torch.int16)

    try:
        programs = {}
        for W in a.widths:
            for pos, T, small, front in CASES:
                xh = torch.randn(1, 1, T, W, generator=g).bfloat16()
                ch = torch.randn(1, 1, small, W, generator=g).bfloat16()
                # reference: the old path (slice to the small cache's end, keep_front, fill_cache)
                c1, x1 = dev(ch), dev(xh)
                xs = ttnn.slice(x1, [0, 0, 0, 0], [1, 1, small - pos, W])
                if front:
                    kv_write.keep_front(xs, c1, pos, front)
                ttnn.fill_cache(c1, xs, 0, update_idx=pos)
                # new: keep_front on the whole x, tile_rows
                c2, x2 = dev(ch), dev(xh)
                if front:
                    kv_write.keep_front(x2, c2, pos, front)
                e0 = int(mesh.num_program_cache_entries())
                kv_write.tile_rows(x2, c2, pos, small - pos)
                e1 = int(mesh.num_program_cache_entries())
                programs[W] = programs.get(W, 0) + (e1 - e0)
                h1, h2, h0 = host(c1), host(c2), ch.view(torch.int16)
                r = {"W": W, "pos": pos, "T": T, "small": small, "front": front,
                     "bitwise": bool(torch.equal(h1, h2)),
                     "untouched_below": bool(torch.equal(h2[..., :pos, :], h0[..., :pos, :])),
                     "rows_written": bool(torch.equal(h2[..., pos + front: small, :],
                                                      xh.view(torch.int16)[..., front: small - pos, :]))}
                r["ok"] = r["bitwise"] and r["untouched_below"] and r["rows_written"]
                out["ok"] &= r["ok"]
                out["cases"].append(r)
                print("case", json.dumps(r), flush=True)
                for t in (c1, x1, xs, c2, x2):
                    ttnn.deallocate(t)
        out["programs_per_width"] = programs
        # no program per (pos, T): at most one per width (the widths may share one: Wt is a runtime arg)
        out["ok"] &= 1 <= sum(programs.values()) <= len(programs)
    finally:
        out["wall_s"] = round(time.time() - t_all, 1)
        out["load_end"] = load_avg()
        if a.out:
            json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("N35 tile_rows check", "PASS" if out["ok"] else "FAIL", out.get("programs_per_width"), flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
