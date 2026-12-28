# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's product alone (kernels/gemm.rs), on the simulator or a card: every bit of the sorted rows.

They have to be the bits that were written down (tools/recorded.py), whatever the length of the jobs: as map.rs chooses it, and with each of --limits.
Rows that no token has are 0, and the pages behind the last expert's stay as they were. The latent comes as in the model, tiles that to_layout
makes rows. In each fourth row its numbers have any finite bf16 pattern, in half of these below 128, as a huge number hides the small ones of its row.

--half: the card has the first half of the hidden columns of all 512 experts. Then each token's row for each of its experts has to have the bits that the
form with whole experts gives, if the second half of their weights is 0; a sum doesn't change by adding 0.

The time of the product: moe_grouped_rust_time.py. How far it is from float64: moe_grouped_rust_routed.py.
"""

import argparse
import json
import sys
import zlib

import numpy as np
import torch

from models.demos.blackhole.nc95.tools import recorded
from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import NONE, OLD, ROUTES, Bench, routes
from models.demos.blackhole.nc95.tools.moe_grouped_rust_time import weights
from models.demos.blackhole.nc95.tt import runtime as R


def latent(rows, seed):
    """[rows, 768] bf16: normal numbers, in rows 3, 11, .. any finite pattern, in rows 7, 15, .. those below 128"""
    x = (torch.randn(rows, 768, generator=torch.Generator().manual_seed(seed)) * 2.0).bfloat16()
    p = np.random.default_rng(seed).integers(0, 1 << 16, (len(x[3::4]), 768))
    exponent, most = p >> 7 & 255, np.where(np.arange(len(p)) % 2, 134, 255)[:, None]
    p = np.where(exponent >= most, p & 0x807F | exponent % most << 7, p).astype(np.uint16).astype(np.int16)
    x[3::4] = torch.from_numpy(p).view(torch.bfloat16)
    return x


def differences(got, tokens, used):
    """got: the bits [rows, 768] of the sorted rows; tokens: [rows], NONE for a row without a token; used: how many rows the
    experts have. What is wrong, whatever the numbers of the tokens' rows are"""
    live, inside = tokens != NONE, np.arange(len(tokens)) < used
    bad = {"rows without a token": int((got[inside & ~live] != 0).sum()), "rows of no expert": int((got[~inside] != OLD).sum()), "rows not written": int((got[live] == OLD).all(1).sum())}
    if not live.any() or not (got[live] & 0x7FFFFFFF).any():
        bad["nothing to compare"] = 1
    return {k: v for k, v in bad.items() if v}


def whole_rows(b, ids, lat, on_host):
    """{(token, expert): bits of its row} of whole experts, half of whose weights is 0, as `rows`: [tokens, 10, 768], in the order of ids"""
    t, MG, all_ = b.ttnn, b.MG, b.owned
    out, x = np.zeros((*ids.shape, 768), np.int64), b.ids(ids, len(ids), False)
    b.E = 256
    w = weights(b, zeros=True)
    for c in (0, 1):
        b.own(np.arange(256) + 256 * c)
        geo = b.geometry(len(ids), len(ids))
        rl = t.from_torch(on_host[..., 256 * c : 256 * c + 256].contiguous(), dtype=t.float32, layout=t.TILE_LAYOUT, device=b.mesh)
        d = MG.dispatch(x, b.owner, geo)
        map_, rounds = b.read(d.row_map)[:, :10], b.read(d.passes)
        for k in range(geo.max_passes):
            s = MG.F.allocate((1, 1, geo.cap_rows, 768), t.float32, t.ROW_MAJOR_LAYOUT, b.mesh)
            MG.gemm(lat, d, rl, *w, s, pass_index=k, clamp=16.0)
            got, here = bits(t, s), np.zeros(map_.shape, bool)
            here[rounds[k, 0] : rounds[k, 1]] = map_[rounds[k, 0] : rounds[k, 1]] != NONE
            out[here] = got[map_[here]]
            t.deallocate(s)
        b.free([rl, d.row_map, d.sorted_tokens, d.schedule, d.passes])
    b.free([x, *(y.t for y in w)])
    b.E = 512
    b.own(all_)
    return out


def bits(t, x):
    return t.to_torch(x).contiguous().view(torch.int32).numpy().reshape(-1, 768).astype(np.int64) & NONE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[8192, 1024, 256, 32])
    ap.add_argument("--routes", default="mixed", choices=ROUTES)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--limits", type=int, nargs="*", default=[], choices=[1, 2, 3, 4, 5], help="also with jobs of at most this many tile rows")
    ap.add_argument("--expect-diff", action="store_true", help="for TT_METAL_RUST_FLAGS=--wrong")
    ap.add_argument("--half", action="store_true")
    recorded.arguments(ap)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.half:
        a.experts, a.unrecorded = 512, True
    records = recorded.Records("moe_grouped_gemm", a.record, a.unrecorded)
    mesh, res = R.open_mesh(1), {"args": vars(a), "runs": [], "ok": False}
    try:
        b = Bench(mesh, 0, a.experts)
        t, MG, rust = b.ttnn, b.MG, b.rust
        w = weights(b, half=a.half)
        for rows in a.sizes:
            key = f"{rows} rows, {a.routes}, {a.experts} experts"
            seed = zlib.crc32(key.encode())
            on_host = latent(rows, seed), torch.rand(1, 1, rows, b.E, generator=torch.Generator().manual_seed(seed)) * 0.5 + 0.05
            ids = routes(a.routes, rows, b.owned, np.random.default_rng(seed))
            lat = t.to_layout(t.from_torch(on_host[0].view(1, 1, rows, 768), dtype=t.bfloat16, layout=t.TILE_LAYOUT, device=mesh), t.ROW_MAJOR_LAYOUT)
            rl = t.from_torch(on_host[1], dtype=t.float32, layout=t.TILE_LAYOUT, device=mesh)
            whole = whole_rows(b, ids, lat, on_host[1]) if a.half else None
            geo, x, bad = b.geometry(rows, rows), b.ids(ids, rows, False), {}
            for limit in (0, *a.limits):
                d = MG.Dispatch(geo, *rust.dispatch(x, b.owner, geo, limit)) if limit else MG.dispatch(x, b.owner, geo)
                s = t.from_torch(torch.full((1, 1, geo.cap_rows, 768), OLD, dtype=torch.int32).view(torch.float32), dtype=t.float32, layout=t.ROW_MAJOR_LAYOUT, device=mesh)
                MG.gemm(lat, d, rl, *w, s, pass_index=0, clamp=16.0)
                got = bits(t, s)
                # Pages of tile rows that no expert has are never written.
                tiles, tokens = int(b.read(d.schedule)[: geo.columns, 1].sum()), b.read(d.sorted_tokens)[: geo.cap_tiles].reshape(-1)
                tokens[tiles * 32 :] = NONE
                name, y = f"limit {limit}" if limit else "as served", differences(got, tokens, tiles * 32)
                if not records.same(key, [*on_host, ids], [got[tokens != NONE]]):
                    y["bits"] = "not the recorded ones"
                if a.half:
                    map_ = b.read(d.row_map)[:, :10]
                    n = int((map_ == NONE).sum()) or int((got[map_] != whole).sum())
                    if n:
                        y["bits"] = f"{n} are not those of whole experts"
                if y:
                    bad[name] = y
                b.free([s, d.row_map, d.sorted_tokens, d.schedule, d.passes])
            b.free([x, lat, rl])
            r = {"rows": rows, "tile rows": tiles, "limit": rust.chosen(tiles, geo.columns, b.E), "bad": bad, "numbers": int((tokens != NONE).sum()) * 768, "last row": tiles * 32 - 1}
            res["runs"].append(r)
            print("GEMM", json.dumps(r), flush=True)
        res["plans"] = rust.STATS
        res["ok"] = bool(res["runs"]) and all(bool(r["bad"]) == a.expect_diff for r in res["runs"])
        if res["ok"] or not a.record:
            records.close()
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", len(res["runs"]), "cases", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
