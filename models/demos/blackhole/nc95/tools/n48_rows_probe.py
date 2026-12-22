# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N48 step 1 probe (simulator x2 or a card): the facts the row-range copies build on.

  pages    kvp (bf16 ROW_MAJOR [1, 1, S, 512]) and ik (bf16 TILE [1, 1, S, 128]) rows [r, r + n) are one contiguous
           page range: kv_rows copies rows of known data (off-grid r, n ending mid-tile is rounded up to the tile) into
           a staging pair at row j * C; the staging rows must equal the source rows, and rows outside must be untouched
  dev0     D2H of one device's buffer of a replicated mesh tensor (get_device_tensors(t)[0]) into a host tensor
  h2d      one host replica into both devices' buffers of a mesh tensor: (a) copy_host_to_device_tensor(host, mesh t),
           (b) per device; the device rows read back equal on both cards
  rows     a gather -> D2H -> H2D -> scatter round trip of rows [0, h) for h off-grid / mid-tile: bitwise vs the source

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n48_rows_probe.py --out p.json
"""

import argparse
import json
import time
import traceback

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=512, help="cache rows S")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--states", type=int, default=2)
    a = ap.parse_args()
    out = {"args": vars(a), "checks": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import kv_rows as K

    S, C, NS = a.rows, a.chunk, a.states
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def dev(x, layout):
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=mesh, mesh_mapper=rep, memory_config=DRAM)

    def cards(t):
        return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]

    def check(name, fn):
        t0 = time.time()
        try:
            r = fn()
            ok = bool(r.pop("ok")) if isinstance(r, dict) else bool(r)
            out["checks"][name] = {"ok": ok, **(r if isinstance(r, dict) else {}), "s": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001 (a probe: record and go on)
            out["checks"][name] = {"ok": False, "error": repr(e)[:400], "tb": traceback.format_exc()[-1500:]}
        print(name, json.dumps(out["checks"][name])[:600], flush=True)

    g = torch.Generator().manual_seed(48)
    src_kv = [torch.randn(1, 1, S, 512, generator=g).bfloat16() for _ in range(NS)]
    src_ik = [torch.randn(1, 1, S, 128, generator=g).bfloat16() for _ in range(NS)]
    pairs = [K.Pair(dev(k, ttnn.ROW_MAJOR_LAYOUT), dev(i, ttnn.TILE_LAYOUT)) for k, i in zip(src_kv, src_ik)]
    stage = [K.Pair(dev(torch.zeros(1, 1, NS * C, 512).bfloat16(), ttnn.ROW_MAJOR_LAYOUT),
                    dev(torch.zeros(1, 1, NS * C, 128).bfloat16(), ttnn.TILE_LAYOUT)) for _ in range(2)]

    def pages():
        r0, n = 96, 64  # off the chunk grid, two row tiles
        K.run([K.Job(p, r0, stage[0], j * C, n) for j, p in enumerate(pairs)])
        kv, ik = cards(stage[0].kv), cards(stage[0].ik)
        bad = []
        for c in range(2):
            for j in range(NS):
                if not torch.equal(kv[c][0, 0, j * C : j * C + n], src_kv[j][0, 0, r0 : r0 + n]):
                    bad.append(f"kv card{c} state{j}")
                if not torch.equal(ik[c][0, 0, j * C : j * C + n], src_ik[j][0, 0, r0 : r0 + n]):
                    bad.append(f"ik card{c} state{j}")
                if kv[c][0, 0, j * C + n : (j + 1) * C].abs().sum() != 0 or ik[c][0, 0, j * C + n : (j + 1) * C].abs().sum() != 0:
                    bad.append(f"outside card{c} state{j}")
        return {"ok": not bad, "bad": bad}

    host = {}

    def dev0():
        d0 = ttnn.get_device_tensors(stage[0].kv)[0]
        h = ttnn.allocate_tensor_on_host(d0.spec, d0.device())
        ttnn.copy_device_to_host_tensor(d0, h, blocking=True)
        x = ttnn.to_torch(h)
        host["kv"] = h
        d1 = ttnn.get_device_tensors(stage[0].ik)[0]
        hi = ttnn.allocate_tensor_on_host(d1.spec, d1.device())
        ttnn.copy_device_to_host_tensor(d1, hi, blocking=True)
        host["ik"] = hi
        return {"ok": torch.equal(x, cards(stage[0].kv)[0]) and torch.equal(ttnn.to_torch(hi), cards(stage[0].ik)[0]),
                "host_shape": list(x.shape)}

    def h2d_a():
        ttnn.copy_host_to_device_tensor(host["kv"], stage[1].kv)
        ttnn.copy_host_to_device_tensor(host["ik"], stage[1].ik)
        kv, ik = cards(stage[1].kv), cards(stage[1].ik)
        ref_kv, ref_ik = ttnn.to_torch(host["kv"]), ttnn.to_torch(host["ik"])
        return {"ok": all(torch.equal(x, ref_kv) for x in kv) and all(torch.equal(x, ref_ik) for x in ik)}

    def h2d_b():
        z = [K.Pair(dev(torch.zeros(1, 1, NS * C, 512).bfloat16(), ttnn.ROW_MAJOR_LAYOUT),
                    dev(torch.zeros(1, 1, NS * C, 128).bfloat16(), ttnn.TILE_LAYOUT))]
        for t, h in ((z[0].kv, host["kv"]), (z[0].ik, host["ik"])):
            for d in ttnn.get_device_tensors(t):
                ttnn.copy_host_to_device_tensor(h, d)
        kv, ik = cards(z[0].kv), cards(z[0].ik)
        return {"ok": all(torch.equal(x, ttnn.to_torch(host["kv"])) for x in kv) and
                all(torch.equal(x, ttnn.to_torch(host["ik"])) for x in ik)}

    def rows():
        res = {}
        for h in (1, 37, C + 5, 2 * C + 31, S - 3):
            r32 = -(-h // 32) * 32
            dst = [K.Pair(dev(torch.zeros(1, 1, S, 512).bfloat16(), ttnn.ROW_MAJOR_LAYOUT),
                          dev(torch.zeros(1, 1, S, 128).bfloat16(), ttnn.TILE_LAYOUT)) for _ in range(NS)]
            for i in range(-(-r32 // C)):
                lo, n = i * C, min(C, r32 - i * C)
                b = stage[i % 2]
                K.run([K.Job(p, lo, b, j * C, n) for j, p in enumerate(pairs)])
                hs = []
                for t in (b.kv, b.ik):
                    d0 = ttnn.get_device_tensors(t)[0]
                    hh = ttnn.allocate_tensor_on_host(d0.spec, d0.device())
                    ttnn.copy_device_to_host_tensor(d0, hh, blocking=True)
                    hs.append(hh)
                b2 = stage[(i + 1) % 2]  # restore through the other buffer (both carry data: a real overwrite)
                ttnn.copy_host_to_device_tensor(hs[0], b2.kv)
                ttnn.copy_host_to_device_tensor(hs[1], b2.ik)
                K.run([K.Job(b2, j * C, d, lo, n) for j, d in enumerate(dst)])
            ok = True
            for j, d in enumerate(dst):
                for c, (x, y) in enumerate(zip(cards(d.kv), cards(d.ik))):
                    ok &= torch.equal(x[0, 0, :r32], src_kv[j][0, 0, :r32]) and torch.equal(y[0, 0, :r32], src_ik[j][0, 0, :r32])
                    ok &= x[0, 0, r32:].abs().sum().item() == 0 and y[0, 0, r32:].abs().sum().item() == 0
            res[str(h)] = bool(ok)
        return {"ok": all(res.values()), "cases": res}

    try:
        check("pages", pages)
        check("dev0", dev0)
        if out["checks"]["dev0"]["ok"]:
            check("h2d_a", h2d_a)
            check("h2d_b", h2d_b)
            check("rows", rows)
    finally:
        out["ok"] = all(c["ok"] for c in out["checks"].values())
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("ALL OK" if out["ok"] else "FAIL", flush=True)
    raise SystemExit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
