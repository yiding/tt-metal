# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N20: experts_idx per-call cost on real device routing (the N14 dumps), expert dedup on vs off, one card.

Each call replays one (verify step, layer) of an N14 dump (tools/n14_route_dump.py, greedy MTP depth 3) as one card
sees it: local ids = global - 256 c, slot weight 0 off the card. Configurations (rows):

  v3     depth-2 verify (the default): rows 0..2 of a depth-3 verify step (the same routing statistics; the depth-2
         verify rows are the committed token + 2 drafts)
  v4     depth-3 verify: rows 0..3
  b2v3   B=2 lanes at depth 2: v3 rows of two different items (6 rows)
  d3/d4  the MTP layer's draft pass at depth 2 / 3 (draft_ids rows 0..2 / 0..3; slot weights 0.1: not dumped)
  r1     one row (row 0 of a verify step: plain decode; no dedup possible)

Random bfp4 experts (E = 256 per card, banked layout as the model's default) and latent rows; each call's output with
dedup on is compared bitwise with dedup off. Timing: one trace of all the configuration's calls, replayed (µs / call).

    cd $WS && /data/tools/tt-hw -n nc95-n20 python models/demos/blackhole/nc95/tools/n20_xidx_replay.py --out r.json
"""

import argparse
import glob
import json
import os
import random
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

K, LOCAL = 10, 256


def calls_for(cfg, dumps, n, card, rng):
    """n calls of configuration cfg: (ids int [S] local, ws float [S] (0 off card))"""
    out = []
    names = sorted(dumps)
    while len(out) < n:
        a = dumps[rng.choice(names)]
        s = rng.randrange(a["ver_ids"].shape[0])
        layer = rng.randrange(a["ver_ids"].shape[2])
        if cfg in ("v3", "v4", "r1"):
            r = {"v3": 3, "v4": 4, "r1": 1}[cfg]
            ids, w = a["ver_ids"][s, :r, layer], a["ver_w"][s, :r, layer].float()
        elif cfg == "b2v3":
            b = dumps[rng.choice([x for x in names if x is not a] or names)]
            s2 = rng.randrange(b["ver_ids"].shape[0])
            ids = torch.cat([a["ver_ids"][s, :3, layer], b["ver_ids"][s2, :3, layer]])
            w = torch.cat([a["ver_w"][s, :3, layer], b["ver_w"][s2, :3, layer]]).float()
        else:
            r = int(cfg[1:])
            ids = a["draft_ids"][s, :r]
            w = torch.full(ids.shape, 0.1)
        ids, w = ids.reshape(-1).long(), w.reshape(-1)
        on = (ids // LOCAL) == card
        out.append((torch.where(on, ids - LOCAL * card, torch.zeros_like(ids)), torch.where(on, w, torch.zeros_like(w))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="/data/q38fn-ws/validation/nc95-n14/dumps")
    ap.add_argument("--configs", nargs="*", default=["r1", "v3", "v4", "b2v3", "d3", "d4"])
    ap.add_argument("--calls", type=int, default=112, help="calls per configuration and card")
    ap.add_argument("--cards", type=int, nargs="*", default=[0, 1], help="routing as card c sees it (run on one card)")
    ap.add_argument("--experts", type=int, default=LOCAL, help="experts in DRAM (< 256: ids mod E, sim smoke only)")
    ap.add_argument("--replays", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    dumps = {}
    for f in sorted(glob.glob(os.path.join(a.dumps, "*.pt"))):
        d = torch.load(f)
        if d["ver_ids"].shape[0]:
            dumps[os.path.basename(f)] = d
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    g = torch.Generator().manual_seed(a.seed)
    rng = random.Random(a.seed)
    E, H, L, clamp = a.experts, 4096, 768, 16.0
    kw = dict(layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    t0 = time.time()
    def rand_w(shape, sc):  # on device (host bf4 conversion of 2 x 805M values would hold the card for minutes)
        try:
            return ttnn.rand(shape, device=mesh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, low=-sc, high=sc, seed=a.seed + 1)
        except Exception as ex:  # noqa: BLE001
            print(f"ttnn.rand failed ({ex}); host weights", flush=True)
            return ttnn.from_torch((torch.randn(*shape, generator=g) * sc).bfloat16(), dtype=ttnn.bfloat4_b, **kw)

    w1 = rand_w([1, E, L, H], 0.08)
    w2 = rand_w([1, E, H, L], 0.03)
    w1b = XL.Banked(*XL.relayout(w1, 1, 1, 0))
    w2b = XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0))
    ttnn.deallocate(w1)
    ttnn.deallocate(w2)
    print(f"weights {time.time() - t0:.0f} s", flush=True)
    res = {"meta": {"load": open("/proc/loadavg").read().split()[:3], "calls": a.calls, "experts": E,
                    "items": len(dumps)}, "rows": []}
    try:
        for cfg in a.configs:
            for card in a.cards:
                calls = calls_for(cfg, dumps, a.calls, card, rng)
                T = calls[0][0].numel() // K
                dev = []
                for ids, ws in calls:
                    lat = ttnn.from_torch(torch.randn(1, 1, T, L, generator=g), dtype=ttnn.bfloat16, **kw)
                    it = ttnn.from_torch((ids % E).view(1, 1, 1, -1).to(torch.int32), dtype=ttnn.uint16,
                                         layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    wt = ttnn.from_torch(ws.view(1, 1, -1, 1), dtype=ttnn.float32, **kw)
                    dev.append((lat, it, wt))
                nv = [int((ws != 0).sum()) for _, ws in calls]
                nu = [len(set((ids[ws != 0] % E).tolist())) for ids, ws in calls]
                outs = {}
                for dd in (0, 1):
                    outs[dd] = [ttnn.to_torch(experts_idx.run(lat, it, wt, w1b, w2b, K, clamp, dedup=dd))
                                for lat, it, wt in dev]
                bitwise = all(torch.equal(x, y) for x, y in zip(outs[0], outs[1]))
                us = {}
                for dd in (0, 1, 0, 1):
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    for lat, it, wt in dev:
                        experts_idx.run(lat, it, wt, w1b, w2b, K, clamp, dedup=dd)
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    t1 = time.perf_counter()
                    for _ in range(a.replays):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    ttnn.release_trace(mesh, tid)
                    us.setdefault(dd, []).append(round((time.perf_counter() - t1) / (a.replays * len(dev)) * 1e6, 2))
                r_ = {"cfg": cfg, "card": card, "rows": T, "nv_mean": sum(nv) / len(nv), "nu_mean": sum(nu) / len(nu),
                      "bitwise": bitwise, "us_off": us[0], "us_on": us[1],
                      "saving_us": round(min(us[0]) - min(us[1]), 2), "load": open("/proc/loadavg").read().split()[:3]}
                print(json.dumps(r_), flush=True)
                res["rows"].append(r_)
                for t in dev:
                    for x in t:
                        ttnn.deallocate(x)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
