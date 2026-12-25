# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53 unit check of the grammar mask program (simulator or cards): tt/fused/logit_mask on random fp32 logits against
torch, bit for bit: rows without a set, sets of every density, one-token sets, and the argmax read from
the masked logits.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n53_sim_mask.py --rows 3 6 --out f.json
"""

import argparse
import json
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import grammar as GR
from models.demos.blackhole.nc95.tt import runtime as R

V = 262144


def make_mask(kind, rng):
    b = np.zeros(V, dtype=bool)
    if kind == "all":
        b[:] = True
    elif kind == "one_hi":
        b[V - 5] = True
    elif kind == "few":
        b[rng.choice(V, 40, replace=False)] = True
    elif kind == "half":
        b[rng.random(V) < 0.5] = True
    elif kind == "most":
        b[:] = True
        b[rng.choice(V, 3000, replace=False)] = False
    elif kind == "range":  # whole tiles and faces of both states
        b[1000:90000] = True
        b[200000:200016] = True
    return np.packbits(b, bitorder="little").view(np.int32).copy(), b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[3, 6])
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"args": vars(a), "load_start": load_avg(), "checks": []}
    mesh = R.open_mesh(a.tp, trace_region_size=1 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_argmax

    rng = np.random.default_rng(5)
    ok_all = True
    try:
        smap = ttnn.ShardTensorToMesh(mesh, dim=3)
        tab = GR.MaskTable(mesh, V, a.tp, slots=max(a.slots, max(a.rows)))
        ar = ttnn.from_torch(torch.arange(V, dtype=torch.float32).view(1, 1, 1, V), dtype=ttnn.float32,
                             layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=smap, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        kinds = ["few", None, "half", "one_hi", "most", "range", "all"]
        for T in a.rows:
            tab.warm(T)
            for rnd in range(2):
                ks = [kinds[(i + 3 * rnd) % len(kinds)] for i in range(T)]
                mk = [None if k is None else make_mask(k, rng) for k in ks]
                lg = torch.from_numpy(rng.normal(0, 4, (T, V)).astype(np.float32))
                d = ttnn.from_torch(lg.view(1, 1, T, V), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=smap, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                want = lg.clone()
                for r, x in enumerate(mk):
                    if x is not None:
                        want[r][torch.from_numpy(~x[1])] = float("-inf")
                t0 = time.time()
                tab.set_rows([None if x is None else x[0] for x in mk])
                tab.apply(d)
                ttnn.synchronize_device(mesh)
                t1 = time.time()
                got = R.to_host(d, mesh, dim=-1).reshape(T, V)
                bits = bool((got.numpy().view(np.uint32) == want.numpy().view(np.uint32)).all())
                pair = head_argmax.run(d, ar)
                ph = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(pair)], dim=0)
                best = ph.reshape(a.tp, -1, 2)
                top = [int(best[int(torch.argmax(best[:, r, 0])), r, 1]) for r in range(T)]
                arg = top == want.argmax(-1).tolist()
                ks_ok = {"T": T, "kinds": ks, "bits": bits, "argmax": arg, "idx_uploads": dict(tab.cache.stats),
                         "wall_s": round(t1 - t0, 2)}
                out["checks"].append(ks_ok)
                ok_all &= bits and arg
                print(ks_ok, flush=True)
                ttnn.deallocate(d)
    finally:
        R.close_mesh(mesh)
    out["ok"] = bool(ok_all)
    json.dump(out, open(a.out, "w"), indent=1)
    print("ok", ok_all, flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
