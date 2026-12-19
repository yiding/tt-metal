# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N17: moe_route row-position probe on the card with a captured real logits row (n17_moe_bisect's .pt dump): the row
placed at every tile row 0..T-1 of a T-row call (other rows: the dump's other rows), its dense routing weights compared
with the row at position 0.

    run_py.sh n17_route_pos --dump mbis3.json.pt --call 4 --rows 6 16 --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--call", type=int, required=True, help="MoE call index (order of the MoE layers)")
    ap.add_argument("--rows", type=int, nargs="*", default=[6, 16])
    ap.add_argument("--src-row", type=int, default=5, help="row of the b2 capture to move around")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = torch.load(a.dump, weights_only=False)
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as MODEL
    from models.demos.blackhole.nc95.tt.fused import moe_route as MR

    out = {"args": vars(a), "runs": []}
    try:
        m = MODEL.NC95Device(mesh, max_ctx=2048, load_mtp=False)
        lay = [L["ffn_mod"] for L in m.layers.values() if hasattr(L.get("ffn_mod"), "route_slots")][a.call]
        lg = [x.reshape(-1, x.shape[-1]) for x in d["b2"]["logits"]]  # per card (replicated: identical)
        n_src = lg[0].shape[0]
        for T in a.rows:
            res = []
            for p in range(T):
                rows = [lg[0][(p + 1 + i) % n_src] for i in range(T)]
                rows[p] = lg[0][a.src_row]
                x = torch.stack(rows)
                t = ttnn.from_torch(x.reshape(1, 1, T, -1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                w, _, _ = MR.run(t, lay.bias_rep, lay.card_off_u, k=lay.k, e_local=lay.E, scale=lay.scale)
                res.append(ttnn.to_torch(ttnn.get_device_tensors(w)[0]).float().reshape(T, -1)[p])
            eq = [bool(torch.equal(res[p], res[0])) for p in range(T)]
            out["runs"].append({"rows": T, "eq_pos0": eq})
            print("rows", T, "eq to position 0:", eq, flush=True)
    finally:
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
