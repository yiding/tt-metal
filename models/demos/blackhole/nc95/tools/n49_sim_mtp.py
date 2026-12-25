# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N49 (H2) in-model check, light (simulator-sized, TP2, one trunk block, no head): NC95Device.mtp_x (the fused MTP
layer, _mtp_x_fused) with the MTP AR fold on vs off (model.MTP_AR_FOLD). Per arm, from a fresh drafter state:
mtp_x(3 rows at 0), mtp_x(1 row at 3), mtp_x(1 row at 4); every returned hidden must be bitwise equal between the arms,
and the fold must have run in the "on" arm (resid.run add= calls and N39 unshards counted).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 python .../n49_sim_mtp.py --out f.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0])
    ap.add_argument("--max-ctx", type=int, default=256)
    ap.add_argument("--seed", type=int, default=49)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.fused import ar_rows, resid

    cnt = {"fold": 0, "unshard": 0}
    run_orig, un_orig = resid.run, ar_rows.unshard

    def run_count(*args, **kw):
        cnt["fold"] += kw.get("add") is not None
        return run_orig(*args, **kw)

    def un_count(*args, **kw):
        cnt["unshard"] += 1
        return un_orig(*args, **kw)

    resid.run, ar_rows.unshard = run_count, un_count
    t_start = time.time()
    res = {}
    try:
        m = M.NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=False)
        g = torch.Generator().manual_seed(a.seed)
        D = m.d.dim
        hid = (torch.randn(1, 1, 6, D, generator=g) * 0.5).to(torch.bfloat16)
        rep = ttnn.ReplicateTensorToMesh(mesh)

        def dev(x):
            return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

        for arm in ("off", "on"):
            M.MTP_AR_FOLD = arm == "on"
            cnt.update(fold=0, unshard=0)
            st = m.new_state(mtp=True)
            hs = []
            for p0, p1 in ((0, 3), (3, 4), (4, 5)):  # multi-row int pos = a prefill chunk (tile-aligned)
                e = m.embed(torch.as_tensor(toks[p0 + 1:p1 + 1], dtype=torch.long))
                h = m.mtp_x(e, dev(hid[:, :, p0:p1]), st, p0)
                m.masks.clear()
                hs.append(torch.stack(R.card_tensors(h)))
            res[arm] = {"h": hs, **cnt}
            print(arm, dict(cnt), "rows", [int(h.shape[-2]) for h in hs], flush=True)
        eq = [torch.equal(x, y) for x, y in zip(res["off"]["h"], res["on"]["h"])]
        finite = all(bool(torch.isfinite(x.float()).all()) for x in res["on"]["h"])
        out["h_bitwise"] = eq
        out["counts"] = {k: {c: v[c] for c in ("fold", "unshard")} for k, v in res.items()}
        out["finite"] = finite
        out["ok"] = all(eq) and finite and res["on"]["fold"] == 6 and res["off"]["fold"] == 0 and \
            res["on"]["unshard"] > res["off"]["unshard"]
    finally:
        resid.run, ar_rows.unshard = run_orig, un_orig
        R.close_mesh(mesh)
    out["secs"] = round(time.time() - t_start, 1)
    out["load_end"] = load_avg()
    print("RESULT", "ALL OK" if out.get("ok") else "MISMATCH", {k: out.get(k) for k in ("h_bitwise", "counts", "finite")},
          flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0 if out.get("ok") else 1  # N35 exit-code rule: a queue stops on the rc


if __name__ == "__main__":
    sys.exit(main())
