# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N48 step 1 check (simulator x2 or a card): DeviceOps.save_kv / restore_kv through the row-range path (staging pair
from tt/serving.open_kv_staging) vs the whole-tensor path, on a block subset with a DSA layer and the MTP drafter, two
lane states. Per lane and h (the prompt end, an off-grid h, an h ending mid-tile): save rows [0, h), overwrite the lane
with another prompt, restore, and compare every DSA / MTP cache per card: rows [0, ceil32(h)) of kvp / ik and the whole
small K / V must equal the saved state (row path and whole path alike). NC95_PREFIX_VERIFY=1 also checks each chunk's
replicas and host bytes.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_PREFIX_VERIFY=1 python .../n48_rows_sim.py --out r.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=[3])
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--lens", type=int, nargs=2, default=[150, 77])
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    out = {"args": vars(a), "load_start": load_avg(), "cases": []}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import prefix_store as PS
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.prefix_cache import DeviceOps
    from models.demos.blackhole.nc95.tt.serving import open_kv_staging

    def cards(t):
        return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]

    def caches(st):
        r = {}
        for i, s in enumerate(PS.dsa_states(m, st)):
            for nm in ("kvp", "ik", "k", "v"):
                r[f"{i}_{nm}"] = cards(s[nm])
        return r

    ok_all = True
    t_all = time.time()
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=2)
        states = [m.new_state(mtp=True) for _ in range(2)]
        out["staging"] = open_kv_staging(m, states)
        assert out["staging"].get("on"), out["staging"]
        rows_ops = DeviceOps(m, states, a.seg)
        whole_ops = DeviceOps(m, states, a.seg, transfers=PS.Transfers(mesh))
        prompts = [toks[: a.lens[0]], toks[700 : 700 + a.lens[1]]]
        for l, st in enumerate(states):
            m.reset_state(st)
            m.prefill(prompts[l], st, seg=a.seg, mtp=True)
        # scramblers: each lane's whole caches (another history for the other lane), whole-tensor path
        full = [whole_ops.save_kv(l, len(prompts[l])) for l in range(2)]
        refs = [caches(st) for st in states]
        for l, st in enumerate(states):
            P = len(prompts[l])
            for h in sorted({P, 45, 64 + 17}):
                if h > P:
                    continue
                rec = {"lane": l, "h": h}
                for arm, ops in (("rows", rows_ops), ("whole", whole_ops)):
                    whole_ops.restore_kv(l, full[l])  # the lane's own full state
                    t0 = time.time()
                    img = ops.save_kv(l, h)
                    t1 = time.time()
                    whole_ops.restore_kv(l, full[1 - l])  # the lane holds another history
                    t2 = time.time()
                    ops.restore_kv(l, img)
                    t3 = time.time()
                    got = caches(st)
                    r32 = -(-h // 32) * 32
                    bad = []
                    for k, xs in refs[l].items():
                        for c, (x, y) in enumerate(zip(xs, got[k])):
                            same = torch.equal(x, y) if k.endswith(("_k", "_v")) else torch.equal(x[..., :r32, :], y[..., :r32, :])
                            if not same:
                                bad.append(f"{k}@card{c}")
                    rec[arm] = {"ok": not bad, "bad": bad[:8], "rows_image": isinstance(img.tensors, PS.RowsPayload),
                                "nbytes": img.nbytes, "save_s": round(t1 - t0, 3), "restore_s": round(t3 - t2, 3)}
                    ok_all &= not bad
                rec["rows_is_rows"] = rec["rows"]["rows_image"] and not rec["whole"]["rows_image"]
                ok_all &= rec["rows_is_rows"]
                out["cases"].append(rec)
                print("case", json.dumps(rec), flush=True)
        out["verify"] = rows_ops.T.verify[-4:]
        out["verify_n"] = len(rows_ops.T.verify)
        out["timings"] = rows_ops.T.timings[-6:]
    finally:
        out["ok"] = bool(ok_all)
        out["wall_s"] = round(time.time() - t_all, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1, default=str)
        R.close_mesh(mesh)
    print("ALL OK" if ok_all else "FAIL", flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
