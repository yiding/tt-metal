# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N21: where the slot sum's padding garbage enters real rows. NC95_XBANKED=0, kernels with the unfixed slot_sum (run
from a base workspace). One prefix + tail cut, the tail forward twice: as is (garbage padding) and with the slot sum's
output padding zeroed (ttnn.fill_implicit_tile_padding); the forward's trace dict ((block, mixer|ffn) outputs) is
compared on the real rows (chip 0); the first differing entry names the consumer.

    NC95_XBANKED=0 .../hwguard.sh 1200 python <n21>/tools/n21_leak_locate.py --out x.json   (cwd: base workspace)
"""

import argparse
import json
import os

import torch

from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut", default="merge_code:32:12")
    ap.add_argument("--max-ctx", type=int, default=4096)
    a = ap.parse_args()
    assert os.environ.get("NC95_XBANKED") == "0"
    corpus = {c["id"]: c for c in json.load(open(CORPUS))}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import slot_sum
    from models.demos.blackhole.nc95.tt.model import NC95Device

    orig = slot_sum.run
    mode = {"zero": False, "calls": 0, "nonfinite": []}

    def run(o, ws, k, cores=None):
        acc = orig(o, ws, k, cores)
        mode["calls"] += 1
        pad = ttnn.get_device_tensors(acc)[0].cpu().to_torch_with_padded_shape().float()
        T = int(tuple(acc.shape)[-2])
        mode["nonfinite"].append(int((~torch.isfinite(pad[..., T:, :])).sum()))
        if mode["zero"]:
            ttnn.fill_implicit_tile_padding(acc, 0.0)
        return acc

    slot_sum.run = run
    cid, pre, r = a.cut.split(":")
    pre, r = int(pre), int(r)
    toks = corpus[cid]["tokens"]
    res = {"cut": a.cut}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        outs = {}
        for z in (True, False):
            mode.update(zero=z, calls=0, nonfinite=[])
            st = m.new_state(mtp=False)
            if pre:
                ttnn.deallocate(m.forward(toks[:pre], st))
            tr = {}
            pos = st["pos"]
            h = m.forward_x(m.embed(torch.tensor(toks[pre:pre + r])), st, pos, tr)
            st["pos"] = pos + r
            outs[z] = {k: ttnn.to_torch(ttnn.get_device_tensors(v)[0]).float().reshape(-1, int(tuple(v.shape)[-1]))[:r]
                       for k, v in tr.items()}
            outs[z]["final"] = ttnn.to_torch(ttnn.get_device_tensors(h)[0]).float().reshape(r, -1)
            res[f"nonfinite_{'zero' if z else 'garbage'}"] = list(mode["nonfinite"])
            m.masks.clear()
            del st
        rows = []
        for k in outs[True]:
            x, y = outs[False][k], outs[True][k]
            d = float((x - y).abs().nan_to_num(1e30).max())
            rows.append((str(k), d, float(y.abs().max())))
        res["diff"] = rows
        first = next((x for x in rows if x[1] > 0), None)
        res["first"] = first
        for x in rows:
            print(x, flush=True)
        print("first differing:", first, flush=True)
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
