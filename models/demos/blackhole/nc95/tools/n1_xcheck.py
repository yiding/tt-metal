# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bit-equality check of numerics.bfp_round against ttnn's host packer (ttnn.from_torch to bfloat8_b / bfloat4_b
TILE layout and back), on real nc95 expert matrices (as in1 = W^T [K, N], blocks along N, and as W [N, K], blocks
along K) and on bf16 dense weights.

Host conversion only, but importing ttnn can open the cluster: this refuses to run unless TT_METAL_SIMULATOR is
set, so it never touches the cards.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_HOME=/data/tt-metal PYTHONPATH=$PWD \
        python models/demos/blackhole/nc95/tools/n1_xcheck.py <out.json>
"""

import json
import os
import sys

if not os.environ.get("TT_METAL_SIMULATOR"):
    sys.exit("refusing to import ttnn without TT_METAL_SIMULATOR (cards must not be touched)")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402
import ttnn  # noqa: E402

from models.demos.blackhole.nc95.reference import numerics as nx  # noqa: E402
from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint  # noqa: E402


def ttnn_round(x, dtype):
    t = ttnn.from_torch(x.float().contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).float()


def main():
    ck = Checkpoint()
    out = []
    mats = []
    for n in (
        "layers.5.experts.77.w1",
        "layers.66.experts.300.w2",
        "layers.30.experts.5.w1",
        "mtp_layers.0.experts.9.w2",
    ):
        W = nx.mxfp4_dequant(ck.get(n + ".weight"), ck.get(n + ".weight_scale"))
        mats.append((n + " in1=W^T (blocks along N)", W.t().contiguous()))
        mats.append((n + " W (blocks along K)", W))
    for n in ("layers.5.attention.wq", "layers.5.shared_experts.w1", "layers.5.routed_expert_down_proj"):
        mats.append((n + " W^T", ck.f32(n + ".weight").t().contiguous()))
    for name, x in mats:
        for dt, mb in ((ttnn.bfloat8_b, 7), (ttnn.bfloat4_b, 3)):
            ref = ttnn_round(x, dt)
            emu = nx.bfp_round(x, mb)
            r = {
                "tensor": name,
                "dtype": str(dt),
                "bit_equal": bool(torch.equal(ref, emu)),
                "n_diff": int((ref != emu).sum()),
                "rel_err_vs_input": float((ref - x).norm() / x.norm()),
                "exact_input": bool(torch.equal(ref, x)),
            }
            print(json.dumps(r), flush=True)
            out.append(r)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("ALL BIT-EQUAL" if all(r["bit_equal"] for r in out) else "MISMATCH")


if __name__ == "__main__":
    main()
