# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Relative weight error of MXFP4 experts re-encoded as bfp8_b / bfp4_b (blocks along N or K), plus the
bfp8_b error of the bf16 dense weights. CPU only, emulation (bit-equal to ttnn's packer, see the N1 note)."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference import numerics as nx  # noqa: E402
from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint  # noqa: E402


def rel(a, b):
    return float((a - b).norm() / b.norm())


def axis_round(W, mb, axis):
    return nx.bfp_round(W.t().contiguous(), mb).t() if axis == "N" else nx.bfp_round(W, mb)


def main():
    torch.set_num_threads(8)
    ck = Checkpoint()
    g = torch.Generator().manual_seed(0)
    out = {"experts": [], "dense": {}}
    for layer in (5, 30, 66, "mtp"):
        pre = "mtp_layers.0.experts." if layer == "mtp" else f"layers.{layer}.experts."
        for e in torch.randint(0, 512, (8,), generator=g).tolist():
            for wn in ("w1", "w2"):
                n = f"{pre}{e}.{wn}"
                W = nx.mxfp4_dequant(ck.get(n + ".weight"), ck.get(n + ".weight_scale"))
                r = {"name": n}
                for mb, f in ((7, "bf8"), (3, "bf4")):
                    for ax in ("N", "K"):
                        R = axis_round(W, mb, ax)
                        r[f"{f}_{ax}"] = rel(R, W)
                        r[f"{f}_{ax}_exact_frac"] = float((R == W).float().mean())
                out["experts"].append(r)
    keys = [k for k in out["experts"][0] if k != "name"]
    out["expert_mean"] = {k: sum(r[k] for r in out["experts"]) / len(out["experts"]) for k in keys}
    for n in (
        "layers.0.attention.wk",
        "layers.5.attention.wq",
        "layers.5.shared_experts.w1",
        "layers.1.ffn.ffn.w2",
        "layers.5.routed_expert_down_proj",
        "output",
    ):
        W = ck.f32(n + ".weight")
        d = {"bf8_N": rel(axis_round(W, 7, "N"), W), "bf8_K": rel(axis_round(W, 7, "K"), W)}
        if n + ".qscale_weight" in ck:
            d["mxfp8_serving"] = rel(nx.mxfp8_weight(ck.get(n + ".weight"), ck.get(n + ".qscale_weight")), W)
        out["dense"][n] = d
    print(json.dumps({"expert_mean": out["expert_mean"], "dense": out["dense"]}, indent=1))
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
