# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N3 gate 1, device side: per-block PCC of the composed chain vs the CPU oracle on the oracle's own block inputs.

For each selected block: upload the oracle's input streams, run the device block (prefill of T tokens from position
0, then one decode token on the state the device prefill left), compare the mixer and FFN outputs with the oracle
(PCC, relative max error), next to the dev_bf4 CPU arm on the same inputs. With --chain also the full device chain
from the tokens (final hidden PCC, logits top-1 vs the oracle hidden through the fp32 head).

    simulator:  TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 ...
    cards:      /data/tools/tt-hw -n nc95-g1 .../hwguard.sh 1800 python models/.../n3_blocks_dev.py ...
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def relerr(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--blocks", type=int, nargs="*")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    ref = torch.load(a.ref)
    blocks = a.blocks if a.blocks else sorted(ref["prefill"])
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.model import NC95Device

    res = {"meta": {"load_start": load_avg(), "mode": mesh.nc95_mode, "tp": a.tp, "ref": a.ref}, "blocks": {}}
    try:
        m = NC95Device(mesh, max_ctx=1024, blocks=None if a.chain else blocks, load_mtp=False)
        res["meta"]["model_load_s"] = m.load_s
        st = m.new_state(mtp=False)
        for phase, pos in (("prefill", 0), ("decode", len(ref["tokens"]) - 1)):
            for bi in blocks:
                r = ref[phase][bi]
                S = R.upload(mesh, r["S_in"].reshape(-1, 3, 3072).permute(1, 0, 2).reshape(1, 3, -1, 3072))
                tr = {}
                tb = time.time()
                m.block(bi, S, st, pos, trace=tr)
                ttnn.synchronize_device(mesh)
                dt = time.time() - tb
                m.masks.clear()
                row = {"s": round(dt, 3)}
                for part in ("mixer", "ffn"):
                    if r[part] is None:
                        continue
                    got = R.to_host(tr[(bi, part)], mesh).reshape(r[part].shape)
                    row[part] = {"pcc": pcc(got, r[part]), "rel": relerr(got, r[part])}
                    if r.get("dev_" + part) is not None:
                        row[part]["dev_pcc"] = pcc(r["dev_" + part], r[part])
                        row[part]["dev_rel"] = relerr(r["dev_" + part], r[part])
                        row[part]["pcc_vs_dev"] = pcc(got, r["dev_" + part])
                res["blocks"][f"{phase}.{bi}"] = row
                print(phase, bi, m.layers[bi]["kind"], m.layers[bi]["ffn"], json.dumps(row), flush=True)
        if a.chain:
            toks = ref["tokens"]
            st = m.new_state(mtp=False)
            tb = time.time()
            h = m.forward(toks[:-1], st)
            hp = R.to_host(h, mesh).reshape(len(toks) - 1, -1)
            ttnn.synchronize_device(mesh)
            res["chain_prefill_s"] = time.time() - tb
            tb = time.time()
            h2 = m.forward(toks[-1:], st)
            hd = R.to_host(h2, mesh).reshape(1, -1)
            res["chain_decode_s"] = time.time() - tb
            res["chain"] = {"prefill_pcc": pcc(hp, ref["h_prefill"]), "decode_pcc": pcc(hd, ref["h_decode"]),
                            "prefill_rel": relerr(hp, ref["h_prefill"])}
            lg = m.logits(h)
            from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

            head = Checkpoint().f32("output.weight")
            ref_top = (ref["h_prefill"].float() @ head.t()).argmax(-1)
            res["chain"]["top1_agree"] = float((lg.argmax(-1) == ref_top).float().mean())
            print("chain", json.dumps(res["chain"]), flush=True)
    finally:
        R.close_mesh(mesh)
    res["meta"]["wall_s"] = time.time() - t0
    res["meta"]["load_end"] = load_avg()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
