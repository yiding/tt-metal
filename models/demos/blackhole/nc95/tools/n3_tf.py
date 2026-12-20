# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N3 gate 2, device side: teacher-force the N1 corpus through the composed device chain (one prefill per sequence
from position 0) and save the device logits (fp32, positions 0..n-2) and final hiddens for the CPU analysis
(tools/n3_tf_analyze.py: KL / top-1 vs the oracle, paired with the CPU dev_bf4 arm).

    /data/tools/tt-hw -n nc95-tf .../hwguard.sh 3600 python models/demos/blackhole/nc95/tools/n3_tf.py --out <dir>
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--seg", type=int, default=8192, help="N32: prefill pass rows of the fixed row forms")
    ap.add_argument("--dynamic", action="store_true", help="one dynamic-shape forward per sequence (the pre-N32 chain)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    corpus = json.load(open(CORPUS))
    if a.ids:
        corpus = [c for c in corpus if c["id"] in a.ids]
    t0 = time.time()
    log = {"load_start": load_avg(), "tp": a.tp, "seqs": {}}
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.model import NC95Device

    log["fixed"] = not a.dynamic

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        log["model_load_s"] = m.load_s
        print("loaded", m.load_s, flush=True)
        for c in corpus:
            toks = c["tokens"]
            st = m.new_state(mtp=False)
            tb = time.time()
            if not a.dynamic:  # N32: the serving passes (row forms, pad rows past the real ones; real rows scored)
                lgs, hids = [], []
                for a0, nr, F in M.plan_prefill(len(toks), a.seg, m.cache_rows()):
                    h = m.forward_x(m.embed(toks[a0 : a0 + nr] + [M.PAD_TOKEN] * (F - nr)), st, m.pass_pos(a0, nr, F, a.seg))
                    st["pos"] = a0 + nr
                    m.masks.clear()
                    lgs.append(m.logits(h)[:nr])
                    hids.append(R.to_host(h, mesh).reshape(F, -1)[:nr])
                    ttnn.deallocate(h)
                ttnn.synchronize_device(mesh)
                tf_s = time.time() - tb
                lg = torch.cat(lgs)[: len(toks) - 1]
                hid = torch.cat(hids)
            else:
                h = m.forward(toks, st)
                ttnn.synchronize_device(mesh)
                tf_s = time.time() - tb
                lg = m.logits(h)[: len(toks) - 1]
                hid = R.to_host(h, mesh).reshape(len(toks), -1)
            torch.save({"logits": lg, "h": hid}, os.path.join(a.out, f"{c['id']}.pt"))
            log["seqs"][c["id"]] = {"n": len(toks), "tf_s": tf_s, "tok_per_s": len(toks) / tf_s, "load": load_avg()}
            print(c["id"], json.dumps(log["seqs"][c["id"]]), flush=True)
            del st
    finally:
        R.close_mesh(mesh)
    log["wall_s"] = time.time() - t0
    log["load_end"] = load_avg()
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
