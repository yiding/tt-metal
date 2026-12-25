# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N3 gate 1, CPU side: per-block oracle references for the device block test (no device).

Runs the fp32 oracle over a prompt (prefill, T tokens from position 0) and then one decode token, block by block,
and stores for every block: the input streams S, the mixer output, the FFN output (and the dev_bf4 arm's outputs
on the same oracle inputs, as the CPU emulation of the device numerics). Also the final normed hidden.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n3_blocks_ref.py --tokens 40 --out <file>
"""

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95  # noqa: E402
from models.demos.blackhole.nc95.tools.common import load_avg  # noqa: E402
from models.demos.blackhole.nc95.tools.n1_arms import ARMS  # noqa: E402

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def run_blocks(m, toks, state, dev=None, dev_state=None, blocks=None):
    """Oracle pass recording per-block inputs/outputs; dev (optional) evaluated on the oracle's inputs."""
    T = len(toks)
    x = m.r(m.embed(torch.tensor(toks)))
    S = x.unsqueeze(1).repeat(1, 3, 1)
    rec = {}
    for li, L in enumerate(m.L):
        st = state["layers"][li]
        keep = blocks is None or li in blocks
        r = {"S_in": S.clone()} if keep else None
        outs = {}
        for name, mm, s in (("oracle", m, st), ("dev", dev, dev_state["layers"][li] if dev else None)):
            if mm is None or (name == "dev" and not keep):
                continue
            LL = mm.L[li]
            xm = mm.read(S, LL["conn_a"]["read"], LL["attn_norm"])
            xs = mm.read(S, LL["short_read"], LL["short_norm"]) if LL["ffn"] == "moe" else None
            y = mm.gdp(LL, xm, [s], [T]) if LL["kind"] == "gdp" else mm.dsa(LL, xm, [s], [T], False)
            S2 = mm.write(S, LL["conn_a"], y)
            yf = None
            if LL["ffn"] != "none":
                xf = mm.read(S2, LL["conn_f"]["read"], LL["ffn_norm"])
                yf = mm.dense_ffn(LL, xf) if LL["ffn"] == "dense" else mm.moe(LL, xs, xf)
            outs[name] = (y, S2, yf)
        y, S2, yf = outs["oracle"]
        if keep:
            r["mixer"], r["ffn"] = y.clone(), None if yf is None else yf.clone()
            if "dev" in outs:
                r["dev_mixer"] = outs["dev"][0].clone()
                r["dev_ffn"] = None if outs["dev"][2] is None else outs["dev"][2].clone()
            rec[li] = r
        S = S2 if yf is None else m.write(S2, m.L[li]["conn_f"], m.r(yf))
    h = m.read(S, m.readout, m.final_norm)
    state["pos"] += T
    if dev_state is not None:
        dev_state["pos"] += T
    return rec, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--prompt", default="long")
    ap.add_argument("--blocks", type=int, nargs="*")
    ap.add_argument("--no-dev", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    corpus = json.load(open(CORPUS))
    toks = next(c for c in corpus if c["id"] == a.prompt)["tokens"][: a.tokens + 1]
    t0 = time.time()
    l0 = load_avg()
    m = NC95(load_mtp=False)
    dev = None if a.no_dev else NC95(prec=ARMS["dev_bf4"], load_mtp=False)
    st, dst = m.new_state(), (None if dev is None else dev.new_state())
    blocks = set(a.blocks) if a.blocks else None
    pre, h_pre = run_blocks(m, toks[:-1], st, dev, dst, blocks)
    dec, h_dec = run_blocks(m, toks[-1:], st, dev, dst, blocks)
    out = {"tokens": toks, "prefill": pre, "decode": dec, "h_prefill": h_pre, "h_decode": h_dec,
           "meta": {"wall_s": time.time() - t0, "load_start": l0, "load_end": load_avg(), "prompt": a.prompt}}
    torch.save(out, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps(out["meta"]))


if __name__ == "__main__":
    main()
