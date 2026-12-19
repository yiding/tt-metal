# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23: device prefill row causality: row R of a one-chunk prefill of src[:n] for several n (rows past R must not
change it in exact arithmetic). Prints KL / max |logit diff| of row R vs the first length.

    tools/n23_causal_dev.py --row 186 --lens 187 189 192 --out c.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="corpus:long")
    ap.add_argument("--row", type=int, default=186)
    ap.add_argument("--lens", type=int, nargs="+", default=[187, 189, 192])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kind, cid = a.src.split(":")
    path = "/data/q38fn-ws/validation/nc95-n22/bench_prompts.json" if kind == "bench" else "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
    src = [int(t) for t in {c["id"]: c for c in json.load(open(path))}[cid]["tokens"]]
    out = {"args": vars(a), "load_start": load_avg(), "rows": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=(max(a.lens) + 1023) // 1024 * 1024, load_mtp=False, load_head=True)
        st = m.new_state(mtp=False)
        rows = {}
        for n in a.lens:
            m.reset_state(st)
            h = m.forward(src[:n], st)
            rows[n] = m.logits(ttnn.slice(h, [0, 0, a.row, 0], [1, 1, a.row + 1, m.d.dim])).reshape(-1).double()
            ttnn.deallocate(h)
        n0 = a.lens[0]
        for n in a.lens[1:]:
            x, y = rows[n0].log_softmax(-1), rows[n].log_softmax(-1)
            r = {"kl": float((x.exp() * (x - y)).sum()), "max_abs": float((rows[n0] - rows[n]).abs().max()),
                 "bitwise": bool(torch.equal(rows[n0], rows[n])), "argmax_same": int(rows[n0].argmax()) == int(rows[n].argmax())}
            out["rows"][f"{n0}_vs_{n}"] = r
            print(f"row {a.row} len {n0} vs {n}", json.dumps(r), flush=True)
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
