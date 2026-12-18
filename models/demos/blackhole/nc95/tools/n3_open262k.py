# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N3 gate 6: open the full model with 262144-token KV caches for one sequence (trunk + MTP layer), report the
per-card DRAM allocator view, and run a short prefill + a few decode steps (top-k path forced by a 2.1k prompt).

    /data/tools/tt-hw -n nc95-262k .../hwguard.sh 1800 python models/demos/blackhole/nc95/tools/n3_open262k.py --out f.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--prompt-len", type=int, default=2112)
    ap.add_argument("--steps", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2)
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        out["dram_empty"] = R.dram_view(mesh)
        m = NC95Device(mesh, max_ctx=a.ctx, load_mtp=True)
        out["model_load_s"] = m.load_s
        out["dram_weights"] = R.dram_view(mesh)
        st = m.new_state(mtp=True)
        out["dram_state"] = R.dram_view(mesh)
        print(json.dumps(out), flush=True)
        toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"][: a.prompt_len]
        tb = time.time()
        h = m.forward(toks, st)
        import ttnn

        tok = int(m.argmax(ttnn.slice(h, [0, 0, len(toks) - 1, 0], [1, 1, len(toks), m.d.dim]))[0])
        out["prefill_s"] = time.time() - tb
        gen = [tok]
        for _ in range(a.steps):
            gen.append(int(m.argmax(m.forward([gen[-1]], st))[0]))
        out["gen"] = gen
        out["ref_next"] = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"][a.prompt_len : a.prompt_len + a.steps + 1]
        out["dram_after"] = R.dram_view(mesh)
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t0
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
