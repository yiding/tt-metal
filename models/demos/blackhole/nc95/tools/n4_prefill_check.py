# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N4 debug: the greedy token after prefilling the first --prompt-len tokens of corpus `long`, under prefill
variants (segment size, chunked GDP on/off, grouped MoE on/off) and cache lengths, against the corpus next token.

    python models/demos/blackhole/nc95/tools/n4_prefill_check.py --out f.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-len", type=int, default=2112)
    ap.add_argument("--ctx", type=int, nargs="*", default=[4096, 262144])
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    prompt, ref = toks[: a.prompt_len], toks[a.prompt_len]
    mesh = R.open_mesh(2)
    from models.demos.blackhole.nc95.tt import gdp as G
    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.model import NC95Device

    out = {"args": vars(a), "ref": ref, "runs": []}
    try:
        for ctx in a.ctx:
            m = NC95Device(mesh, max_ctx=ctx, load_mtp=False)
            st = m.new_state(mtp=False)
            for seg, chunked, grouped in ((2048, 1, 1), (4096, 1, 1), (2048, 0, 1), (2048, 1, 0), (2048, 0, 0)):
                G.PREFILL_CHUNKED, M.GROUPED_ROWS = bool(chunked), grouped
                m.reset_state(st)
                tb = time.time()
                t0, _ = m.prefill(prompt, st, seg=seg)
                r = {"ctx": ctx, "seg": seg, "chunked": chunked, "grouped": grouped, "t0": t0, "s": time.time() - tb}
                out["runs"].append(r)
                print(json.dumps(r), flush=True)
            del m, st
    finally:
        R.close_mesh(mesh)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
