# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N27 card check: prefill (with the MTP drafter) of every prompt length P in --lengths from one source prompt, each on
a reset state, as a serving loop sees distinct prompt lengths. Per length: the greedy next token, a hash of the drafter
output of the last row (bf16 bits) and the L1_SMALL bytes allocated per bank afterwards (it grew by one CCL semaphore
set per new gather shape before N27). Run once with NC95_CCL_ROW_BUCKETS=0 on a few lengths for the token/hash
reference.

    python models/demos/blackhole/nc95/tools/n27_prefill_lengths.py --prompts .../bench_prompts.json --id long \\
        --lengths 150-400 --out lengths.json
"""

import argparse
import hashlib
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def parse(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--id", default="long")
    ap.add_argument("--lengths", default="150-400")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    src = [int(t) for t in P[a.id]["tokens"]]
    lens = parse(a.lengths)
    assert max(lens) <= len(src) and max(lens) + 8 <= a.max_ctx
    out = {"args": vars(a), "load_start": load_avg(), "items": []}
    t_all = time.time()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import ops as O
    from models.demos.blackhole.nc95.tt.model import NC95Device

    out["ccl_row_buckets"] = O.CCL_ROW_BUCKETS

    def l1s():
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
        return int(v.total_bytes_allocated_per_bank), int(v.total_bytes_free_per_bank)

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        out["l1_small_start"] = l1s()
        for n, L in enumerate(lens):
            m.reset_state(st)
            t0 = time.time()
            tok, g = m.prefill(src[:L], st, mtp=True)
            gb = ttnn.to_torch(ttnn.get_device_tensors(g)[0]).contiguous().view(torch.int16).numpy().tobytes()
            alloc, free = l1s()
            it = {"P": L, "tok": int(tok), "g_hash": hashlib.sha1(gb).hexdigest()[:16], "l1s_alloc": alloc,
                  "l1s_free": free, "s": time.time() - t0}
            out["items"].append(it)
            print(json.dumps(it), flush=True)
    except Exception as e:  # report how far it got (the leak's OOM)
        out["error"] = repr(e)[:400]
        print("ERROR", out["error"], flush=True)
    finally:
        out["wall_s"] = time.time() - t_all
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
