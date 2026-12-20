# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N27 card check: prefill (with the MTP drafter) of every prompt length P in --lengths from one source prompt, each on
a reset state, as a serving loop sees distinct prompt lengths. Per length: the greedy next token, a hash of the drafter
output of the last row (bf16 bits) and the L1_SMALL bytes allocated per bank afterwards (it grew by one CCL semaphore
set per new gather shape before N27). Run once with NC95_CCL_ROW_BUCKETS=0 on a few lengths for the token/hash
reference.

N32: under the fixed forms (NC95_FIXED=1) the tool opens serving first (tt/serving.open_serving with a SpecDecoder and
a plain Decoder on the state: every program warmed, misses forbidden), so a length that would compile throws; per
length also the program-cache entries, the DRAM in use, and with --decode-steps a few spec / plain decode steps after
the prefill; --params cycles greedy / device-sampled / host-fallback (top_p 0.9) per length.

    python models/demos/blackhole/nc95/tools/n27_prefill_lengths.py --prompts .../bench_prompts.json --id long \\
        --lengths 150-400 --out lengths.json
"""

import argparse
import hashlib
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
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
    ap.add_argument("--seg", type=int, default=None)
    ap.add_argument("--decode-steps", type=int, default=0, help="spec steps (and as many plain steps) per length")
    ap.add_argument("--params", action="store_true", help="cycle greedy / device-sampled / host-fallback per length")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    src = [int(t) for t in P[a.id]["tokens"]]
    lens = parse(a.lengths)
    assert max(lens) <= len(src) and max(lens) + 8 + 4 * a.decode_steps <= a.max_ctx
    out = {"args": vars(a), "load_start": load_avg(), "items": []}
    t_all = time.time()
    mesh = R.open_mesh(2, trace_region_size=(R.TRACE_MB << 20) if a.decode_steps else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt import ops as O
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.serving import DEV_PARAMS, HOST_PARAMS

    out["ccl_row_buckets"] = O.CCL_ROW_BUCKETS

    def l1s():
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
        return int(v.total_bytes_allocated_per_bank), int(v.total_bytes_free_per_bank)

    try:
        t_open = time.time()
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        out["model_load_s"] = m.load_s
        st = m.new_state()
        spec = SpecDecoder(m, st) if a.decode_steps else None
        dec = Decoder(m, st) if a.decode_steps else None
        serve_open(m, [st], [spec, dec], seg=a.seg, out=out)
        out["open_s"] = time.time() - t_open
        out["l1_small_start"] = l1s()
        out["entries_start"] = int(mesh.num_program_cache_entries())
        out["dram_start"] = R.dram_view(mesh)
        cyc = [None, DEV_PARAMS, HOST_PARAMS] if a.params else [None]
        for n, L in enumerate(lens):
            prm = cyc[n % len(cyc)]
            m.reset_state(st)
            t0 = time.time()
            tok, g = m.prefill(src[:L], st, seg=a.seg, mtp=True, params=prm)
            gb = ttnn.to_torch(ttnn.get_device_tensors(g)[0]).contiguous().view(torch.int16).numpy().tobytes()
            s_pre = time.time() - t0
            gen = [int(tok)]
            if a.decode_steps:
                sp = prm if prm is None or prm.device_ok else None  # spec sampling: device params only
                drafts = spec.start(g, L)
                for _ in range(a.decode_steps):
                    em, drafts = spec.step(gen[-1], drafts, L + len(gen) - 1, params=sp)
                    gen += [int(t) for t in em]
                for _ in range(a.decode_steps):  # plain steps continue the same sequence (spec -> plain switch)
                    gen.append(int(dec.step([gen[-1]], L + len(gen) - 1, params=prm)[0]))
            alloc, free = l1s()
            it = {"P": L, "tok": int(tok), "g_hash": hashlib.sha1(gb).hexdigest()[:16], "l1s_alloc": alloc,
                  "l1s_free": free, "s": s_pre, "entries": int(mesh.num_program_cache_entries()),
                  "dram_gb": round(R.dram_view(mesh)["allocated_gb"], 4),
                  "largest_free_gb": round(R.dram_view(mesh)["largest_free_gb"], 4),
                  "params": None if prm is None else ("dev" if prm.device_ok else "host"), "gen": gen,
                  "load": load_avg()}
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
