# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N32 stage B (card): fixed row forms, per form: program-cache entries and DRAM / L1_SMALL added by its first prefill
(kernel binaries + CCL semaphores), and the steady prefill wall (cost table); then fixed vs dynamic (NC95_FIXED=0)
prefills of the same lengths: next token and drafter last-row hash must be equal (real rows bitwise).

    run_py.sh nc95-n32 n32_forms --prompts .../bench_prompts.json --id ctx32k --max-ctx 33792 --seg 8192 \
        --lengths 1000,2047,5000 --out forms.json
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
        if part:
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--id", default="ctx32k")
    ap.add_argument("--max-ctx", type=int, default=33792)
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--forms", default="", help="forms to measure (default: all of the segment's forms)")
    ap.add_argument("--reps", type=int, default=2, help="steady timing reps per form")
    ap.add_argument("--lengths", default="", help="extra prompt lengths for the fixed vs dynamic comparison")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    src = [int(t) for t in P[a.id]["tokens"]]
    out = {"args": vars(a), "load_start": load_avg(), "forms": [], "cmp": []}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def view(bt):
        v = ttnn.get_memory_view(mesh, bt)
        return int(v.total_bytes_allocated_per_bank)

    def snap():
        ttnn.synchronize_device(mesh)
        return {"entries": int(mesh.num_program_cache_entries()), "dram_pb": view(ttnn.BufferType.DRAM),
                "l1s_pb": view(ttnn.BufferType.L1_SMALL)}

    banks = None
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        banks = int(ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).num_banks)
        out["dram_banks"] = banks
        forms = parse(a.forms) if a.forms else list(M.prefill_forms(a.seg))
        mtp = not a.no_mtp

        def run(L, fixed):
            M.FIXED = fixed
            m.reset_state(st)
            t0 = time.time()
            tok, g = m.prefill(src[:L], st, seg=a.seg, mtp=mtp)
            ttnn.synchronize_device(mesh)
            s = time.time() - t0
            gh = None
            if g is not None:
                gb = ttnn.to_torch(ttnn.get_device_tensors(g)[0]).contiguous().view(torch.int16).numpy().tobytes()
                gh = hashlib.sha1(gb).hexdigest()[:16]
                ttnn.deallocate(g)
            return int(tok), gh, s

        # warm-up of everything form-independent (one short prompt), then per form: first run (deltas), steady reps
        run(5, True)
        base = snap()
        out["after_first"] = base
        for F in forms:
            L = F - 5 if F > 64 else 40
            s0 = snap()
            tok, gh, s_first = run(L, True)
            s1 = snap()
            reps = [run(L, True)[2] for _ in range(a.reps)]
            s2 = snap()
            d_e = s1["entries"] - s0["entries"]
            d_dram = (s1["dram_pb"] - s0["dram_pb"]) * banks
            it = {"form": F, "L": L, "tok": tok, "g": gh, "first_s": round(s_first, 3), "steady_s": [round(x, 4) for x in reps],
                  "new_entries": d_e, "dram_mb": round(d_dram / 1e6, 2),
                  "kb_per_program": round(d_dram / max(1, d_e) / 1e3, 1), "l1s_pb": s1["l1s_pb"] - s0["l1s_pb"],
                  "steady_new_entries": s2["entries"] - s1["entries"], "load": load_avg()}
            out["forms"].append(it)
            print(json.dumps(it), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
        out["after_forms"] = snap()
        # fixed vs dynamic on the same lengths (bitwise expected)
        lens = parse(a.lengths)
        for L in lens:
            f = run(L, True)
            d = run(L, False)
            it = {"L": L, "fixed": f[:2], "dynamic": d[:2], "same": f[:2] == d[:2], "fixed_s": round(f[2], 3),
                  "dynamic_s": round(d[2], 3)}
            out["cmp"].append(it)
            print(json.dumps(it), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
        out["cmp_same"] = sum(c["same"] for c in out["cmp"])
        out["end"] = snap()
    except Exception as e:
        out["error"] = repr(e)[:600]
        print("ERROR", out["error"], flush=True)
        raise
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
