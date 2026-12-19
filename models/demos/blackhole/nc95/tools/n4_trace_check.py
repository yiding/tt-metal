# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N4 debug: capture and replay one multi-row target step (device positions), printing after every stage, to find
which part of a `rows`-row trace hangs on replay. Variants: --snap (GDP verify snapshots), --head, --mtp-unit
(the drafter on the same rows instead of the target).

    python models/demos/blackhole/nc95/tools/n4_trace_check.py --rows 4 --snap --out f.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--blocks", type=int, nargs="*", default=None)
    ap.add_argument("--snap", action="store_true")
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--mtp-unit", action="store_true")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--replays", type=int, default=3)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"][: a.prompt_len]
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.model import NC95Device

    out = {"args": vars(a), "stages": []}
    try:
        m = NC95Device(mesh, max_ctx=1024, blocks=a.blocks, load_mtp=a.mtp_unit, load_head=a.head)
        st = m.new_state(mtp=a.mtp_unit)
        if a.snap:
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    L["mixer"].alloc_verify(st["layers"][bi], a.rows)
        inp = StepInputs(m, a.rows)
        key_ar = m.key_arange(1024)
        H = ttnn.from_torch(torch.zeros(1, 1, a.rows, m.d.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        say("alloc done")
        P = len(toks)
        m.forward(toks, st)
        say("prefill done")
        Sp = bucket(P + a.rows, 1024)

        def unit():
            dp = inp.devpos(key_ar, Sp)
            if a.mtp_unit:
                h = m.mtp_x(inp.x, H, st, dp)
            else:
                h = m.forward_x(inp.x, st, dp)
                ttnn.copy(h, H)
            return m.head_top1(h, m.vocab_ar) if a.head else h

        inp.set(m.emb[torch.tensor(toks[-a.rows:])].float(), P)
        r = unit()
        say("eager done", R.card_tensors(r)[0].flatten()[:4].tolist())
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        r = unit()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        say("captured")
        for i in range(a.replays):
            inp.set(m.emb[torch.tensor(toks[-a.rows:])].float(), P)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            say("replay enqueued", i)
            v = R.card_tensors(r)[0].flatten()[:4].tolist()
            say("replay read", i, v)
            out["stages"].append(v)
        ttnn.release_trace(mesh, tid)
        out["ok"] = True
    finally:
        R.close_mesh(mesh)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
