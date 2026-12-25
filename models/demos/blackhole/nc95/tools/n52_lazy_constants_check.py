# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 lazy device constants check (cards or simulator): after open_serving, a served cycle must leave nothing allocated
in DRAM except the per-state prefill hidden st["h_last"] (re-made by every prefill, by design until residency).

The first served cycle used to leave ~16.9 MB/card behind (N52 block probe bp1, 2026-12-25): the rows form's bf16 norm
copies (tt/fused/resid._nw_bf16, 84 at 6951871c) and the fused experts' owner masks (tt/moe.MoELayer.owner, 25),
made lazily at the first long prompt because the serving warm runs the block cover only; they landed in the gaps the
prefill peak left (largest free block 0.699 -> 0.397 GB/card). NC95Device.make_constants now makes them at open.

Runs the real serving backend (NC95DeviceBackend, open_serving, misses forbidden, prefix cache as configured):
  lanes 1: cycle 1 = prompt A (one full prefill pass, rows > 16: the rows form) sampled spec decode, release;
           cycle 2 = prompt C greedy, release; cycle 3 = A again (prefix restore when the cache is on)
  lanes 2: cycle 1 = lane 0 A, lane 1 C admitted, both decoded together, lane 1 alone, both released; cycle 2 again
Card 0's DRAM block table after open vs after each cycle: every block allocated after open and still allocated must be
an h_last buffer of a lane state. Also records the largest free block at open and after each cycle (pass: equal) and
the open's prefill fit. Exit 0 = pass.

    SIM=none: tt-hw + hwguard, from the workspace root. Simulator: --blocks 2,3 --max-ctx 2048 --plen 40 --new 6
"""

import argparse
import json
import os
import sys
import time


from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import model as M
from models.demos.blackhole.nc95.tt import runtime as R

BENCH = "/data/q38fn-ws/validation/nc95-n22/bench_prompts.json"


def blocks_alloc(mesh):
    import ttnn

    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return {(int(b["address"]), int(b["size"])) for b in v.block_table if b["allocated"] == "yes"}


TABLE = {"offset": None}  # DRAM bank start offset: block table addresses are relative to it, buffer_address() is not


def table_offset(mesh) -> int:
    """the DRAM allocator's bank start offset: FreeListOpt::get_memory_block_table lists block addresses relative to
    it (block_address_), while allocate() and Tensor.buffer_address() are absolute (start_address + offset). Found
    once: a scratch tensor's single new table block vs its buffer address."""
    import ttnn

    if TABLE["offset"] is None:
        before = blocks_alloc(mesh)
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                           ttnn.DRAM_MEMORY_CONFIG)
        new = sorted(blocks_alloc(mesh) - before)
        assert len(new) == 1, f"table offset: {len(new)} new blocks for one scratch tensor"
        TABLE["offset"] = tensor_addr(t) - new[0][0]
        ttnn.deallocate(t)
    return TABLE["offset"]


def tensor_addr(t) -> int:
    import ttnn

    return int(ttnn.get_device_tensors(t)[0].buffer_address())


def table_addr(t) -> int:
    """a DRAM tensor's address as the block table lists it (every tensor-to-table match goes through this)"""
    return tensor_addr(t) - TABLE["offset"]


def h_last_addrs(states):
    out = set()
    for st in states:
        h = st.get("h_last")
        if h is not None and h.is_allocated():
            out.add(table_addr(h))
    return out


def lanes1(be, A, C, new, depth, max_ctx):
    from models.demos.blackhole.nc95.tools import n35_sim_smoke as SMK
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core

    core.spec_types = lambda: SMK.SimpleNamespace(DraftOutput=SMK.DraftOutput, VerifyOutput=SMK.VerifyOutput)
    ad = core.NC95VLLMAdapter(be, lanes=1, depth=depth, max_model_len=max_ctx - core.HEADROOM, speculative=True)
    seq = [(A, SMK.tt_params(1.0, 4242, 0.005)), (C, SMK.tt_params(0.0, 4242, 0.005)), (A, SMK.tt_params(1.0, 7, 0.005))]

    def run(i):
        prompt, sp = seq[i]
        out, _ = SMK.serve_one(ad, prompt, new, sp, depth)
        ad.release_request(0)
        return out

    for i in range(len(seq)):
        yield f"cycle{i + 1}", lambda i=i: run(i)


def lanes2(be, A, C, new, depth, max_ctx):
    from models.demos.blackhole.nc95.tt import sampling as S

    prm = [S.SamplingParams(temperature=1.0, min_p=0.005, seed=11), S.SamplingParams(temperature=1.0, min_p=0.005, seed=22)]

    def run(a, c):
        st = {}

        def admit(lane, prompt):
            t0, _, nxt = be.prefill(lane, prompt, prm[lane], True, False)
            st[lane] = {"P": len(prompt), "out": [int(t0)], "drafts": nxt}

        def steps(lanes, n):
            for _ in range(n):
                req = {l: (st[l]["out"][-1], st[l]["drafts"], st[l]["P"] + len(st[l]["out"]) - 1, prm[l]) for l in lanes}
                for l, (em, nd) in be.spec_step(req).items():
                    st[l]["out"] += em
                    st[l]["drafts"] = nd

        admit(0, a)
        steps([0], 2)
        admit(1, c)
        steps([0, 1], new)
        steps([1], 2)
        for lane in (0, 1):
            o = st[lane]["out"]
            be.release(lane, emitted=o[:-1], raw=o)
        return {l: st[l]["out"] for l in st}

    yield "cycle1", lambda: run(A, C)
    yield "cycle2", lambda: run(C, A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--blocks", default="all")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--a-id", default="ctx8k")
    ap.add_argument("--c-id", default="ctx1k")
    ap.add_argument("--plen", type=int, default=0, help="truncate the prompts (simulator)")
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--trace-mb", type=int, default=64)
    a = ap.parse_args()
    corpus = json.load(open(BENCH))
    A = next(c for c in corpus if c["id"] == a.a_id)["tokens"]
    C = next(c for c in corpus if c["id"] == a.c_id)["tokens"]
    if a.plen:
        A, C = A[: a.plen], C[: max(17, a.plen // 2)]
    assert len(A) > 16 and len(C) > 16, "prompts of > 16 rows: the rows form"
    blocks = None if a.blocks == "all" else [int(x) for x in a.blocks.split(",")]
    out = {"args": vars(a), "load_start": load_avg(), "P": {"A": len(A), "C": len(C)}, "cycles": [],
           "env": {k: v for k, v in os.environ.items() if k.startswith("NC95")}}
    t0 = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tools.nc95_vllm import NC95DeviceBackend

    ok = False
    try:
        m = M.NC95Device(mesh, max_ctx=a.max_ctx, blocks=blocks, load_mtp=True, load_head=True, lanes=a.lanes)
        be = NC95DeviceBackend(m, a.lanes, a.depth, True, seg=None, open_serving=True)
        sv = be.serving or {}
        out["open"] = {k: sv.get(k) for k in ("open_s", "programs", "seg", "dram_free_gb", "dram_largest_free_gb", "fit",
                                               "constants")}
        out["open_wall_s"] = round(time.time() - t0, 1)
        states = be.states
        out["table_offset"] = table_offset(mesh)
        a0 = blocks_alloc(mesh)
        dv0 = R.dram_view(mesh)
        out["dram_open"] = dv0
        drive = lanes1 if a.lanes == 1 else lanes2
        ok = True
        for name, fn in drive(be, A, C, a.new, a.depth, a.max_ctx):
            t = time.time()
            toks = fn()
            a1 = blocks_alloc(mesh)
            dv1 = R.dram_view(mesh)
            hl = h_last_addrs(states)
            new = sorted(a1 - a0)
            bad = [(ad, sz) for ad, sz in new if ad not in hl]
            rec = {"cycle": name, "s": round(time.time() - t, 1), "tokens": toks, "dram": dv1, "h_last_seen": sorted(hl),
                   "allocated_mb_vs_open": round((dv1["allocated_gb"] - dv0["allocated_gb"]) * 1e3, 3),
                   "largest_free_equal_open": abs(dv1["largest_free_gb"] - dv0["largest_free_gb"]) < 1e-6,
                   "new_blocks": len(new), "h_last_blocks": len(new) - len(bad), "other_blocks": bad[:40],
                   "other_mb_per_card": round(sum(sz for _, sz in bad) * dv1["banks"] / 1e6, 3)}
            rec["pass"] = not bad and rec["largest_free_equal_open"]
            ok = ok and rec["pass"]
            out["cycles"].append(rec)
            print("N52 lazy constants", name, {k: v for k, v in rec.items() if k not in ("tokens", "dram")}, flush=True)
        out["backend"] = getattr(be, "stats", None)
        m.release_traces()
    finally:
        out["pass"] = ok
        out["wall_s"] = round(time.time() - t0, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1, default=str)
        if mesh is not None:
            R.close_mesh(mesh)
    print("N52 lazy constants check", "PASS" if ok else "FAIL", out["wall_s"], "s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
