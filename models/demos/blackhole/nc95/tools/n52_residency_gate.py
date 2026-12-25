# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 residency gate (cards): served chats through the real backend (NC95DeviceBackend, open_serving, misses
forbidden, prefix cache on), one arm per process; the arm is the environment (NC95_TRACE_RESIDENT / _CHECK).

  lanes 1: a chat of --turns turns on lane 0 (turn n+1 = turn n's prompt + its reply + new user tokens: a cached
           continuation), each reply --new tokens of sampled speculative decode, then released
  lanes 2: lane 0 turn 1 alone, lane 1 admitted (turn 1 of another chat), both, lane 0 released and re-admitted with
           its turn 2, both, lane 1 released and re-admitted with its turn 2, both
Per reply: tokens, prefill wall, every step's wall (the first step after a prefill is the warm-up today). Residency
record (tt/residency.State.stats): sections, mismatches, captures, evictions, checked replays; captures per reply.

Arm proof (exit 3 when it fails; `res_proof`, also --reproof x.json on a saved record): resident arms ran sections
(> 0) with residency active, no mismatch, no failed capture, every key captured at most once per open (no eviction)
and nothing captured from the third reply on (B=1; lanes: in the last reply) (start()'s chain key is first recorded at
its decoder's second start); the off arm
ran no section.
--evict (resident arm with a small --trace-mb, e.g. 28 at B=2): the LRU must evict (> 0), no mismatch, no failed
capture; the "later replies capture nothing" rule does not apply (evicted keys are captured again).
--negctl TURN (resident arm only): inside lane 0's prefill section of turn TURN one extra DRAM buffer is allocated
and kept, so that section ends with a block it did not start with: the gate requires a mismatch in that reply and in
no other (the kept buffer is part of every later section's entry table) and the same tokens as off (the fallback
releases every trace, today's behaviour). (The earlier control, the h_last buffers dropped after the open, fired only
at the first prefill: from the second on the fresh h_last is re-made where the previous one was, inside a block
allocated at entry, which is neutral and safe; r2 b1_neg, 12-25.)

Recorded at open (NC95_TRACE_RESIDENT=1 with NC95_DSA_RT_WIDTH=2: serving.record_resident): the proof adds
recorded_at_open (a step_s key per live count + chain_h per lane at the open) and no_capture_after_open (every reply's
first step is a replay). Every resident proof also requires no_freed_unexpected (residency.section's freed-block rule).
The open record (open_s, dsa_s, decode_s per unit, record / record_s / record_trace_mb, fit) is saved under "open".

Compare arms: tokens bitwise per (lane, turn), first-step walls (n52_residency_gate --cmp a.json b.json).
Prompts above 2048 keys by default (ctx8k; lane 1 its first 6000 tokens), so with NC95_DSA_RT_WIDTH=1 every turn
stays in one key class and a resident arm captures nothing after the first reply.
"""

import argparse
import json
import os
import sys
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import model as M
from models.demos.blackhole.nc95.tt import residency as RS
from models.demos.blackhole.nc95.tt import runtime as R

BENCH = "/data/q38fn-ws/validation/nc95-n22/bench_prompts.json"


def cmp(fa, fb):
    a, b = json.load(open(fa)), json.load(open(fb))
    ra = {(r["lane"], r["turn"]): r for r in a["replies"]}
    rb = {(r["lane"], r["turn"]): r for r in b["replies"]}
    same = sorted(ra) == sorted(rb) and all(ra[k]["tokens"] == rb[k]["tokens"] for k in ra)
    for k in sorted(ra):
        x, y = ra[k], rb.get(k, {})
        print(f"lane {k[0]} turn {k[1]}: tokens {'equal' if x['tokens'] == y.get('tokens') else 'DIFFER'}; first step "
              f"{x['first_step_ms']} ({a['arm']}) vs {y.get('first_step_ms')} ({b['arm']}) ms; prefill "
              f"{x['prefill_s']} vs {y.get('prefill_s')} s")
    print("tokens bitwise" if same else "TOKENS DIFFER", a["arm"], "vs", b["arm"])
    return 0 if same else 1


def opened_as_claimed(out, expect: str) -> dict:
    """--expect rt=R,res=0|1,region=MiB against the open record: {"ok": bool, ...what was read}"""
    want = dict(kv.split("=") for kv in expect.split(","))
    op = out.get("open") or {}
    steps = op.get("decode_steps") or {}
    size_mb = (out.get("region_mb") or [0, 0])[1]
    got = {"rt_width": op.get("rt_width"), "trace_resident": op.get("trace_resident"), "decode_classes": steps,
           "region_mib": round(size_mb * 1e6 / 2**20, 1), "captures_open": out.get("captures_open", 0),
           "sections": (out.get("residency") or {}).get("sections", 0)}
    ok = True
    if "rt" in want:
        ok &= got["rt_width"] == int(want["rt"])
        if int(want["rt"]) == 2:
            ok &= bool(steps) and all(v == 1 for v in steps.values())
    if "res" in want:
        if want["res"] == "1":
            ok &= got["trace_resident"] is True and got["sections"] > 0
            if want.get("rt") == "2":
                ok &= got["captures_open"] > 0
        else:
            ok &= got["trace_resident"] is False and got["sections"] == 0 and got["captures_open"] == 0
    if "region" in want:
        ok &= abs(got["region_mib"] - float(want["region"])) < 0.5
    return dict(got, ok=bool(ok))


def res_proof(out, evict=False):
    """a resident arm's proof from its record (also on a saved JSON: --reproof). Without eviction every key is
    captured at most once per open (captures == resident keys at the end) and from the third reply on nothing is
    captured. (A key can first be captured in reply 2: start()'s chain unit runs eagerly at the first start, while
    the decoder is not warm, so the second start is the first that records it.)"""
    st = out["residency"]
    proof = {"sections": st["sections"] > 0, "no_mismatch": st["mismatch"] == 0,
             "no_capture_failed": st.get("capture_failed", 0) == 0,
             "no_freed_unexpected": st.get("freed_unexpected", 0) == 0}
    rec_open = out.get("captures_open", 0)
    if evict:
        proof["evicted"] = st["evicted"] > 0
    else:
        keys = sum(len(v) for v in out["traces"].values())
        # B=1: from the third reply on. Lanes: a lane's second start is the first that records its decoder's chain
        # key, and reply windows overlap, so the last reply (the last admission) only.
        later = out["replies"][2:] if out["args"].get("lanes", 1) == 1 else out["replies"][-1:]
        proof["no_eviction"] = st["evicted"] == 0
        proof["each_key_captured_once"] = st["captures"] == keys
        proof["third_reply_on_captures_nothing"] = bool(later) and all(r["captures"] == 0 for r in later)
        if rec_open:  # recorded at open: every reply's first step is a replay, nothing captured after the open
            L = out["args"].get("lanes", 1)
            proof["recorded_at_open"] = rec_open == 2 * L + (L > 1)  # step_s + chain_h per lane, the lanes' step_s
            proof["no_capture_after_open"] = st["captures"] == rec_open and all(r["captures"] == 0 for r in out["replies"])
    if out.get("check"):
        proof["checked_replays"] = st["checked_replays"] > 0
    return proof


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--cmp":
        return cmp(sys.argv[2], sys.argv[3])
    if len(sys.argv) >= 3 and sys.argv[1] == "--reproof":  # host: a saved resident arm under the current rule
        out = json.load(open(sys.argv[2]))
        proof = res_proof(out, out["args"].get("evict", False))
        print(sys.argv[2], "PASS" if all(proof.values()) else "FAIL", proof)
        return 0 if all(proof.values()) else 3
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--a-id", default="ctx8k")
    ap.add_argument("--c-id", default="ctx8k")
    ap.add_argument("--c-plen", type=int, default=6000, help="lane 1's first prompt: the first n tokens of --c-id")
    ap.add_argument("--plen", type=int, default=0, help="truncate the first prompts (simulator)")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--extra", type=int, default=40, help="new user tokens per turn")
    ap.add_argument("--blocks", default="all")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB, help="default: tt/runtime.TRACE_MB (192 resident, 64 off)")
    ap.add_argument("--negctl", type=int, default=0, metavar="TURN",
                    help="negative control: inside lane 0's prefill section of turn TURN, one extra DRAM buffer is "
                         "allocated and kept (a block that was not there at entry): the check must fire in that "
                         "reply only")
    ap.add_argument("--expect", default="", metavar="rt=2,res=1,region=192",
                    help="the arm as claimed, checked against the open record (not the environment): the run-time "
                         "width mode the open ran with and the key classes its decode warm visited (mode 2: one per "
                         "decoder), residency on at the open (and recorded at open with mode 2) or off (no "
                         "section ran), the trace region the mesh opened with (MiB, from the allocator)")
    ap.add_argument("--evict", action="store_true", help="the eviction arm's proof (with a small --trace-mb)")
    a = ap.parse_args()
    corpus = json.load(open(BENCH))
    tok = {c["id"]: c["tokens"] for c in corpus}
    A, C = tok[a.a_id], tok[a.c_id][: a.c_plen or None]
    if a.plen:
        A, C = A[: a.plen], C[: a.plen]
    pad = [t for c in corpus for t in c["tokens"]][5000:]
    blocks = None if a.blocks == "all" else [int(x) for x in a.blocks.split(",")]
    arm = "res" if RS.RESIDENT else "off"
    out = {"args": vars(a), "arm": arm, "check": RS.CHECK, "load_start": load_avg(), "replies": [],
           "env": {k: v for k, v in os.environ.items() if k.startswith("NC95")}}
    t0 = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tools.nc95_vllm import NC95DeviceBackend
    from models.demos.blackhole.nc95.tt import sampling as S

    ok = False
    try:
        m = M.NC95Device(mesh, max_ctx=a.max_ctx, blocks=blocks, load_mtp=True, load_head=True, lanes=a.lanes)
        be = NC95DeviceBackend(m, a.lanes, a.depth, True, seg=None, open_serving=True)
        out["open_s"] = round(time.time() - t0, 1)
        out["region_mb"] = RS.region_mb(mesh)
        sv = be.serving or {}
        out["open"] = {k: sv.get(k) for k in ("open_s", "dsa_s", "dsa_combos", "decode_s", "decode_unit_s", "record",
                                               "record_s", "record_trace_mb", "fit", "rt_width", "trace_resident",
                                               "decode_steps")}
        out["captures_open"] = RS.state(m).stats["captures"] if RS.RESIDENT else 0
        kept = []
        if a.negctl:
            assert RS.RESIDENT, "--negctl: resident arm only"
            import ttnn

            orig = be._prefill_section

            def leaky(lane, *args, **kw):
                r = orig(lane, *args, **kw)
                if lane == 0 and chats[0]["turn"] == a.negctl:  # inside the section: a block alive at its exit
                    kept.append(ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 1024]), ttnn.bfloat16,
                                                               ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG))
                return r

            be._prefill_section = leaky
        prm = [S.SamplingParams(temperature=1.0, min_p=0.005, seed=11 + 11 * l) for l in range(a.lanes)]
        chats = {0: {"prompt": list(A), "turn": 0}, 1: {"prompt": list(C), "turn": 0}}
        live = {}
        rs = RS.state(m)
        npad = [0]

        def admit(lane):
            ch = chats[lane]
            if ch["turn"]:
                ch["prompt"] = ch["prompt"] + ch["reply"] + pad[npad[0]: npad[0] + a.extra]
                npad[0] += a.extra
            ch["turn"] += 1
            c0 = rs.stats["captures"]
            mm0 = rs.stats["mismatch"]
            tb = time.time()
            t, _, nxt = be.prefill(lane, ch["prompt"], prm[lane], True, False)
            live[lane] = {"P": len(ch["prompt"]), "out": [int(t)], "drafts": nxt, "steps_ms": [],
                          "prefill_s": round(time.time() - tb, 3), "captures0": c0, "mismatch0": mm0}

        def steps(lanes, n):
            for _ in range(n):
                req = {l: (live[l]["out"][-1], live[l]["drafts"], live[l]["P"] + len(live[l]["out"]) - 1, prm[l])
                       for l in lanes}
                ts = time.time()
                res = be.spec_step(req)
                ms = 1e3 * (time.time() - ts)
                for l, (em, nd) in res.items():
                    live[l]["out"] += em
                    live[l]["drafts"] = nd
                    live[l]["steps_ms"].append(round(ms, 2))

        def done(lane):
            s = live.pop(lane)
            o = s["out"]
            be.release(lane, emitted=o[:-1], raw=o)
            ch = chats[lane]
            ch["reply"] = o[:-1]
            out["replies"].append({"lane": lane, "turn": ch["turn"], "P": s["P"], "tokens": o, "prefill_s": s["prefill_s"],
                                   "steps_ms": s["steps_ms"], "first_step_ms": s["steps_ms"][0] if s["steps_ms"] else None,
                                   "captures": rs.stats["captures"] - s["captures0"],
                                   "mismatch": rs.stats["mismatch"] - s["mismatch0"]})

        nsteps = max(1, a.new // (a.depth + 1))
        if a.lanes == 1:
            for _ in range(a.turns):
                admit(0)
                steps([0], nsteps)
                done(0)
        else:
            admit(0)
            steps([0], 3)
            admit(1)
            steps([0, 1], nsteps)
            done(0)
            admit(0)
            steps([0, 1], nsteps)
            done(1)
            admit(1)
            steps([0, 1], nsteps)
            done(0)
            done(1)
        out["residency"] = dict(rs.stats)
        out["traces"] = {f"{type(d).__name__}@{i}": [str(k) for k in d.traces] for i, d in enumerate(m.decoders)
                         if getattr(d, "traces", None)}
        out["trace_mb"] = {f"{type(d).__name__}@{i}": {str(k): v for k, v in d.trace_mb.items()}
                           for i, d in enumerate(m.decoders) if getattr(d, "trace_mb", None)}  # region in use after each capture
        out["kind_mb"] = {f"{k[0]}/{k[1]}": round(v, 2) for k, v in rs.sizes.items()}
        out["region_end_mb"] = RS.region_mb(mesh)
        st = rs.stats
        if arm == "off":
            proof = {"no_sections": st["sections"] == 0}
        elif a.negctl:
            hit = [r for r in out["replies"] if r["lane"] == 0 and r["turn"] == a.negctl]
            rest = [r for r in out["replies"] if not (r["lane"] == 0 and r["turn"] == a.negctl)]
            proof = {"sections": st["sections"] > 0, "kept_one": len(kept) == 1,
                     "mismatch_in_that_reply": len(hit) == 1 and hit[0]["mismatch"] >= 1,
                     "no_mismatch_elsewhere": all(r["mismatch"] == 0 for r in rest) and st["mismatch"] == 1,
                     "no_freed_unexpected": st.get("freed_unexpected", 0) == 0}
        else:
            proof = res_proof(out, a.evict)
        if a.expect:
            out["opened"] = opened_as_claimed(out, a.expect)
            proof["opened_as_claimed"] = out["opened"]["ok"]
        out["proof"] = proof
        ok = all(proof.values())
        m.release_traces(force=True)
    finally:
        out["pass"] = ok
        out["wall_s"] = round(time.time() - t0, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1, default=str)
        R.close_mesh(mesh)
    first = [(r["lane"], r["turn"], r["first_step_ms"], r["captures"], r["mismatch"]) for r in out["replies"]]
    print("N52 residency gate", arm, "check" if RS.CHECK else "", "negctl" if a.negctl else "", "evict" if a.evict else "",
          "PASS" if ok else "FAIL",
          out.get("proof"), "first steps (lane, turn, ms, captures, mismatch)", first, out["wall_s"], "s", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
