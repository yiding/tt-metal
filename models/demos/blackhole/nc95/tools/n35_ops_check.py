# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 card check: every tt/prefix_cache.DeviceOps method under SERVING rules (a few card minutes, blocks 2 + 3).

Three times a prefix-cache path worked in isolation and failed when served (2026-12-22: the N29 pending commit at
rollback; then the rollback's eager slices, a forbidden program-cache miss). This opens the model the way the vLLM
backend does (tools/nc95_vllm.NC95DeviceBackend: decoders built, tt/serving.open_serving with every program warmed,
the rollback warm included, traces on, then program-cache misses forbidden) and calls every DeviceOps method that
PrefixCache.prefill / end_turn can reach, each followed by a prefill:

  save_gdp / restore_gdp, save_kv / restore_kv, reset, hidden, mtp_row, rollback(lane, a) for every verify row a
  (after two speculative steps: the second verify folds the first's commit, so the state is pending), then
  PrefixCache.prefill (own / lane / host / cold, as the decisions fall) and one more speculative step.
  --lanes 2: also the lanes decoder; lane 0 is rolled back while lane 1's commit is pending, then a two-lane step.

PASS: no exception (no program-cache miss) and every rollback leaves, per GDP state and device, S = the verify
snapshot row a and the window = history rows a+1..a+3 bitwise (what the eager GDPLayer._commit copies), read on the
host before / after the rollback.

    /data/tools/tt-hw -n n35-ops env PYTHONPATH=$PWD TT_METAL_HOME=/data/tt-metal \\
        python models/demos/blackhole/nc95/tools/n35_ops_check.py --lanes 1 --out ops_b1.json
"""

import argparse
import json
import os
import sys
import time
import traceback

import torch

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


CONT_CASES = [(32, 1569), (33, 1569), (700, 2200), (1000, 2600), (2000, 2600), (2100, 3000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=[2, 3])  # a GDP and a DSA + MoE block (N34 sims)
    ap.add_argument("--lanes", type=int, default=1, choices=[1, 2])
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--prompt-len", type=int, default=700)
    ap.add_argument("--allow-misses", action="store_true",
                    help="diagnostic: misses allowed after the open; each step records the program entries it added "
                         "(every missing program in one run; the check still FAILs on any)")
    a = ap.parse_args()
    os.environ["NC95_VLLM_PREFIX_CACHE"] = "1"  # the backend builds the cache (and warms the rollback) as served

    from models.demos.blackhole.nc95.tools.common import load_avg
    from models.demos.blackhole.nc95.tt import runtime as R

    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    P = a.prompt_len
    out = {"args": vars(a), "load_start": load_avg(), "steps": [], "rollbacks": [], "ok": True}
    mesh = R.open_mesh(a.tp)  # sets the TP before any module imports contracts (as n34_card_gate does)
    import ttnn

    from models.demos.blackhole.nc95.tools.nc95_vllm import NC95DeviceBackend
    from models.demos.blackhole.nc95.tt.decode import SPEC_DEPTH
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.prefix_store import gdp_states, settle
    t_all = time.time()

    def host(t):
        return [ttnn.to_torch(d).contiguous() for d in ttnn.get_device_tensors(t)]

    def raw(s, k):
        from models.demos.blackhole.nc95.tt import gdp

        with gdp._inside():
            return host(dict.__getitem__(s, k))

    last = [None]

    def note(what, **kw):
        e = int(mesh.num_program_cache_entries())
        if last[0] is not None:
            kw["new_programs"] = e - last[0]
            if e > last[0]:
                out["ok"] = False
                out.setdefault("missed", []).append({"step": what, "programs": e - last[0]})
        last[0] = e
        out["steps"].append({"step": what, **kw})
        print("step", what, json.dumps(kw)[:200], flush=True)

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=a.lanes)
        be = NC95DeviceBackend(m, a.lanes, SPEC_DEPTH, spec=True)
        sv = be.serving
        out["serving"] = {k: sv.get(k) for k in ("seg", "open_s", "decode_s", "rollback_warm", "rollback_warm_s",
                                                 "forbidden", "programs", "keep_front_warm")}
        assert sv.get("forbidden") and sv.get("rollback_warm") == a.lanes, out["serving"]
        if a.allow_misses:
            mesh.set_program_cache_misses_allowed(True)
        note("open")
        cache, ops = be.cache, be.cache.ops
        R_ = SPEC_DEPTH + 1
        prompts = [toks[i * 3000: i * 3000 + P] for i in range(a.lanes)]
        state = {}

        def prefill(l, prompt, tag, want=None):
            t0, _, nxt = be.prefill(l, prompt, None, True, False)
            state[l] = {"gen": [t0], "drafts": nxt, "p": len(prompt), "prompt": list(prompt)}
            pre = be.last_prefix
            note(f"prefill {tag}", lane=l, P=len(prompt), prefix=pre)
            mode = pre.get("mode") if isinstance(pre, dict) else getattr(pre, "mode", None)
            start = pre.get("start") if isinstance(pre, dict) else getattr(pre, "start", None)
            # start: the first new token (off the tile grid: the pass starts at start // 32 * 32 with front rows)
            if want is not None and not (mode == want and start and 0 < start < len(prompt)):
                out["ok"] = False  # the step must exercise the continuation path it names
                out.setdefault("wrong_mode", []).append({"step": tag, "lane": l, "want": want, "mode": mode,
                                                         "start": start})

        def step(lanes):
            st = {l: (state[l]["gen"][-1], state[l]["drafts"], state[l]["p"] + len(state[l]["gen"]) - 1, None)
                  for l in lanes}
            res = be.spec_step(st)
            for l, (em, nd) in res.items():
                state[l]["verify"] = (st[l][2], len(em) - 1)
                state[l]["gen"] += list(em)
                state[l]["drafts"] = nd
            note("spec step", lanes=list(lanes), emitted={l: len(e) for l, (e, _) in res.items()})

        for l in range(a.lanes):
            prefill(l, prompts[l], "cold")
        # host <-> device copies, each followed by a prefill
        for l in range(a.lanes):
            step([l])
            hg, nb = ops.save_gdp(l)
            note("save_gdp", lane=l, bytes=nb)
            ops.restore_gdp(l, hg)
            note("restore_gdp", lane=l)
            img = ops.save_kv(l, P + 8)
            note("save_kv", lane=l, bytes=img.nbytes)
            ops.restore_kv(l, img)
            note("restore_kv", lane=l)
            t, nb = ops.hidden(l)
            note("hidden", lane=l, bytes=nb)
            ops.reset(l)
            note("reset", lane=l)
            prefill(l, prompts[l], "after reset")
            ops.set_pos(l, P)
            ops.mtp_row(l, P - 1, state[l]["gen"][0], t)  # drafter row P-1 = (token P = t0, the kept hidden)
            note("mtp_row", lane=l)
            prefill(l, prompts[l] + toks[1500:1540], "after mtp_row", want="own")  # an off-grid own continuation
        # own continuations that start below the small K / V caches' end (2048) and run past it (kv_write.tile_rows),
        # with front rows 0 / > 0 (keep_front), and one that starts past it: (state tokens, prompt tokens)
        for i, (base, Pn) in enumerate(CONT_CASES):
            for l in range(a.lanes):
                o = 150 * (i + 1) + 75 * l  # each case and lane its own token stream (not prompts[0]'s either)
                prefill(l, toks[o: o + base], f"cont base {base}")
                prefill(l, toks[o: o + Pn], f"cont {base}->{Pn}", want="own")
        # rollback for every verify row a, after a pending (folded) commit; then prefill + a step
        for a_ in range(R_):
            for l in range(a.lanes):
                prefill(l, prompts[l], f"rb{a_} base")
            step(list(range(a.lanes)) if a.lanes == 2 else [0])  # B=2: the lanes decoder (both lanes pending)
            step(list(range(a.lanes)) if a.lanes == 2 else [0])  # the second verify folds the first's commit
            l = 0
            sts = gdp_states(m, be.states[l])
            pend = [dict.get(s, "pend") is not None for s in sts]
            snap = [raw(s, "snap") for s in sts]
            hist = [raw(s, "hist") for s in sts]
            ops.rollback(l, a_)
            bad = 0
            for s, sn, hi in zip(sts, snap, hist):
                S, W = raw(s, "S"), raw(s, "win")
                for d in range(len(S)):
                    bad += not torch.equal(S[d].view(torch.uint8), sn[d][a_: a_ + 1].view(torch.uint8))
                    bad += not torch.equal(W[d].view(torch.uint8), hi[d][:, :, a_ + 1: a_ + 4].view(torch.uint8))
            other_pending = None
            if a.lanes == 2:
                other_pending = any(dict.get(s, "pend") is not None for s in gdp_states(m, be.states[1]))
            r = {"a": a_, "pending_before": sum(pend), "states": len(sts), "mismatch": bad,
                 "lane1_pending_after": other_pending}
            out["rollbacks"].append(r)
            out["ok"] &= bad == 0
            note("rollback", **r)
            v = state[l]["verify"]
            keep = len(state[l]["gen"]) - (v[1] + 1) + a_ + 1  # the tokens up to verify row a
            state[l]["gen"] = state[l]["gen"][:keep]
            state[l]["drafts"] = [state[l]["gen"][-1]] * SPEC_DEPTH
            be._state_changed(l)
            step(list(range(a.lanes)) if a.lanes == 2 else [0])
            settle([s for st in be.states for s in gdp_states(m, st)])
        # the prefix cache's own paths, end to end: a turn, end_turn with a rollback, the next turn's prefill
        prefill(0, prompts[0], "turn 1")
        step([0])
        step([0])
        g, v = state[0]["gen"], state[0]["verify"]
        emitted = g[: len(g) - 1] if v[1] >= 1 else g  # one overshoot token when the last verify accepted one
        be.release(0, emitted, g, v, delivered=emitted)
        note("release (end_turn)", hand_back=be.stats["hand_back"], errors=be.stats["hand_back_errors"],
             rollbacks=cache.stats["rollbacks"])
        out["ok"] &= be.stats["hand_back_errors"] == 0
        # the next turn continues the delivered history (prompt + every emitted token): an own continuation
        prefill(0, prompts[0] + emitted + toks[1600:1630], "turn 2", want="own")
        step([0])
        # a cached prefill that raises (forced: the packed-cache row write of lane 0's own continuation) is retried
        # cold by the backend; every lane's tokens equal a run where lane 0 prefilled cold (lane 1 undisturbed)
        from models.demos.blackhole.nc95.tt.fused import kv_write as KW

        lanes = list(range(a.lanes))
        X = [toks[2000 + 300 * l: 2300 + 300 * l] for l in lanes]
        ext = toks[2900:2960]
        runs = {}
        for arm in ("cold", "forced"):
            for l in lanes:
                cache.forget(l)
                ops.reset(l)
            for l in lanes:
                prefill(l, X[l], f"retry {arm} base")
            if arm == "cold":
                cache.forget(0)
                ops.reset(0)
                prefill(0, X[0] + ext, "retry cold reference")
            else:
                orig, calls = KW.chunk_rows, [0]

                def boom(*args, **kw):
                    calls[0] += 1
                    if calls[0] == 1:
                        raise RuntimeError("N35 ops check: forced failure in a cached prefill")
                    return orig(*args, **kw)

                KW.chunk_rows = boom
                try:
                    prefill(0, X[0] + ext, "retry forced")
                finally:
                    KW.chunk_rows = orig
            for _ in range(3):
                step(lanes)
            runs[arm] = {l: list(state[l]["gen"]) for l in lanes}
        r = {"retries": be.stats["prefill_retries"], "mode": (be.last_prefix or {}).get("mode"),
             "lanes_equal": {l: runs["cold"][l] == runs["forced"][l] for l in lanes}}
        out["retry"] = r
        note("retry check", **r)
        out["ok"] &= r["retries"] == 1 and r["mode"] == "cold" and all(r["lanes_equal"].values())
    except Exception as e:  # noqa: BLE001 (a miss is the finding)
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"[:2000]
        out["traceback"] = traceback.format_exc()[-4000:]
        print("ERROR", out["error"][:400], flush=True)
    finally:
        out["wall_s"] = round(time.time() - t_all, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("N35 ops check", "PASS" if out["ok"] else "FAIL", out.get("serving"), flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
