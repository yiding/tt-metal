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
    ap.add_argument("--replicas", action="store_true",
                    help="N48: the lane's DSA / MTP cache rows [0, live) equal on every card after prefill, plain and "
                         "spec decode, save / restore, rollback and the shared-prefix restore (one-replica KV images)")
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

        def replica(l, rows, tag):
            """N48 (--replicas): every DSA / MTP cache of lane l, rows [0, rows), bitwise equal on every card"""
            if not a.replicas:
                return
            from models.demos.blackhole.nc95.tt.prefix_store import dsa_states, dsa_tensors, lane_rows

            bad, n = [], 0
            for j, s_ in enumerate(dsa_states(m, be.states[l])):
                for t in dsa_tensors(s_):
                    pool = t is s_.get("kvp") or t is s_.get("ik")  # N54: a paged pool is read as the lane's rows
                    # a paged pool: exactly rows [0, rows) of the lane, refused past the blocks it holds (lane_rows)
                    xs = [(lane_rows(s_, ttnn.to_torch(d_), rows, f"replica {tag}") if pool
                           else ttnn.to_torch(d_)[..., : min(rows, int(tuple(t.shape)[-2])), :]).contiguous()
                          for d_ in ttnn.get_device_tensors(t)]
                    n += 1
                    if len(xs) != a.tp or not all(torch.equal(xs[0].view(torch.uint8) if xs[0].dtype != torch.uint8 else xs[0],
                                                              x.view(torch.uint8) if x.dtype != torch.uint8 else x) for x in xs[1:]):
                        bad.append(f"state {j} {tuple(t.shape)}")
            r = {"tag": tag, "lane": l, "rows": rows, "tensors": n, "bad": bad}
            out.setdefault("replicas", []).append(r)
            out["ok"] &= not bad
            print("replica", json.dumps(r), flush=True)

        def live(l):
            return state[l]["p"] + len(state[l]["gen"]) - 1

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
            replica(l, P, "prefill cold")
        # host <-> device copies, each followed by a prefill
        for l in range(a.lanes):
            step([l])
            replica(l, live(l), "spec step")
            hg, nb = ops.save_gdp(l)
            note("save_gdp", lane=l, bytes=nb)
            ops.restore_gdp(l, hg)
            note("restore_gdp", lane=l)
            img = ops.save_kv(l, P + 8)
            note("save_kv", lane=l, bytes=img.nbytes)
            ops.restore_kv(l, img)
            note("restore_kv", lane=l)
            replica(l, P + 8, "restore_kv")
            t, nb = ops.hidden(l)
            note("hidden", lane=l, bytes=nb)
            # (N54 S2 run 4) the cache's lane record goes with the state: on the shared pool reset gives the lane's
            # blocks back, and a record left behind makes the next prefill spill rows the lane no longer holds. Every
            # serving reset does both (PrefixCache._setup after _release_lane, the backend's retry after drop_failed).
            cache.forget(l)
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
                replica(l, Pn, f"cont {base}->{Pn}")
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
            replica(l, live(l), f"rollback a={a_}")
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
        # conversations sharing more than a grid segment on one lane (post3 O1 chat): each new one starts in lane mode
        # from the shared grid point, so the lane's points past it (the previous conversation's) are spilled first
        # (save_kv, then restore_gdp with no KV restore). Back to A: a host restore of A's spilled image. Arms: "ref"
        # (A, then A's follow-up) and "switch" (A, B, C, then A's follow-up): the follow-up's KV image, first token
        # and 3 spec steps must be bitwise equal (same start, same passes; only where A's rows came from differs).
        seg = sv["seg"]
        stream = (toks + toks[::-1]) * 3

        def rows_hash(l, rows):
            """sha1 of every DSA / MTP cache's rows [0, rows) per card (the lane's live history; rows past it are
            whatever an earlier history left)"""
            import hashlib

            from models.demos.blackhole.nc95.tt.prefix_store import dsa_states, dsa_tensors, lane_rows

            h = hashlib.sha1()
            for s_, t in [(s_, t) for s_ in dsa_states(m, be.states[l]) for t in dsa_tensors(s_)]:
                for d_ in ttnn.get_device_tensors(t):
                    x = ttnn.to_torch(d_)
                    if t is s_.get("kvp") or t is s_.get("ik"):  # N54: a paged pool is read as the lane's rows
                        x = lane_rows(s_, x, rows, "rows_hash")  # (refused past the blocks the lane holds)
                    h.update(x[..., :rows, :].contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()[:16]

        def safe_list(x):
            try:
                return [int(v) for v in x]
            except Exception:  # noqa: BLE001 (device-side drafts: compared by identity)
                return f"{type(x).__name__}@{id(x)}"

        def lane_snapshot(l):
            """another lane's whole state: live cache rows, GDP tensors, pending token / drafts, its stored points"""
            import hashlib

            from models.demos.blackhole.nc95.tt import gdp

            h = hashlib.sha1()

            def feed(k, v):
                if isinstance(v, ttnn.Tensor):
                    try:
                        for d_ in ttnn.get_device_tensors(v):
                            h.update(ttnn.to_torch(d_).contiguous().view(torch.uint8).numpy().tobytes())
                    except Exception as e:  # noqa: BLE001 (a freed tensor: recorded as such)
                        h.update(f"{k}:unreadable {type(e).__name__}".encode())
                elif isinstance(v, (list, tuple)):
                    for j, x in enumerate(v):
                        feed(f"{k}.{j}", x)
                elif v is None or isinstance(v, (bool, int, float, str)):
                    h.update(f"{k}={v!r}".encode())

            # raw (N29): a pending folded commit is part of the state; reading through the state would refuse it and
            # settling it would change the lane being checked
            with gdp._inside():
                for s_ in gdp_states(m, be.states[l]):
                    for k in sorted(dict.keys(s_), key=str):
                        feed(str(k), dict.__getitem__(s_, k))
            live = state[l]["p"] + len(state[l]["gen"]) - 1
            pts = sorted((k[0], e.point.kind) for k, e in cache.store.entries.items() if e.point.where == f"lane:{l}")
            # N54 S2 (run 4): on the shared pool a reset lane (the plain-decode section above) holds no blocks while
            # state[l] still names its last history: the rows it holds are hashed (min(live, held)), and its block ids
            # are part of the snapshot (a lane the run took blocks from, or gave some, differs)
            from models.demos.blackhole.nc95.tt.prefix_store import dsa_states, held_rows

            s0 = dsa_states(m, be.states[l])[0]
            held = held_rows(s0)
            pv = s0.get("pv")
            blocks = None if pv is None else list(pv.pool.lanes.get(pv.lane, []))
            return {"rows": rows_hash(l, live if held is None else min(live, held)), "blocks": blocks,
                    "gdp": h.hexdigest()[:16], "gen": list(state[l]["gen"]), "drafts": safe_list(state[l]["drafts"]),
                    "points": pts, "lane": repr(cache.lanes[l])[:200]}

        if a.replicas:  # plain decode rows (the plain decoder, as vLLM's non-spec requests): 4 steps per lane
            for l in lanes:
                prefill(l, toks[3000 + 100 * l: 3000 + 100 * l + P], "plain base")
                t, p_ = state[l]["gen"][0], state[l]["p"]
                for i in range(4):
                    t = int(be.plain_step(l, t, p_ + i, None).argmax())
                note("plain steps", lane=l)
                replica(l, p_ + 4, "plain decode")
                cache.forget(l)
                ops.reset(l)
        out["shared_prefix"] = {}
        for sl in lanes:
            # conversations sharing more than a grid segment on lane sl (post3 O1 chat): each new one starts in lane
            # mode from the shared grid point, so the lane's points past it (the previous conversation's) are spilled
            # first (save_kv, then restore_gdp with no KV restore). Back to A: a host restore of A's spilled image.
            # Arms: "ref" (A, then A's follow-up) and "switch" (A, B, C, then A's follow-up): the follow-up's first
            # token, 3 spec steps and cache rows [0, live) bitwise. B=2: the other lane's state and points untouched.
            # Each lane its own token streams (a lane's run must not hit the other's points).
            o0 = 50 * sl
            Xs = stream[o0: o0 + seg + 108]  # shared prefix past the grid point seg
            conv = {k: Xs + toks[o0 + a0: o0 + a1] for k, (a0, a1) in
                    {"A": (100, 160), "B": (200, 400), "C": (500, 540)}.items()}
            A2 = conv["A"] + toks[o0 + 700: o0 + 730]
            others = [l for l in lanes if l != sl]
            # the other lane may hold a pending N29 folded commit (from the two-lane steps above); a later prefill /
            # decoder switch settles it (post5 try 2: lane 1's raw GDP changed, pending -> applied), which is the same
            # state. Settle it first so before / after compare the committed state (pending recorded).
            pend_before = {l: any(dict.get(s_, "pend") is not None for s_ in gdp_states(m, be.states[l])) for l in others}
            for l in others:
                settle(gdp_states(m, be.states[l]))
            before = {l: lane_snapshot(l) for l in others}
            shared = {}
            for arm, order in (("ref", ["A"]), ("switch", ["A", "B", "C"])):
                cache.forget(sl)
                ops.reset(sl)
                modes = []
                for k in order:
                    prefill(sl, conv[k], f"shared L{sl} {arm} {k}", want=None if k == "A" else "lane")
                    modes.append((k, be.last_prefix))
                    step([sl])
                    g, v = state[sl]["gen"], state[sl]["verify"]
                    be.release(sl, g, g, v, delivered=g)
                prefill(sl, A2, f"shared L{sl} {arm} A2")
                replica(sl, len(A2), f"shared L{sl} {arm} A2 ({(be.last_prefix or {}).get('mode')})")
                d = be.last_prefix
                for _ in range(3):
                    step([sl])
                shared[arm] = {"modes": modes + [("A2", d)], "gen": list(state[sl]["gen"]),
                               "image": rows_hash(sl, len(A2) + len(state[sl]["gen"]) - 1)}
            r = {"ref_A2": shared["ref"]["modes"][-1][1], "switch_modes": shared["switch"]["modes"],
                 "gen_equal": shared["ref"]["gen"] == shared["switch"]["gen"],
                 "image_equal": shared["ref"]["image"] == shared["switch"]["image"]}
            sw = shared["switch"]["modes"]
            r["lane_spills"] = [m_[1].get("mode") for m_ in sw[1:3]] == ["lane", "lane"]
            r["a2_host"] = sw[-1][1].get("mode") == "host" and sw[-1][1].get("start", 0) >= len(conv["A"])
            r["a2_same_start"] = sw[-1][1].get("start") == r["ref_A2"].get("start")
            for l in others:
                settle(gdp_states(m, be.states[l]))  # (a pending commit the run left: compared committed, as before)
            after = {l: lane_snapshot(l) for l in others}
            r["others_pending_before"] = pend_before
            r["others_untouched"] = {l: {k: before[l][k] == after[l][k] for k in before[l]} for l in others}
            out["shared_prefix"][sl] = r
            note(f"shared prefix check L{sl}", **r)
            out["ok"] &= all(r[k] for k in ("gen_equal", "image_equal", "lane_spills", "a2_host", "a2_same_start"))
            out["ok"] &= all(all(v.values()) for v in r["others_untouched"].values())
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
