# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 reference set of the TARGET configuration (coordinator 12-25): K128 x 14 cached layers with streamed prefill,
the 524,288-row shared paged pool, 4 packed lanes, trace residency (192 MB) with recording at open, mode 2
(NC95_DSA_RT_WIDTH=2), N53's mask table, the prefix cache. One open (n38_target_run.open_target: the server's
NC95DeviceBackend as initialize_vllm_model opens it), then, on that backend, in a fixed order:

  tf       (run last, see Order) teacher-forced rows at 1, 2, 3 and 4 live lanes: each lane's prompt prefilled (all but the last --tf-tokens
           tokens), then those tokens forced --tf-rows (3, the verify's) rows per pass through the lanes path
           (decode.StepInputs at 1 lane, lanes.LaneInputs at 2-4, the decoders' key class step_bucket), the device
           head's top --top ids and logits per row (as lanes.json's rows, values kept exactly). Misses are allowed
           inside this part only (eager passes the open's warm does not run: the head at 3K rows); the new program
           count is recorded. Each lane it uses is forgotten by the prefix cache and reset first (it may hold an
           idle history from append) and reset after.
  replies  served replies through n38_target_run.Run (the server's chunked schedule: one 8192-row chunk, then one
           decode step of the live lanes; the next prompt --gap-steps steps after the previous is in; finished lanes
           packed by lane swaps), greedy and sampled lanes mixed, 1 to 4 live streams, one prompt above 33k tokens
           loading in chunks while the others decode; per-prompt reply lengths staggered so a low lane ends first (a
           packing swap of a live stream). Per stream: every token (raw and emitted), the emitted count per step
           (accepted + 1), the prefix-cache decision of its prefill.
  append   the prefix cache: (a) one reply's history + a new turn on its own lane (an own-lane continuation);
           (b) another reply's lane released to the host first (the pool's idle-lane release, SharedBlockPool._release_idle
           as _reclaim runs it when it needs blocks: be._release_idle's spill, then the blocks) and then continued the same way (a host restore = the block
           release / reload). Both as one Run (two live streams).

Expert cache determinism (the comparison rule; see the module note in the lab note): every pass reads one table
version, chosen on the host at the pass boundary from the policy (LRU order, the doorkeeper window, a per-pass upload
credit counted in experts, not time); the slot copies and the table write are queued on cq 0 ahead of the pass and the
staging writes are fenced by events, so upload completion time changes only when a pass starts, never which experts
hit; the CPU misses are bitwise independent of the thread count (cpu/nc95_moe.cpp fixed-order reduction); streamed
prefill layers are waited for by event. The inputs that decide the state are the warm set at open, the sequence of
passes and the rows each pass routes, i.e. this tool's schedule, which counts steps and chunks (no wall-clock rule).
So two opens running this tool must agree exactly (tokens, accepted counts, per-step hits / misses / admissions, TF
logits); the queue compares them with cmp.py and keeps the pair only if identical. The json's "result" section holds
the outputs without the cache counters (result_view), so a later change of cache policy or slot count, which changes
hits / misses / admissions by design, can be compared on its outputs alone: cmp.py REF.json NEW.json result.

Order (coordinator 12-25, after r1): replies, append, then tf last, so the replies run on the recordings made at open,
as in the server. tf's forced-row passes at 3K rows compile programs the server never runs (r1: 4 programs, 4 DRAM
blocks of 8192 B, top of the bank); tt-metal keeps each new program's kernel binaries in a DRAM buffer as long as the
program-cache entry, so the residency section check sees new blocks and releases every trace. That is the check doing
its job; tf records, per lane count, the new programs and the new blocks, and its mismatch is allowed only if every
block is explained as one kernel-binary buffer per new program (tf_explained). The cache state entering tf is the one
after append: still a fixed schedule.

Exit 0 when every part ran (no exception, no dropped misses, zero residency mismatches in replies and append, tf's
explained), 3 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from types import SimpleNamespace

from models.demos.blackhole.nc95.tools import n38_target_run as TR
from models.demos.blackhole.nc95.tools.common import load_avg

# replies: (id, sampled, max_new); the first ends first while the later ones still run (a packing swap mid-reply)
REPLIES = (("ctx1k", True, 96), ("long", False, 224), ("ctx8k", True, 192), ("t40k", True, 128))
TF_IDS = ("ctx1k", "long", "ctx8k", "math")
APPEND = ("ctx1k", "long")  # (a) own lane, (b) released to the host first
LONG_ID, LONG_ROWS = "t40k", 40960  # above 33k: the first 40,960 tokens of ctx262k


def prompts_from(path: str) -> dict:
    ps = {p["id"]: p for p in json.load(open(path))}
    if LONG_ID not in ps and "ctx262k" in ps:
        ps[LONG_ID] = {"id": LONG_ID, "tokens": ps["ctx262k"]["tokens"][:LONG_ROWS]}
    return ps


def _clean(x):
    """the run's records without wall-clock stamps cmp.py would compare (t_end, t_tok)"""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if k not in ("t_end", "t_tok")}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


# --------------------------------------------------------------------------------------------- teacher forcing


def tf_rows(m, be, prompts, ids, n_tok: int, rows: int, top: int) -> list:
    """teacher-forced rows at len(ids) live lanes (lanes 0..K-1); returns per lane {id, P, rows, top ids, top values}"""
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import StepInputs, step_bucket
    from models.demos.blackhole.nc95.tt.lanes import LaneInputs

    K = len(ids)
    st = be.states[:K]
    smax = be.one[0].smax
    key_ar = m.key_arange(smax)
    cache = getattr(be, "cache", None)
    seqs = []
    for l, i in enumerate(ids):
        toks = prompts[i]["tokens"]
        P = len(toks) - n_tok
        if cache is not None:  # (tf runs last: the lane may hold an idle history; a prefill without the cache)
            cache.forget(l)
        m.reset_state(st[l])
        be._state_changed(l)
        m.prefill(toks[:P], st[l], seg=be.seg, mtp=False)
        seqs.append((toks, P))
    inp = StepInputs(m, rows) if K == 1 else LaneInputs(m, K, rows)
    got = [{"ids": [], "vals": []} for _ in range(K)]
    for j in range(0, n_tok, rows):
        ps = [P + j for _, P in seqs]
        for l, p in enumerate(ps):
            m.kv_grow(st[l], p + rows)  # (the decoders grow before a step; DevPos passes do not)
        x = torch.cat([m.emb[torch.tensor(t[p : p + rows])].float() for (t, _), p in zip(seqs, ps)])
        if K == 1:
            inp.set(x, ps[0])
            h = m.forward_x(inp.x, st[0], inp.devpos(key_ar, step_bucket(ps[0] + rows, smax)))
        else:
            inp.set(x, ps)
            h = m.forward_x(inp.x, st, inp.lanepos(key_ar, tuple(step_bucket(p + rows, smax) for p in ps)))
        lg = m.logits(h)
        ttnn.deallocate(h)
        v, ix = torch.topk(lg.float(), top, dim=-1)
        for l in range(K):
            got[l]["ids"] += ix[l * rows : (l + 1) * rows].tolist()
            got[l]["vals"] += v[l * rows : (l + 1) * rows].tolist()
    for l in range(K):
        m.reset_state(st[l])
        be._state_changed(l)
    return [{"lanes": K, "lane": l, "id": ids[l], "P": seqs[l][1], "rows": rows, "tokens": n_tok, **got[l]}
            for l in range(K)]


def run_tf(m, be, prompts, a) -> dict:
    from models.demos.blackhole.nc95.tt import residency as RS

    out, c0 = [], TR.counters(m, be)
    e0 = int(m.mesh.num_program_cache_entries())
    on = RS.active(m)
    per_k = []
    m.mesh.set_program_cache_misses_allowed(True)
    try:
        with RS.section(m, "tf"):
            for K in range(1, a.lanes + 1):
                b0, p0 = (RS.snapshot(m.mesh) if on else None), int(m.mesh.num_program_cache_entries())
                out += tf_rows(m, be, prompts, TF_IDS[:K], a.tf_tokens, a.tf_rows, a.top)
                new = RS.extra(b0, RS.snapshot(m.mesh)) if on else {}
                per_k.append({"lanes": K, "new_programs": int(m.mesh.num_program_cache_entries()) - p0,
                              "new_blocks": {bt: [list(b) for b in bs] for bt, bs in new.items()}})
                print("n52 ref tf", K, "lanes", per_k[-1], flush=True)
    finally:
        m.mesh.set_program_cache_misses_allowed(False)
    d = TR.delta(c0, TR.counters(m, be))
    sec = [r for r in RS.state(m).stats.get("last", []) if r["section"] == "tf"] if on and d.get("mismatch") else []
    return {"rows": out, "new_programs": int(m.mesh.num_program_cache_entries()) - e0, "per_lanes": per_k,
            "section_blocks": sec[-1]["blocks"] if sec else {}, "explained": tf_explained(per_k, d, sec, on), "d": d}


PROGRAM_PAGE = 2048  # tt-metal HostMemDeviceCommand::PROGRAM_PAGE_SIZE: a kernel-binary buffer's page


def tf_explained(per_k, d, sec, on: bool = True) -> dict:
    """tf's residency mismatch allowed only as program binaries: tt-metal gives every new program (mesh workload) one
    replicated DRAM kernel-binary buffer at its first enqueue (mesh_workload.cpp: MeshBuffer, DRAM, bottom_up=false,
    PROGRAM_PAGE_SIZE pages), kept as long as the program-cache entry. So at each lane count: no L1 / L1_SMALL block,
    exactly one DRAM block per new program, sizes whole pages; and the section's own record (its blocks against the entry
    table) holds no block outside those."""
    why = []
    ok_blocks = set()
    for r in per_k if on else ():  # (residency off: no tables, no section check)
        nb = r["new_blocks"]
        if any(bt != "DRAM" and bs for bt, bs in nb.items()):
            why.append(f"lanes {r['lanes']}: non-DRAM blocks {nb}")
        dram = [tuple(b) for b in nb.get("DRAM", [])]
        if len(dram) != r["new_programs"]:
            why.append(f"lanes {r['lanes']}: {len(dram)} DRAM block(s) for {r['new_programs']} new program(s)")
        if any(s % PROGRAM_PAGE for _, s in dram):
            why.append(f"lanes {r['lanes']}: a block not in {PROGRAM_PAGE} B pages {dram}")
        ok_blocks |= set(dram)
    if sec:
        rec = sec[-1]
        out = {bt: [b for b in bs if bt != "DRAM" or tuple(b) not in ok_blocks] for bt, bs in rec["blocks"].items()}
        out = {bt: bs for bt, bs in out.items() if bs}
        if out or rec.get("freed"):
            why.append(f"section blocks not from tf's programs {out}, freed {rec.get('freed')}")
    return {"ok": not why, "mismatch": int(d.get("mismatch") or 0), "programs": sum(r["new_programs"] for r in per_k),
            "blocks": len(ok_blocks), "why": why}


# --------------------------------------------------------------------------------------------- served replies


class RefRun(TR.Run):
    """n38_target_run.Run with per-prompt sampling (greedy or the model card's sampled defaults) and reply lengths, the
    server's lane choice (core.choose_lane: the longest cached start, an empty lane on a tie) and each prefill's
    prefix-cache decision recorded"""

    def __init__(self, a, m, be, prompts, plan):
        super().__init__(a, m, be, prompts)
        from models.demos.blackhole.nc95.tt.sampling import GREEDY

        self.plan = {i: (s, n) for i, s, n in plan}
        for i, (s, _) in self.plan.items():
            if not s:
                self.params[i] = GREEDY
        self.decisions = {}
        self._next = None

    def _done(self, seq):
        n = self.plan[seq["id"]][1]
        return len(seq["gen"]) >= n or bool(seq["gen"] and seq["gen"][-1] == TR.EOS)

    def _arrive(self):
        self._next = self.queue[0]
        super()._arrive()

    def _free_lane(self):
        busy = {l for l, s in enumerate(self.lanes) if s is not None}
        if self.loading is not None:
            busy.add(self.loading[0])
        free = [l for l in range(self.a.lanes) if l not in busy]
        return self.be.choose_lane(self._next["tokens"], free, True)

    def _chunk(self):
        final = self.loading[2] >= self.loading[1]["P"]
        sid = self.loading[1]["id"]
        super()._chunk()
        if final:  # (mode, start, drafter, the copies' MB: their seconds are timing)
            d = dict(getattr(self.be, "last_prefix", None) or {})
            if "copies" in d:
                d["copies_mb"] = {k: v[0] for k, v in d.pop("copies").items()}
            self.decisions[sid] = d


def seq_record(s) -> dict:
    return {"id": s["id"], "P": s["P"], "end": s.get("end"), "lane_end": s["lane"], "gen": list(s["gen"]),
            "raw": list(s["raw"]), "verify": s.get("verify")}


def run_replies(m, be, prompts, a, plan, name) -> dict:
    ps = [prompts[i] for i, _, _ in plan]
    c0 = TR.counters(m, be)
    run = RefRun(a, m, be, ps, plan)
    run.c = c0
    try:
        run.run()
    finally:
        seqs = run.done + [s for s in run.lanes if s is not None]
        # the emitted count per step and stream (accepted = emitted - 1, the end step may stop short)
        acc = {s["id"]: [st["emitted"][st["ids"].index(s["id"])] for st in run.steps if s["id"] in st["ids"]]
               for s in seqs}
        res = {"steps": _clean(run.steps), "chunks": _clean(run.chunks),
               "streams": {s["id"]: dict(seq_record(s), emitted_per_step=acc[s["id"]],
                                         prefix=run.decisions.get(s["id"])) for s in seqs},
               "d": TR.delta(c0, TR.counters(m, be)),
               "live_counts": sorted({st["n"] for st in run.steps})}
    print("n52 ref", name, json.dumps({k: res[k] for k in ("live_counts", "d")}), flush=True)
    return res, seqs


def append_prompt(seq, tail) -> dict:
    """the stream's whole history (prompt + every token it emitted) + a new turn"""
    return {"id": seq["id"] + "+", "tokens": list(seq["tokens"]) + list(seq["gen"]) + list(tail)}


def run_append(m, be, prompts, a, done) -> dict:
    by = {s["id"]: s for s in done}
    tail = prompts["capital"]["tokens"][1:]  # a new user turn (no BOS)
    pa = [append_prompt(by[i], tail) for i in APPEND]
    for p in pa:
        prompts[p["id"]] = p
    # where its history is now (packing swaps move idle lanes too): the lane whose cached start is the longest
    lane_b = be.choose_lane(pa[1]["tokens"], list(range(a.lanes)), True)
    # the pool's idle-lane release, as _reclaim runs it: the history to the host (be._release_idle through the
    # model's hook), then the lane's blocks back to the free list
    pool = m._pools.pool
    r0 = pool.stats["idle_release_rows"]
    pool._release_idle(lane_b)
    m._pools.sync()
    rel = pool.stats["idle_release_rows"] - r0
    plan = [(pa[0]["id"], False, 48), (pa[1]["id"], True, 48)]
    res, _ = run_replies(m, be, prompts, a, plan, "append")
    res["released"] = {"lane": lane_b, "rows": rel}
    return res


# --------------------------------------------------------------------------------------------- main


def stats_record(be) -> dict:
    st = dict(be.stats)
    for k in ("swap_events", "idle_release_events"):
        if k in st:
            st[k] = [{kk: vv for kk, vv in e.items() if kk not in ("s", "copy_s", "verify_s")} for e in st[k]]
    return st


STREAM_KEYS = ("P", "end", "lane_end", "gen", "raw", "verify", "emitted_per_step", "prefix")


def result_view(out) -> dict:
    """the outputs alone, without the expert cache's counters (hits / misses / admissions / uploads per step and part,
    residency, pool): what a later change of cache policy or slot count is judged by (cmp.py A B result), while the
    whole file stays the identical-pair rule. TF rows (ids + values), every stream's tokens, emitted counts per step,
    end, last lane and prefix-cache decision, the live counts, the append's released rows."""
    r = {}
    if "tf" in out:
        r["tf"] = [{k: x[k] for k in ("lanes", "lane", "id", "P", "rows", "tokens", "ids", "vals")} for x in out["tf"]["rows"]]
    for part in ("replies", "append"):
        if part in out:
            p = out[part]
            r[part] = {"live_counts": p["live_counts"],
                       "streams": {i: {k: s.get(k) for k in STREAM_KEYS} for i, s in sorted(p["streams"].items())}}
            if "released" in p:
                r[part]["released"] = p["released"]
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="validation/nc95-dp11/prompts.json (capital .. ctx262k)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--pool", type=int, default=TR.POOL)
    ap.add_argument("--trace-mb", type=int, default=192)
    ap.add_argument("--gap-steps", type=int, default=8, help="decode steps between a prompt in and the next")
    ap.add_argument("--seed", type=int, default=1225)
    ap.add_argument("--tf-tokens", type=int, default=48)
    ap.add_argument("--tf-rows", type=int, default=3)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--parts", nargs="*", default=["tf", "replies", "append"])
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    if "append" in a.parts and "replies" not in a.parts:
        ap.error("append continues the replies' histories")
    # n38_target_run.Run / open_target's fields
    a.prefill_only, a.cut_trace, a.fit_check, a.max_new = False, False, True, max(n for _, _, n in REPLIES)
    prompts = prompts_from(a.prompts)
    missing = sorted(({i for i, _, _ in REPLIES} | set(TF_IDS) | {"capital"}) - set(prompts))
    if missing:
        ap.error(f"--prompts lacks {missing}")
    out = {"args": {k: v for k, v in vars(a).items() if k != "out"}, "load_start": load_avg(), "error": None,
           "env": {k: v for k, v in os.environ.items() if k.startswith("NC95") or k.startswith("TT_METAL_PINNED")},
           "plan": {"replies": REPLIES, "tf": TF_IDS, "append": APPEND, "long": [LONG_ID, LONG_ROWS]}}
    t0 = time.time()
    mesh = m = be = None
    try:
        mesh, m, be, info = TR.open_target(a)
        out["open"] = info
        out["open_total_s"] = round(time.time() - t0, 2)
        out["prefix_cache"] = be.cache_mode
        c0 = TR.counters(m, be)
        # replies and append first, on the recordings made at open (as the server); tf last: its eager passes
        # compile programs the server never runs, whose kernel binaries stay in DRAM (residency releases the traces)
        if "replies" in a.parts:
            out["replies"], done = run_replies(m, be, prompts, a, REPLIES, "replies")
            if "append" in a.parts:
                out["append"] = run_append(m, be, prompts, a, done)
        if "tf" in a.parts:
            out["tf"] = run_tf(m, be, prompts, a)
        out["result"] = result_view(out)
        out["totals"] = TR.delta(c0, TR.counters(m, be))
        from models.demos.blackhole.nc95.tt import residency as RS

        out["residency"] = dict(RS.state(m).stats)
        out["pool"] = be.pool_stats()
        out["backend"] = stats_record(be)
        out["prefix_summary"] = be.cache_summary()
    except Exception as e:  # noqa: BLE001 (recorded; the verdict fails)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        out["load_end"] = load_avg()
        out["wall_s"] = round(time.time() - t0, 1)
        if mesh is not None:
            try:
                TR.close_target(mesh, m, be)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    tot = out.get("totals") or {}
    served = [out[p]["d"].get("mismatch") for p in ("replies", "append") if p in out]
    tf = out.get("tf") or {}
    out["verdict"] = {"no_error": out["error"] is None, "no_dropped": not tot.get("dropped"),
                      "no_mismatch": not any(served),  # replies + append: zero residency mismatches
                      "tf_explained": "tf" not in out or bool(tf["explained"]["ok"]),  # only program binaries
                      "parts": all(p in out for p in a.parts),
                      "result": all(p in out.get("result", {}) for p in a.parts)}
    out["ok"] = all(out["verdict"].values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("n52 target ref", "PASS" if out["ok"] else "FAIL", out["verdict"], flush=True)
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
