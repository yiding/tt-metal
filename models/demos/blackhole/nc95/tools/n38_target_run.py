# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 first run of the whole target configuration (coordinator 12-25): K128 x 14 cached layers with streamed prefill,
the N54 paged pool of 524,288 rows shared by up to 4 packed lanes, N52 resident recordings (192 MB), N53's mask table,
chunked prefill as the server runs it (one 8192-row chunk, then one decode step of the live lanes), sampled replies
(T 1.0, top_p 1.0, min_p 0.005, a fixed seed per lane).

The model side is the server's own (tools/nc95_vllm.NC95DeviceBackend: prefill_chunk / prefill / spec_step /
swap_lanes / release), opened as NC95ForCausalLM.initialize_vllm_model opens it (shared_pool_plan, the resident-table
check). This tool is the scheduler: prompts (tools/n38_target_prompts: a real document + a question per lane, chat
template) arrive one at a time; a prompt loads while the live lanes decode; the next arrives `--gap-steps` decode
steps after the previous one is in; each reply runs until EOS or --max-new (never past the end token: a lane that ends
early lowers the live count, and the log says so); finished lanes are packed (lanes 0..n-1, as the adapter does).

Logged:
  per decode step: live count, wall ms, emitted per lane, steps since the last chunk (None before the first), whether a
    prompt is loading, and the deltas of the cache counters (hits / misses / admissions / upload ms of the policy, CPU
    miss calls / pairs / ms, the segmented replay's enqueue / read / routed / write ms, stream uploads), captures;
  per chunk: lane, rows, wall s, final or not, the deltas above (stream uploads and their host ms), DRAM free /
    largest block after it, the eviction log entry, the load;
  the load at each phase (a chunk, a change of the live count, every 32 steps);
  the replies as text (special tokens kept) with their stop reason.
The summary (`summary`) has step-ms medians / p90 per live count (in-load steps apart), hits per step for steps 1-16
after a prompt's last chunk, chunk s against depth, and the longest gap between two tokens of a decoding lane while a
prompt loads with its split (chunk, its stream upload host time, the decode step, the rest).

--prefill-only: the prompts' chunks only (no decode; the cache-off arm for the streaming share of the chunk time); at
most one prompt per lane (refused otherwise: nothing is released). --lanes 1 opens the server's one-sequence shape
(no shared pool); --no-grammar leaves out the mask table, --no-fit-check the resident-table open check.
--lanes 2: the same on N54 S2 (two lanes, unpacked).

Exit 0 pass (no exception, 0 dropped misses, no residency mismatch / failed capture / eviction, no capture after the
open), 3 fail.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback

from models.demos.blackhole.nc95.tools.common import EOS, decode, load_avg

POOL = 524_288
GAP_STEPS = 32
LOAD_EVERY = 32
SPLIT_FIELDS = ("pre", "cuts", "enqueue", "tail", "between", "post", "total", "cut_read", "cut_kernel", "cut_host")
AFTER = 16  # steps after a prompt's last chunk reported one by one


def _ns(x):
    return int(x or 0)


def counters(m, be) -> dict:
    """the cumulative counters the deltas are taken from (zeros where a part is off)"""
    from models.demos.blackhole.nc95.tt import residency as RS

    out = {}
    cp = getattr(m, "cache_path", None)
    if cp is not None:
        mg = cp.manager
        if mg is not None:
            t = mg.policy.total
            out.update(hits=t.hits, misses=t.misses, admissions=t.admissions, evictions=t.evictions,
                       upload_ms=float(t.upload_ms), dropped=mg.dropped_misses, passes=mg.passes)
        out.update(cpu_calls=cp.cpu_calls, cpu_pairs=cp.cpu_pairs, cpu_ms=_ns(cp.cpu_ns) / 1e6)
        c = cp.replayer.counters
        out.update(cuts=c.cuts, enqueue_ms=c.enqueue_ns / 1e6, read_ms=c.read_ns / 1e6, routed_ms=c.routed_ns / 1e6,
                   write_ms=c.write_ns / 1e6)
        sm = cp.streamer
        if sm is not None:
            out.update(stream_uploads=sm.uploads, stream_host_ms=sm.upload_host_ns / 1e6)
    st = RS.state(m).stats
    out.update(captures=st.get("captures", 0), mismatch=st.get("mismatch", 0))
    return out


def delta(a: dict, b: dict) -> dict:
    return {k: round(b[k] - a.get(k, 0), 4) for k in b}


def view(mesh) -> dict:
    from models.demos.blackhole.nc95.tt import runtime as R

    dv = R.dram_view(mesh)
    return {"free_gb": round(dv["free_gb"], 4), "largest_gb": round(dv["largest_free_gb"], 4)}


def open_settings(a, environ=None) -> dict:
    """The settings this tool's open runs with, in the fields test_n38_launch_parity compares with the launcher's
    (nc95_vllm_serve.sh env): queues, pinned limit, trace region, L1 ring, residency, mode, pool, prefix cache, CPU
    threads. The pinned limit is the launcher's rule (nc95_vllm_core.cache_launch) unless the environment sets it."""
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt import stream as ST

    env = dict(os.environ if environ is None else environ)
    c = core.cache_launch(env)
    if c["pinned"] is not None:
        env[ST.PINNED_ENV] = str(c["pinned"])
    return {"cqs": c["cqs"], "pinned": ST.pinned_limit_bytes(env), "trace_mb": int(a.trace_mb),
            "l1": R.mesh_open_l1_params(env), "resident": env.get("NC95_TRACE_RESIDENT", "0") == "1",
            "rt_width": env.get("NC95_DSA_RT_WIDTH"), "expert_cache": env.get("NC95_EXPERT_CACHE"),
            "kv_paged": env.get("NC95_KV_PAGED", "0") == "1", "pool": int(a.pool), "lanes": int(a.lanes),
            "prefix_cache": "0", "cpu_threads": env.get("NC95_EXPERT_CACHE_CPU_THREADS")}


def open_target(a):
    """mesh + NC95Device + NC95DeviceBackend as the server opens them at --max-num-seqs a.lanes with the pool fixed at
    a.pool rows (NC95_KV_POOL_TOKENS) and the longest --max-model-len it serves. Returns (mesh, m, be, info)."""
    from models.demos.blackhole.nc95.tools import nc95_vllm as V
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import runtime as R

    from models.demos.blackhole.nc95.tt import stream as ST

    t0 = time.time()
    pinned = core.cache_launch()["pinned"]  # the launcher's rule (an explicit value wins); before the mesh opens
    if pinned is not None:
        os.environ[ST.PINNED_ENV] = str(pinned)
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    if a.lanes == 1:  # one lane (the cache-off chunk arm): the server's --max-num-seqs 1 shape, no shared pool
        mml = core.MAX_CTX - core.HEADROOM
        plan = {"lane_rows": core.max_ctx_for(mml, 1), "blocks": None}
    else:
        mml = core.default_max_model_len(a.pool, a.lanes, a.depth)
        plan = core.shared_pool_plan(mml, a.lanes, a.depth, None, a.pool)
    t1 = time.time()
    m = M.NC95Device(mesh, max_ctx=plan["lane_rows"], lanes=a.lanes, load_mtp=True, paged_shared_blocks=plan["blocks"])
    t2 = time.time()
    be = V.NC95DeviceBackend(m, a.lanes, a.depth, True, grammar=a.grammar)
    # the server's chunked-prefill open check (table resident through every chunk); off: a prefill may evict the
    # table (one release + upload per chunk, logged per chunk in `evict`)
    fit = V.require_resident_prefill_fit(m, be.seg) if a.fit_check else None
    info = {"mesh_s": round(t1 - t0, 2), "model_s": round(t2 - t1, 2), "backend_s": round(time.time() - t2, 2),
            "max_model_len": mml, "plan": plan, "seg": be.seg, "packed": bool(getattr(be, "packed", False)),
            "resident_fit_mb": fit, "load": load_avg()}
    sv = be.serving or {}
    info["serving"] = {k: sv.get(k) for k in ("open_s", "decode_s", "forms_s", "dsa_s", "programs", "record_s",
                                              "record_trace_mb", "table_kept", "dram_free_gb", "dram_largest_free_gb")}
    cp = getattr(m, "cache_path", None)
    info["cache"] = None if cp is None else {"slots": cp.config.slots, "cached": list(cp.config.cached),
                                             "stream": cp.streamer is not None}
    info["view"] = view(mesh)
    return mesh, m, be, info


def close_target(mesh, m, be):
    from models.demos.blackhole.nc95.tt import runtime as R

    try:
        be.close()
    finally:
        R.close_mesh(mesh)


class StepClock:
    """--cut-trace (coordinator 12-25, T1's ~14.5 ms "rest" at 4 streams): one host timeline per decode step, on
    perf_counter_ns (the replayer's clock). The replayer's per-cut records (``SegmentReplayer.cut_trace``,
    segments.CUT_TRACE_FIELDS) plus the decoders' pass calls, timed by instance wrappers that change nothing: each
    ``_exec`` (enter: the pass's first segment goes in; return: its last segment is enqueued) and each ``ctl.read``
    (return: the pass's device work and the final readback are done). Split per step (ms):
      pre       step start -> the first pass's _exec (host: params, inputs, drafts)
      cuts      the first _exec -> the last cut's write returned (device to the last cut, the cuts' host work inside:
                cut_read / cut_kernel / cut_host = the records' read, CPU kernel, and the rest of each cut)
      enqueue   the last cut's write -> that _exec returned (the segments after the last cut enqueued)
      tail      that _exec returned -> its ctl.read returned (the device after the last cut + the readback)
      between   further passes (host between a read and the next _exec, their exec and read; the non-fused paths)
      post      the last read returned -> the step's end (host accept, the backend's bookkeeping)"""

    def __init__(self, m, be):
        cp = getattr(m, "cache_path", None)
        self.replayer = None if cp is None else cp.replayer
        if self.replayer is not None:
            self.replayer.cut_trace = []
        self.events = []
        self.wrapped = 0
        decs = list(getattr(be, "one", None) or []) + [getattr(be, "multi", None)]
        multis = getattr(be, "_multis", None)
        decs += list(multis()) if callable(multis) else []
        seen = set()
        for d in decs:
            if d is None or id(d) in seen or getattr(d, "ctl", None) is None:
                continue
            seen.add(id(d))
            self._wrap(d)

    def _wrap(self, d):
        ev, clock = self.events, time.perf_counter_ns
        exec_, read = d._exec, d.ctl.read

        def _exec(key, fn):
            ev.append(("exec_enter", clock(), str(key[0]) if isinstance(key, tuple) else str(key)))
            try:
                return exec_(key, fn)
            finally:
                ev.append(("exec_return", clock(), None))

        def _read(*a, **k):
            try:
                return read(*a, **k)
            finally:
                ev.append(("read_return", clock(), None))

        d._exec, d.ctl.read = _exec, _read
        self.wrapped += 1

    def begin(self):
        self.events.clear()
        if self.replayer is not None:
            self.replayer.cut_trace = []
        self.t0 = time.perf_counter_ns()

    def end(self) -> dict | None:
        """this step's split (ms) and its cut records (relative µs); None before any pass ran"""
        t1 = time.perf_counter_ns()
        ev = list(self.events)
        cuts = list(self.replayer.cut_trace) if self.replayer is not None else []
        enters = [e for e in ev if e[0] == "exec_enter"]
        if not enters:
            return None
        from models.demos.blackhole.nc95.tt import segments as SG

        F = {f: i for i, f in enumerate(SG.CUT_TRACE_FIELDS)}
        e0 = enters[0][1]
        first_ret = next((e[1] for e in ev if e[0] == "exec_return"), e0)
        first_read = next((e[1] for e in ev if e[0] == "read_return" and e[1] >= first_ret), first_ret)
        last_read = max([e[1] for e in ev if e[0] == "read_return"] or [first_read])
        last_cut = cuts[-1][F["write_done"]] if cuts and cuts[-1][F["write_done"]] else e0
        ms = lambda a, b: round(max(0, b - a) / 1e6, 4)  # noqa: E731
        span = lambda c, a, b: (c[F[b]] - c[F[a]]) if c[F[a]] and c[F[b]] else 0  # noqa: E731
        out = {"pre": ms(self.t0, e0), "cuts": ms(e0, last_cut), "enqueue": ms(last_cut, first_ret),
               "tail": ms(first_ret, first_read), "between": ms(first_read, last_read), "post": ms(last_read, t1),
               "total": ms(self.t0, t1), "passes": [e[2] for e in enters], "n_cuts": len(cuts),
               "cut_read": round(sum(span(c, "read_issued", "read_done") for c in cuts) / 1e6, 4),
               "cut_kernel": round(sum(span(c, "kernel_start", "kernel_end") for c in cuts) / 1e6, 4),
               "cut_host": round(sum(span(c, "read_done", "write_done") - span(c, "kernel_start", "kernel_end")
                                     for c in cuts) / 1e6, 4),
               "records": [[int(v) if j < 2 or j == F["pairs"] else (round((int(v) - self.t0) / 1e3, 1) if v else 0)
                            for j, v in enumerate(c)] for c in cuts]}
        return out


class Run:
    def __init__(self, a, m, be, prompts):
        from models.demos.blackhole.nc95.tt.sampling import SamplingParams

        self.a, self.m, self.be = a, m, be
        self.queue = list(prompts)
        self.params = {p["id"]: SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005, seed=a.seed + 101 * i)
                       for i, p in enumerate(prompts)}
        self.lanes = [None] * a.lanes  # lane -> seq
        self.loading = None  # (lane, seq, next stop)
        self.steps, self.chunks, self.loads, self.done = [], [], [], []
        self.since_arrival = None  # decode steps since the last prompt finished loading
        self.since_chunk = None
        self.t0 = time.time()
        self.c = counters(m, be)
        self.n_last = 0
        self.clock = StepClock(m, be) if getattr(a, "cut_trace", False) else None

    def _load(self, what):
        self.loads.append({"t_s": round(time.time() - self.t0, 2), "what": what, "load": load_avg()})

    def live(self):
        return [l for l, s in enumerate(self.lanes) if s is not None and not s.get("end")]

    def _free_lane(self):
        busy = {l for l, s in enumerate(self.lanes) if s is not None}
        if self.loading is not None:
            busy.add(self.loading[0])
        return min(l for l in range(self.a.lanes) if l not in busy)

    def _arrive(self):
        p = self.queue.pop(0)
        lane = self._free_lane()
        seq = {"id": p["id"], "lane": lane, "P": len(p["tokens"]), "tokens": p["tokens"], "gen": [], "raw": [],
               "verify": None, "drafts": None, "t_tok": [], "params": self.params[p["id"]], "arrived_s":
               round(time.time() - self.t0, 2)}
        self.loading = [lane, seq, min(self.be.seg, seq["P"]), 0]  # lane, seq, this chunk's end, its start
        self._load(f"arrive {p['id']} lane {lane}")

    def _chunk(self):
        lane, seq, stop, start = self.loading
        P, seg = seq["P"], self.be.seg
        ev = getattr(self.m, "evict_log", None)
        ne = len(ev) if ev is not None else 0
        tb = time.time()
        if stop < P:
            self.be.prefill_chunk(lane, seq["tokens"], stop)
            final = False
        else:
            t0, _, nxt = self.be.prefill(lane, seq["tokens"], seq["params"], True, False)
            seq["gen"], seq["raw"], seq["drafts"] = [int(t0)], [int(t0)], nxt
            seq["t_tok"].append(time.time())
            seq["loaded_s"] = round(time.time() - self.t0, 2)
            final = True
        s = time.time() - tb
        c = counters(self.m, self.be)
        rec = {"id": seq["id"], "lane": lane, "rows": [start, min(stop, P)], "s": round(s, 3), "final": final,
               "t_end": time.time(), "d": delta(self.c, c), "view": view(self.m.mesh),
               "evict": ev[ne:] if ev is not None and len(ev) > ne else None,  # this chunk's table releases / uploads
               "load": load_avg()}
        self.c = c
        self.chunks.append(rec)
        print("n38 target chunk", json.dumps({k: v for k, v in rec.items() if k != "t_end"}), flush=True)
        self.since_chunk = 0
        if final:
            self.lanes[lane] = seq
            self.loading = None
            self.since_arrival = 0
            seq["prefill_s"] = round(sum(x["s"] for x in self.chunks if x["id"] == seq["id"]), 3)
            self._pack()
        else:
            self.loading[2:] = [min(stop + seg, P), stop]

    def _done(self, seq):
        return len(seq["gen"]) >= self.a.max_new or (seq["gen"] and seq["gen"][-1] == EOS)

    def _emit(self, seq, toks, p):
        seq["raw"].extend(int(t) for t in toks)
        seq["verify"] = (p, len(toks) - 1)
        now = time.time()
        for t in toks:
            if self._done(seq):
                break
            seq["gen"].append(int(t))
            seq["t_tok"].append(now)

    def _step(self):
        act = self.live()
        req = {}
        for l in act:
            s = self.lanes[l]
            req[l] = (s["gen"][-1], s["drafts"], s["P"] + len(s["gen"]) - 1, s["params"])
        ts = time.time()
        if self.clock is not None:
            self.clock.begin()
        res = self.be.spec_step(req)
        ms = 1e3 * (time.time() - ts)
        split = self.clock.end() if self.clock is not None else None
        em = {}
        for l, (e, nd) in res.items():
            s = self.lanes[l]
            s["drafts"] = nd
            n0 = len(s["gen"])
            self._emit(s, e, req[l][2])
            em[l] = len(s["gen"]) - n0
        c = counters(self.m, self.be)
        if self.since_chunk is not None:
            self.since_chunk += 1
        rec = {"i": len(self.steps), "t_s": round(ts - self.t0, 3), "t_end": time.time(), "n": len(act), "lanes": act,
               "ids": [self.lanes[l]["id"] for l in act], "pos": [req[l][2] for l in act],
               "ms": round(ms, 3), "emitted": [em[l] for l in act], "after_chunk": self.since_chunk,
               "loading": self.loading is not None, "d": delta(self.c, c)}
        if split is not None:
            rec["split"] = split
        self.c = c
        self.steps.append(rec)
        if self.since_arrival is not None:
            self.since_arrival += 1
        if len(act) != self.n_last or len(self.steps) % LOAD_EVERY == 0:
            self._load(f"step {rec['i']} live {len(act)}")
            self.n_last = len(act)

    def _retire(self):
        for l, s in enumerate(self.lanes):
            if s is not None and self._done(s):
                s["end"] = "eos" if s["gen"][-1] == EOS else "max_new"
                s["ended_s"] = round(time.time() - self.t0, 2)
                self.be.release(l, emitted=s["gen"], raw=s["raw"], verify=s["verify"])
                self.done.append(s)
                self.lanes[l] = None
                self._load(f"end {s['id']} lane {l} ({s['end']}, {len(s['gen'])} tokens)")
        self._pack()

    def _pack(self):
        """packed lanes (the adapter's rule): the n live lanes on 0..n-1, each hole below n taking the highest live
        lane above; a hole holding the prompt under way trades with it (swap_lanes moves a loading prompt too)"""
        if not getattr(self.be, "packed", False):
            return
        act = self.live()
        n = len(act)
        holes = [h for h in range(n) if h not in act]
        outs = sorted((o for o in act if o >= n), reverse=True)
        for h, o in zip(holes, outs):
            self.be.swap_lanes(h, o)
            self.lanes[h], self.lanes[o] = self.lanes[o], self.lanes[h]
            self.lanes[h]["lane"] = h
            if self.loading is not None and self.loading[0] == h:
                self.loading[0] = o
                self.loading[1]["lane"] = o

    def run(self):
        while self.queue or self.loading is not None or self.live():
            if (self.loading is None and self.queue and len(self.live()) < self.a.lanes
                    and (not self.live() or self.a.prefill_only or (self.since_arrival or 0) >= self.a.gap_steps)):
                self._arrive()
            if self.loading is not None:
                self._chunk()
            if self.live() and not self.a.prefill_only:
                self._step()
                self._retire()
            elif self.a.prefill_only and self.loading is None and not self.queue:
                break
        if self.a.prefill_only:
            for l, s in enumerate(self.lanes):
                if s is not None:
                    s["end"] = "prefill_only"
                    self.be.release(l, emitted=s["gen"], raw=s["raw"], verify=None)
                    self.done.append(s)
                    self.lanes[l] = None


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summarize(run: Run) -> dict:
    steps, chunks = run.steps, run.chunks
    by_n = {}
    for s in steps:
        key = f"{s['n']}{'_load' if s['loading'] else ''}"
        by_n.setdefault(key, []).append(s)
    per_n = {}
    for k, ss in sorted(by_n.items()):
        ms = [s["ms"] for s in ss]
        hits = sum(s["d"].get("hits", 0) for s in ss)
        miss = sum(s["d"].get("misses", 0) for s in ss)
        per_n[k] = {"steps": len(ss), "ms_median": round(statistics.median(ms), 3), "ms_p90": round(_pct(ms, 0.9), 3),
                    "tok_per_step": round(sum(sum(s["emitted"]) for s in ss) / len(ss), 3),
                    "hit_rate": round(hits / max(1, hits + miss), 4),
                    "cpu_pairs_per_step": round(sum(s["d"].get("cpu_pairs", 0) for s in ss) / len(ss), 2),
                    "cpu_ms_per_step": round(sum(s["d"].get("cpu_ms", 0) for s in ss) / len(ss), 3),
                    "read_ms_per_step": round(sum(s["d"].get("read_ms", 0) for s in ss) / len(ss), 3)}
        sp = [s["split"] for s in ss if s.get("split")]
        if sp:  # --cut-trace: the step's split, medians (ms)
            per_n[k]["split_median"] = {f: round(statistics.median(x[f] for x in sp), 3) for f in SPLIT_FIELDS}
    # hits per step for steps 1..AFTER after each prompt's last chunk
    after = {}
    finals = [i for i, c in enumerate(chunks) if c["final"]]
    for fi in finals:
        c = chunks[fi]
        nxt = [s for s in steps if s["t_s"] + run.t0 >= c["t_end"] - 1e-6][:AFTER]
        after[c["id"]] = [{"k": j + 1, "n": s["n"], "hits": s["d"].get("hits"), "misses": s["d"].get("misses"),
                           "ms": s["ms"], "loading": s["loading"]} for j, s in enumerate(nxt)]
    # the longest gap between two tokens of a decoding lane while a prompt loads (one chunk + one step apart)
    gaps = []
    for s in run.done + [x for x in run.lanes if x is not None]:
        tt = s["t_tok"]
        for j in range(1, len(tt)):
            ch = [c for c in chunks if tt[j - 1] < c["t_end"] <= tt[j] and c["id"] != s["id"]]
            if not ch:
                continue
            st = [x for x in steps if tt[j - 1] < x["t_end"] <= tt[j] + 1e-6]
            gap = 1e3 * (tt[j] - tt[j - 1])
            cms = 1e3 * sum(c["s"] for c in ch)
            sms = sum(x["ms"] for x in st)
            gaps.append({"id": s["id"], "gap_ms": round(gap, 2), "chunk_ms": round(cms, 2),
                         "chunk_stream_host_ms": round(sum(c["d"].get("stream_host_ms", 0) for c in ch), 2),
                         "chunk_uploads": sum(c["d"].get("stream_uploads", 0) for c in ch),
                         "step_ms": round(sms, 2), "step_upload_ms": round(sum(x["d"].get("upload_ms", 0) for x in st), 2),
                         "rest_ms": round(gap - cms - sms, 2), "chunk": [c["rows"] for c in ch]})
    gaps.sort(key=lambda g: -g["gap_ms"])
    ch = [{"id": c["id"], "depth": c["rows"][1], "rows": c["rows"][1] - c["rows"][0], "s": c["s"],
           "stream_uploads": c["d"].get("stream_uploads"), "stream_host_ms": c["d"].get("stream_host_ms"),
           "largest_gb": c["view"]["largest_gb"], "load": c["load"]} for c in chunks]
    return {"per_live": per_n, "after_last_chunk": after, "gaps_top": gaps[:8], "gaps_n": len(gaps), "chunks": ch,
            "prefill_s": {s["id"]: s.get("prefill_s") for s in run.done},
            "replies": {s["id"]: {"tokens": len(s["gen"]), "end": s.get("end")} for s in run.done}}


def verdict(out) -> dict:
    tot = out.get("totals") or {}
    return {"ran": out.get("error") is None, "no_dropped": tot.get("dropped", 0) == 0,
            "no_mismatch": tot.get("mismatch", 0) == 0,
            "no_capture_after_open": tot.get("captures", 0) == 0,
            "no_eviction": (out.get("residency") or {}).get("evicted", 0) == 0,
            "no_capture_failed": (out.get("residency") or {}).get("capture_failed", 0) == 0}


def write_replies(out: dict, path: str) -> bool:
    """the replies' text from the ids in `out`; the card venv has no tokenizer (mistral_common), so a failed decode
    writes the ids and says how to decode later (`--replies-from <json>` under the vLLM venv); never raises"""
    try:
        text = {k: decode(r["ids"]) for k, r in out["replies"].items()}
        ok = True
    except Exception as e:  # noqa: BLE001
        print(f"n38 target: replies not decoded ({type(e).__name__}: {e}); ids are in the json: decode with "
              f"--replies-from <json> under a python that has mistral_common", flush=True)
        text = {k: "ids " + " ".join(map(str, r["ids"])) for k, r in out["replies"].items()}
        ok = False
    try:
        with open(path, "w") as f:
            for k, r in out["replies"].items():
                f.write(f"===== {k} lane {r.get('lane')} end {r.get('end')} tokens {r.get('tokens')}\n{text[k]}\n\n")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return False
    return ok


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--replies-from"]:  # host step: the replies' text from a run's json (needs mistral_common)
        if len(argv) not in (2, 3):
            raise SystemExit("usage: n38_target_run.py --replies-from RUN.json [OUT.txt]")
        out = json.load(open(argv[1]))
        return 0 if write_replies(out, argv[2] if len(argv) == 3 else os.path.splitext(argv[1])[0] + ".replies.txt") else 1
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="tools/n38_target_prompts output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--replies", help="the replies as text (default: --out with .replies.txt)")
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--pool", type=int, default=POOL)
    ap.add_argument("--trace-mb", type=int, default=192)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--gap-steps", type=int, default=GAP_STEPS, help="decode steps between a prompt in and the next")
    ap.add_argument("--seed", type=int, default=1225)
    ap.add_argument("--ids", nargs="*", help="a subset of the prompts, in this order")
    ap.add_argument("--prefill-only", action="store_true")
    ap.add_argument("--cut-trace", action="store_true",
                    help="per step: the replayer's cut records + the passes' exec / readback times (StepClock)")
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=True, help="N53's mask table (8 MB)")
    ap.add_argument("--fit-check", action=argparse.BooleanOptionalAction, default=True,
                    help="the server's resident-table check at open (require_resident_prefill_fit)")
    a = ap.parse_args(argv)
    prompts = json.load(open(a.prompts))
    if a.ids:
        by = {p["id"]: p for p in prompts}
        prompts = [by[i] for i in a.ids]
    if a.prefill_only and len(prompts) > a.lanes:
        # nothing is released in this mode (no reply ends), so a prompt beyond the lanes could never arrive
        ap.error(f"--prefill-only loads every prompt on its own lane: {len(prompts)} prompts > {a.lanes} lanes")
    out = {"args": vars(a), "load_start": load_avg(), "env": {k: v for k, v in os.environ.items() if k.startswith("NC95")},
           "prompts": [{k: p[k] for k in p if k != "tokens"} | {"P": len(p["tokens"])} for p in prompts], "error": None}
    t0 = time.time()
    mesh = m = be = None
    run = None
    try:
        out["settings"] = open_settings(a)
        mesh, m, be, info = open_target(a)
        out["open"] = info
        out["open_total_s"] = round(time.time() - t0, 2)
        print("n38 target open", json.dumps(info, default=str), flush=True)
        c0 = counters(m, be)
        run = Run(a, m, be, prompts)
        run.c = c0
        run.run()
        out["totals"] = delta(c0, counters(m, be))
        from models.demos.blackhole.nc95.tt import residency as RS

        out["residency"] = dict(RS.state(m).stats)
        cp = getattr(m, "cache_path", None)
        out["cache_summary"] = None if cp is None else cp.summary()
        out["pool"] = be.pool_stats()
        out["backend_stats"] = {k: v for k, v in be.stats.items() if not k.endswith("_events")}
        out["swap_events"] = be.stats.get("swap_events")
        out["idle_release_events"] = be.stats.get("idle_release_events")
    except Exception as e:  # noqa: BLE001 (recorded; the verdict fails)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        if run is not None:
            out["steps"] = [{k: v for k, v in s.items() if k != "t_end"} for s in run.steps]
            out["chunks"] = [{k: v for k, v in c.items() if k != "t_end"} for c in run.chunks]
            out["loads"] = run.loads
            try:
                out["summary"] = summarize(run)
            except Exception as e:  # noqa: BLE001
                out["summary_error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            seqs = run.done + [s for s in run.lanes if s is not None]
            out["replies"] = {s["id"]: {"end": s.get("end"), "tokens": len(s["gen"]), "arrived_s": s.get("arrived_s"),
                                        "loaded_s": s.get("loaded_s"), "ended_s": s.get("ended_s"), "lane": s["lane"],
                                        "ids": list(s["gen"])} for s in seqs}
        out["load_end"] = load_avg()
        out["wall_s"] = round(time.time() - t0, 1)
        if mesh is not None:
            try:
                close_target(mesh, m, be)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    out["verdict"] = verdict(out)
    out["ok"] = all(out["verdict"].values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)  # first: nothing after this can cost the run's numbers
    print("n38 target", "PASS" if out["ok"] else "FAIL", out["verdict"], json.dumps(out.get("summary", {}).get("per_live")),
          flush=True)
    if out.get("replies"):
        write_replies(out, a.replies or os.path.splitext(a.out)[0] + ".replies.txt")
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
