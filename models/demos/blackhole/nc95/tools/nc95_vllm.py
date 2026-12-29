# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 under vLLM (N35): the TT model class the plugin loads (vllm_bundle/nemochonk) and its device backend.

    NC95ForCausalLM.initialize_vllm_model(hf_config, mesh, max_batch_size, max_seq_len)
        NC95Device(mesh, max_ctx, lanes, load_mtp) + one state per lane + the decoders (per lane: SpecDecoder and the
        plain Decoder; 2 lanes: the LaneSpecDecoder), then tt/serving.open_serving (every program warmed at the prefill
        segment the model's rule picks, NC95Device.prefill_seg; program-cache misses forbidden for the server's life).

The host-side logic (commit queue, lanes, sampling rows, stops) is tools/nc95_vllm_core.py; launch with
tools/nc95_vllm_serve.sh.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import time
from typing import Any

import ttnn

from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tools import nc95_vllm_vision
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt.image_ids import ImageRows, ImageRowsError

logger = core.logger
COUNTERS_LOG = os.environ.get("NC95_COUNTERS_LOG", "0") == "1"  # N38 soak: counters after every request

# qwen38 contracts.FABRIC_CONFIG at TP2 (tt/runtime.open_mesh applies it); written out so that importing this class
# (the plugin reads the capabilities at config time) does not import contracts before set_tp
FABRIC_CONFIG = {
    "config": ttnn.FabricConfig.FABRIC_1D,
    "reliability_mode": ttnn.FabricReliabilityMode.STRICT_INIT,
    "fabric_tensix_config": ttnn.FabricTensixConfig.DISABLED,
}


@contextlib.contextmanager
def host_logits():
    """Capture the fp32 head logits the model's host fallback samples from (NC95Device.sample_first, Decoder kind
    "h"): yields a list that receives each logits vector; the fallback's own draw is skipped (vLLM samples)."""
    from models.demos.blackhole.nc95.tt import sampling as SM

    got = []
    real = SM.host_sample

    def capture(logits, p, pos):
        got.append(logits.detach().float().reshape(-1).clone())
        return int(logits.argmax())

    SM.host_sample = capture
    try:
        yield got
    finally:
        SM.host_sample = real


PREFIX_CACHE_ENV = "NC95_VLLM_PREFIX_CACHE"  # 1 (default) / 0 / strict
PREFIX_BUDGET_ENV = "NC95_VLLM_PREFIX_BUDGET_GB"  # host store budget (default tt/prefix_store.DEFAULT_BUDGET)


def prefix_cache_mode(env=None) -> str:
    """NC95_VLLM_PREFIX_CACHE: "on" (1, default: N34's own / restore / spilled reuse), "strict" (grid points with a
    matching drafter row only: every prefill bitwise to cold) or "off" (0: every prefill cold, the stage 4 path)"""
    env = os.environ if env is None else env
    v = str(env.get(PREFIX_CACHE_ENV, "1")).strip().lower()
    modes = {"1": "on", "on": "on", "0": "off", "off": "off", "strict": "strict"}
    if v not in modes:
        raise core.NC95VLLMError(f"{PREFIX_CACHE_ENV}={v!r}: use 1, 0 or strict")
    if modes[v] != "off":
        from models.demos.blackhole.nc95.tt import serving

        if not serving.CONTINUE:
            raise core.NC95VLLMError(f"{PREFIX_CACHE_ENV}={v}: needs the continuation warm (NC95_PREFILL_CONTINUE=1)")
    return modes[v]


def make_cache(ops, lanes, seg, mode, cls=None, env=None):
    """the PrefixCache over `ops` for a prefix_cache_mode() mode"""
    env = os.environ if env is None else env
    if cls is None:
        from models.demos.blackhole.nc95.tt.prefix_cache import PrefixCache as cls
    kw = {}
    if env.get(PREFIX_BUDGET_ENV):
        kw["budget"] = int(float(env[PREFIX_BUDGET_ENV]) * (1 << 30))
    return cls(ops, lanes, seg, strict_cold=mode == "strict", **kw)


def refuse_short_cache_continuations(m, st) -> None:
    """N35: a prefix cache continues states from any position. With a DSA key cache shorter than topk (max_ctx below
    2048) and NC95_DSA_PREFILL_SELECT >= 2, those passes take the dense continuation path, which the serving open does
    not warm (tt/serving.dense_cont_passes is empty), so the first continuation would miss. Not a served size: refused
    at open."""
    from models.demos.blackhole.nc95.tt import serving as SV

    bi, layer = SV._dsa_layer(m)
    if not SV.CONTINUE or layer is None or SV.PREFILL_SELECT < 2:
        return
    smax = layer.smax(st["layers"][bi])
    if smax < layer.topk:
        raise ValueError(f"nc95: the prefix cache needs --max-model-len >= {layer.topk} (the DSA key cache holds {smax} "
                         f"rows < topk {layer.topk}: continuations there take a path the serving open does not warm). "
                         "Raise --max-model-len or set NC95_VLLM_PREFIX_CACHE=0")


class NC95DeviceBackend:
    """The device side of NC95VLLMAdapter (tools/nc95_vllm_core.py) on one NC95Device."""

    def __init__(self, m: Any, lanes: int, depth: int, spec: bool, seg: int | None = None, open_serving: bool = True,
                 grammar: bool = False):
        from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
        from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder
        from models.demos.blackhole.nc95.tt.sampling import SamplingParams

        self.m, self.lanes, self.k, self.spec, self.seg = m, lanes, depth, spec, seg
        self.loading: dict = {}  # N54 S3a: lane -> the prompt under way on it (chunked prefill) with its copy-log marks
        # top_p < 1: the host fallback kind ("h"), whose logits host_logits() captures
        self.logits_params = SamplingParams(temperature=1.0, top_p=0.5, seed=0)
        self.grammar = bool(grammar)  # N53: the device mask table (8 MB per card), only when the capability is declared
        if self.grammar and spec:  # before the states: the first paged state allocates N54's pool, whose sizing must
            m.open_masks()  # find the table already placed (the recordings live in the trace region, reserved at mesh open)
        self.states = [m.new_state(mtp=spec) for _ in range(lanes)]
        # N45b: with two lanes, the lanes decoder and each lane's B=1 decoder share one lane-major draft-law store, so
        # a request's draft laws survive a switch between them (tt/lanes.LaneDriver's rule, NC95_SHARED_LAWS=0: off)
        self.laws = None
        if spec and lanes > 1:
            from models.demos.blackhole.nc95.tt import lanes as LN

            if LN.SHARED_LAWS:
                from models.demos.blackhole.nc95.tt.fused.samp_ctl import SharedLaws

                self.laws = SharedLaws(m.mesh, m.d.vocab, m.tp, lanes, depth)
        # one B=1 decoder per lane (its start() runs the lane's first drafts; packed, only lane 0's steps)
        self.one = ([SpecDecoder(m, st, depth=depth, laws=self.laws, lane=i) for i, st in enumerate(self.states)]
                    if spec else None)
        self.multi = LaneSpecDecoder(m, self.states, depth=depth, laws=self.laws) if spec and lanes > 1 else None
        # N54 S3b packed lanes (3-4): one lanes decoder per live count n on lanes 0..n-1 (multi_n[lanes] is self.multi)
        self.packed = lanes > core.FLAT_MAX_LANES
        self.multi_n = {}
        if self.multi is not None:
            self.multi_n = {n: LaneSpecDecoder(m, self.states[:n], depth=depth, laws=self.laws)
                            for n in range(2, lanes) if self.packed}
            self.multi_n[lanes] = self.multi
        self.plain = [Decoder(m, st) for st in self.states]
        self.serving = None
        self.cache, self.cache_mode, self.last_prefix = None, prefix_cache_mode(), None
        if self.cache_mode != "off":
            refuse_short_cache_continuations(m, self.states[0])
        if open_serving:
            from models.demos.blackhole.nc95.tt.serving import open_serving as _open

            # N38 soak: every lane's plain decoder gets its host-draw logits tile now, before the open's fit check
            # (open_serving makes plain[0]'s; the others' "h" step otherwise keeps a fresh 16.7 MB output, placed
            # while serving)
            for d in self.plain[1:]:
                if hasattr(d, "host_logits_buf") and getattr(d, "samp", None) is not None:
                    d.host_logits_buf()
            decs = [d for d in ((self.one or [None])[0], *self._multis(), self.plain[0]) if d is not None]
            # rollback: the prefix cache's overshoot rollback program is warmed too (N35)
            # N52 (NC95_TRACE_RESIDENT=1): every live count's sampled step recorded at the open (each lane's B=1
            # decoder, the all-lanes one). Packed (N54 S3b, N52's key plan): lane 0's B=1 decoder step_s + chain_h,
            # the other lanes' chain_h only (their start(); they never step alone), each live count's lanes decoder
            # step_s: 4 + 4 keys at 4 lanes
            if self.packed:
                rec = [self.one[0], *[(d, "chain") for d in self.one[1:]], *self._multis()] if spec else []
            else:
                rec = [d for d in list(self.one or []) + [self.multi] if d is not None]
            self.serving = _open(m, self.states, decs, seg=seg, rollback=self.cache_mode != "off", record=rec,
                                 swaps=self.packed)
        # the prefill segment: the model's rule (NC95Device.prefill_seg: 8192, or NC95_PREFILL_SEG), as the n35_refs references
        self.seg = self.serving["seg"] if self.serving is not None else (seg or m.prefill_seg())
        self.seg_info = getattr(m, "prefill_seg_info", None)
        self.stats = {"spec_b1": 0, "spec_multi": 0, "plain": 0, "prefill": 0, "hand_back": {}, "hand_back_errors": 0,
                      "prefill_retries": 0}
        if self.cache_mode != "off":
            from models.demos.blackhole.nc95.tt.prefix_cache import DeviceOps, PrefixCache

            ops = DeviceOps(m, self.states, self.seg)
            self.cache = make_cache(ops, lanes, self.seg, self.cache_mode, PrefixCache)
            ops.on_change = self._state_changed
        if getattr(m, "paged_shared_blocks", None):  # N54 S2: idle lanes' blocks are reclaimable
            m.kv_idle_release = self._release_idle

    def _multis(self):
        return [self.multi_n[n] for n in sorted(getattr(self, "multi_n", None) or {})]

    def _release_idle(self, lane):
        """the shared pool takes idle `lane`'s blocks: its history to the host (prefix cache) or dropped. The copy
        stalls the stream that needed the blocks (a prefill: its TTFT; a decode step: a pause in a reply): seconds
        logged per event with the phase (coordinator: above ~0.5 s per event during decode, trickle copies come
        first). Run 5b (12-25): the seconds split into the host copies and NC95_PREFIX_VERIFY's row checks (the store's
        timings, as the prefill line's copies): with VERIFY on the total was 2.3-3.7 s at 0.15-0.32 GB/s while the raw
        copy runs at ~2.3 GB/s."""
        T = getattr(getattr(self.cache, "ops", None), "T", None)
        n0 = len(T.timings) if T is not None else 0
        t0 = time.perf_counter()
        rows = 0 if self.cache is None else self.cache.release_idle(lane)
        self._state_changed(lane)
        sec = time.perf_counter() - t0
        tm = T.timings[n0:] if T is not None else []
        ver = sum(float(x[2]) for x in tm if x[0] == "kv_rows_verify")
        cp = sum(float(x[2]) for x in tm if x[0] != "kv_rows_verify")
        self.stats["idle_releases"] = self.stats.get("idle_releases", 0) + 1
        ev = self.stats.setdefault("idle_release_events", [])
        # N38 soak: the pool's reason (paged_pool._reclaim: blocks needed, free before, idle lanes oldest first)
        pool = getattr(getattr(self.m, "_pools", None), "pool", None)
        why = getattr(pool, "last_reclaim", None) or {}
        ev.append({"lane": lane, "rows": rows, "s": round(sec, 3), "copy_s": round(cp, 3), "verify_s": round(ver, 3),
                   "during": self._phase, "why": dict(why)})
        logger.info("nc95 shared KV pool: idle lane %d released for another stream (%d rows to the host) in %.3f s "
                    "during %s (copies %.3f s, verify %.3f s)%s", lane, rows, sec, self._phase, cp, ver,
                    f"; need {why['need']} blocks, {why['free']} free, idle lanes oldest first {why['idle']}"
                    if why else "")
        return rows

    def _state_changed(self, lane):
        """a lane's state was rewritten outside the decoders (cache restore / reset / rollback / prefill): their
        device-side next-step inputs for it are stale, and so is the lane's shared draft-law record (N45b), which is
        dropped through SharedLaws.drop, as tt/lanes.LaneDriver._state_changed does (N34): laws noted for another history must never be kept
        on an identical (drafts, params, position); the other lane's record stays"""
        for d in ((self.one or [None])[lane], self.multi, *self._multis(), self.plain[lane]):
            if getattr(d, "_dev_next", None) is not None:
                d._dev_next = None
        if self.laws is not None:
            self.laws.drop(lane)

    def choose_lane(self, prompt, free, spec):
        return core.choose_lane(self.cache, prompt, free, self.spec,  # the prefill's mtp (below)
                                prefer_empty=bool(getattr(self.m, "paged_shared_blocks", None)))

    def _prefill(self, lane, prompt, spec, params, stop=None, images=None):
        """_prefill_passes; images (tt/image_ids.PromptImages): their rows are made before the cards are touched, from where
        the passes start. If they can't be, nothing ran: a prompt under way keeps its rows as an aborted one does, the
        lane goes idle, and ImageRowsError goes on (never retried cold: the cached prefix isn't at fault)."""
        if images is None:
            return self._prefill_passes(lane, prompt, spec, params, stop)
        with self._image_rows().using(images):
            try:
                return self._prefill_passes(lane, prompt, spec, params, stop, lambda start: images.ready(start, stop))
            except ImageRowsError:
                if lane in self.loading:
                    self.abort_prefill(lane)
                else:
                    self._lane_idle(lane)
                raise

    def _image_rows(self):
        """what NC95Device.embed takes images from"""
        if getattr(self.m, "images", None) is None:
            self.m.images = ImageRows()
        return self.m.images

    def _prefill_passes(self, lane, prompt, spec, params, stop=None, ready=None):
        """the prompt's passes on `lane`: all of them (stop None; the result (t0, g_last)), or (N54 S3a, chunked
        prefill) those ending at or below `stop` (the result None while the prompt is under way). A prompt under way on
        the lane (self.loading) continues; else one starts."""
        ld = self.loading.get(lane)
        if self.cache is None:
            if ld is None:
                self.m.reset_state(self.states[lane])
                self._state_changed(lane)
                self.last_prefix = None
            if ready is not None:
                ready(0)
            # chunks: the drafter rows with the server's MTP (the request's mode is known at the last chunk only)
            mtp = spec if ld is None and stop is None else self.spec
            t0, g_last = self.m.prefill(prompt, self.states[lane], seg=self.seg, mtp=mtp, params=params, stop=stop)
            if t0 is None:
                return None
            self.loading.pop(lane, None)
            return t0, g_last
        # mtp: the server's, not the request's: the drafter rows of every saved point and of the lane stay whole
        T = getattr(self.cache.ops, "T", None)  # N48: this prefill's host <-> device copies, for the prefill log line
        if ld is not None:
            n0, s0 = ld["n0"], ld["s0"]
        else:
            n0 = len(T.timings) if T is not None else 0
            s0 = len(T.shared) if T is not None and hasattr(T, "shared") else 0
        with_ready = {} if ready is None else {"ready": ready}
        try:
            if ld is None:
                r = self.cache.begin(lane, prompt, mtp=self.spec, params=params, stop=stop, **with_ready)
            else:
                if ready is not None:
                    ready(self.cache.partial[lane].pos)
                r = self.cache.advance(lane, stop=stop, params=params)
        except ImageRowsError:
            raise
        except Exception as e:  # noqa: BLE001 (vLLM ends every request on a step exception: contained, retried once)
            d = self.cache.last_decision
            if d is None or d.mode == "cold" or d.start == 0:
                raise  # cold plans are warmed at the open: a cold failure is not retried
            self._retry_cold(lane, prompt, d, e)
            # (a chunk: the cold prompt runs every pass up to this chunk's end, the later chunks continue it)
            r = self.cache.begin(lane, prompt, mtp=self.spec, params=params, cold=True, stop=stop, **with_ready)
        if r is None:
            if ld is None:
                self.loading[lane] = {"n0": n0, "s0": s0}
            return None
        t0, g_last, d = r
        self.loading.pop(lane, None)
        self.last_prefix = self._prefix_record(d, T, (n0, len(T.timings) if T is not None else 0),
                                               (s0, len(T.shared) if T is not None and hasattr(T, "shared") else 0))
        return t0, g_last

    def _retry_cold(self, lane, prompt, d, e):
        """N35: a prefill from a cached prefix (own / lane / host) raised. Logged (start, front, pass forms, mode) and
        counted (the serve gates FAIL on any), the failed pass's tensors released, the lane's history and points
        dropped together with the stored point the pass started from (PrefixCache.drop_failed: a shared prefix would
        pick it again), and the lane's state reset; the caller then prefills the prompt cold. The other lane is not touched."""
        from models.demos.blackhole.nc95.tt.model import release_failed_pass

        P = len(prompt)
        try:
            from models.demos.blackhole.nc95.tt.model import plan_continue

            forms = sorted({p[-1] for p in plan_continue(P, d.start, self.seg, self.m.cache_rows())})
        except Exception:  # noqa: BLE001 (the log line must not fail)
            forms = None
        release_failed_pass(e, getattr(self.m, "masks", None))
        self.stats["prefill_retries"] += 1
        dropped = self.cache.drop_failed(lane, d)  # the lane's points and the stored point that failed
        logger.error("nc95 prefix cache: lane %d prefill from a cached prefix failed (mode %s, start %d, front %d, P %d, "
                     "pass forms %s: %s: %s); prefill retried cold, the lane's points are dropped%s", lane, d.mode,
                     d.start, d.start % 32, P, forms, type(e).__name__, str(e)[:300],
                     " and the failed point" if dropped else "")
        self.cache.ops.reset(lane)
        self._state_changed(lane)

    vision = None  # tools/nc95_vllm_vision.VisionInputs, for the counters
    _phase = "open"  # what the backend runs when the pool takes an idle lane: "prefill" / "decode"

    def prefill_chunk(self, lane, prompt, stop, images=None):
        """N54 S3a: an intermediate chunk of `prompt` (the whole sequence) on `lane`: the passes of its plan ending at
        or below `stop` (none when stop is below the next pass end). The lane's decoders are not touched; a decode of
        the other lanes may run between chunks. N52: one eager section, as prefill."""
        from models.demos.blackhole.nc95.tt import residency as RS

        self._phase = "prefill"
        if lane not in self.loading:
            self._state_changed(lane)  # a new sequence on the lane: no decoder's device inputs continue it
            self.m.kv_busy(self.states[lane])  # N54 S2: never reclaimed while its prompt loads or it decodes
        self.stats["prefill_chunks"] = self.stats.get("prefill_chunks", 0) + 1
        with RS.section(self.m, "prefill_chunk"):
            r = self._prefill(lane, prompt, self.spec, None, stop=stop, images=images)
        if r is not None:
            raise RuntimeError(f"nc95: chunk to {stop} of {len(prompt)} tokens ended the prompt")
        if lane not in self.loading:  # the cache-off path keeps no partial record: mark the lane as loading
            self.loading[lane] = {"n0": 0, "s0": 0}

    def abort_prefill(self, lane):
        """N54 S3a: the prompt under way on `lane` ends unfinished (aborted, or preempted: vLLM recomputes it). The
        rows its passes wrote stay as the lane's own continuation (PrefixCache.abort); the lane goes idle."""
        if self.loading.pop(lane, None) is None:
            return
        rows = 0 if self.cache is None else self.cache.abort(lane)
        self._state_changed(lane)
        self.stats["prefill_aborts"] = self.stats.get("prefill_aborts", 0) + 1
        logger.info("nc95 chunked prefill: lane %d aborted with %d rows written (kept as its own continuation)", lane,
                    rows)
        self._lane_idle(lane)

    def prefill(self, lane, prompt, params, spec, logits, images=None):
        """N52: one eager section (tt/residency.section: allocation-neutral or every trace is released)"""
        from models.demos.blackhole.nc95.tt import residency as RS

        self._phase = "prefill"
        with RS.section(self.m, "prefill", self._freeable(lane)):
            return self._prefill_section(lane, prompt, params, spec, logits, images)

    # -- SP1: several prompts of one vLLM step in lockstep, and the scheduler's question how much a prompt has left
    def can_join(self) -> bool:
        """prompts can run together on this launch: the model can (NC95Device.can_join) and a prefix cache keeps their
        records"""
        return self.cache is not None and self.serving is not None and self.m.can_join()

    def join_candidate(self, lane, prompt):
        """`prompt` as the group rule sees it (tt/prefill_join.Candidate) when prefilled on `lane` now"""
        from models.demos.blackhole.nc95.tt.prefill_join import Candidate

        start = self.cache.decide(lane, prompt, self.spec).start
        return Candidate(prompt, start, self.cache.ops.pass_forms(len(prompt), start))

    def join_fits(self, forms) -> bool:
        from models.demos.blackhole.nc95.tt.prefill_join import round_rows

        return self.m.group_fits(round_rows(forms), self.seg)

    def tokens_left(self, tokens, free):
        """the tokens a prefill of `tokens` on one of the `free` lanes still has to compute, or None without a prefix
        cache. Host only. The point it would start from is held (never evicted) until drop_holds(). tokens: the same
        object for an unchanged prompt, so its keys are hashed once."""
        from models.demos.blackhole.nc95.tt.prefix_cache import PromptKeys

        if self.cache is None:
            return None
        asked = self.__dict__.setdefault("_asked", [])  # [(the caller's object, PromptKeys)], latest last
        keys = next((k for t, k in asked if t is tokens), None)
        if keys is None:
            keys = PromptKeys(tokens, self.seg)
            asked.append((tokens, keys))
            del asked[: -2 * core.MAX_LANES]
        start, point = self.cache.cached_start(keys, free, self.spec)
        held = self.cache.store.held
        if point is not None and not any(point is e for e in held):
            held.append(point)
        return len(keys.tokens) - start

    def drop_holds(self):
        if self.cache is not None:
            self.cache.store.held.clear()

    def prefill_group(self, jobs, logits, images=None):
        """SP1: whole prompts in lockstep. jobs: (lane, prompt, params, spec) in order; logits: vLLM samples every first
        token of the call. Returns per job (t0, logits, next drafts, prefix record), as prefill() and last_prefix give
        for one; or None after a failure: every lane of the group is then empty and reset, and the caller prefills each
        prompt alone. One eager section (N52).
        images: per job its PromptImages or None. Their rows are made first; if that fails nothing has changed, and
        ImageRowsError goes to the caller."""
        from models.demos.blackhole.nc95.tt import residency as RS
        from models.demos.blackhole.nc95.tt.model import release_failed_pass

        if images is not None:
            for (lane, prompt, _, _), im in zip(jobs, images):
                if im is not None:
                    im.ready(self.cache.decide(lane, prompt, self.spec).start)

        self._phase = "prefill"
        freeable = [x for lane, _, _, _ in jobs for x in self._freeable(lane)]
        with RS.section(self.m, "prefill", freeable):
            try:
                if images is None:
                    return self._group_section(jobs, logits)
                with self._image_rows().using(*images):
                    return self._group_section(jobs, logits, [None if im is None else im.ready for im in images])
            except Exception as e:  # noqa: BLE001 (contained as _prefill's: each prompt still gets its own prefill)
                release_failed_pass(e, getattr(self.m, "masks", None))
                self.stats["group_failures"] = self.stats.get("group_failures", 0) + 1
                logger.error("nc95 prefill: a group of %d prompts on lanes %s failed (%s: %s); each is prefilled alone",
                             len(jobs), [j[0] for j in jobs], type(e).__name__, str(e)[:300])
                for lane, _, _, _ in jobs:
                    self.cache.forget(lane)
                    self.cache.ops.reset(lane)
                    self._state_changed(lane)
                return None

    def _group_section(self, jobs, logits, ready=None):
        for lane, _, _, _ in jobs:
            assert lane not in self.loading, ("a group on a lane with a prompt under way", lane)
            self._state_changed(lane)
            self.m.kv_busy(self.states[lane])  # all of them before any setup takes blocks from an idle lane
        T = getattr(self.cache.ops, "T", None)
        items = [(lane, prompt, self.logits_params if logits else params) for lane, prompt, params, _ in jobs]
        with host_logits() if logits else contextlib.nullcontext() as got:
            res = self.cache.prefill_group(items, mtp=self.spec, fits=self.join_fits,
                                           **({} if ready is None else {"ready": ready}))
        out = []
        for (lane, prompt, _, spec), r in zip(jobs, res):  # every prompt's passes are done: traces may replay now
            nxt = None
            if spec and not logits:
                nxt = self.one[lane].start(self.m.take_g_last(self.states[lane]), len(prompt))
            rec = self._prefix_record(r["decision"], T, r["copies"], r["shared"])
            out.append((None, got[r["order"]], None, rec) if logits else (int(r["t0"]), None, nxt, rec))
        self.stats["prefill"] += len(jobs)
        self.stats["prefill_groups"] = self.stats.get("prefill_groups", 0) + 1
        return out

    @staticmethod
    def _prefix_record(d, T, copies, shared):
        """what the prefill log line says of a prompt's cached prefix: its decision and the host <-> device copies in
        the given ranges of the transfer logs"""
        rec = {"mode": d.mode, "start": d.start, "drafter": d.drafter}
        if T is None or copies[1] <= copies[0]:
            return rec
        kv = {}
        for what, nb, sec in T.timings[copies[0] : copies[1]]:
            k = kv.setdefault(what, [0, 0.0])
            k[0] += int(nb)
            k[1] += float(sec)
        rec["copies"] = {k: [round(v[0] / 1e6, 1), round(v[1], 3)] for k, v in kv.items()}  # MB, s
        if shared[1] > shared[0]:
            rec["shared_chunks"] = [list(x) for x in T.shared[shared[0] : shared[1]]]
        return rec

    def _freeable(self, lane):
        """N52: the entry buffers a prefill section may free (tt/residency.section; any other freed entry block
        releases every trace): the lane's h_last when its state has no h_last_buf (model._prefill_fixed frees and
        re-makes it per prefill; no trace reads it), the device embedding table (released for an evicting prefill
        and uploaded again; a move releases every trace itself, model.prefill)"""
        from models.demos.blackhole.nc95.tt import residency as RS

        if not RS.active(self.m):
            return ()
        st = self.states[lane]
        out = []
        if "h_last_buf" not in st and st.get("h_last") is not None:
            out.append(("h_last", st["h_last"]))
        emb = getattr(self.m, "emb_dev", None)
        if emb is not None and emb.w is not None:
            out.append(("embedding", emb.w))
        return out

    def _prefill_section(self, lane, prompt, params, spec, logits, images=None):
        if lane not in self.loading:
            self._state_changed(lane)  # a new sequence on the lane: no decoder's device inputs continue it
            self.m.kv_busy(self.states[lane])  # N54 S2: never reclaimed while its prompt loads or it decodes
        self.stats["prefill"] += 1
        if logits:
            with host_logits() as got:
                self._prefill(lane, prompt, spec, self.logits_params, images=images)
            return None, got[-1], None
        t0, g_last = self._prefill(lane, prompt, spec, params, images=images)
        nxt = self.one[lane].start(g_last, len(prompt)) if spec else None
        return int(t0), None, nxt

    def spec_step(self, steps, masks=None):
        """masks (N53): {lane: the allowed sets of its verify rows, tt/grammar row values} for the structured lanes"""
        self._phase = "decode"
        kw = {}
        packed = getattr(self, "packed", False)
        if packed:  # N54 S3b: the stepping lanes are 0..n-1 (the adapter packed them)
            lanes = sorted(steps)
            if lanes != list(range(len(lanes))):
                raise core.NC95VLLMError(f"packed lanes: a step of lanes {lanes}, not 0..{len(lanes) - 1}")
        if len(steps) > 1:
            lanes = sorted(steps)
            if packed:
                multi = self.multi_n[len(lanes)]
            else:
                multi = self.multi
                assert lanes == list(range(self.lanes)), lanes
            t0s = [steps[l][0] for l in lanes]
            drafts = [steps[l][1] for l in lanes]
            ps = [steps[l][2] for l in lanes]
            params = [steps[l][3] for l in lanes]
            if masks:
                kw["masks"] = [masks.get(l) for l in lanes]
            em, nd = multi.step(t0s, drafts, ps, params=params if any(p is not None for p in params) else None, **kw)
            self.stats["spec_multi"] += 1
            return {l: (list(em[i]), list(nd[i])) for i, l in enumerate(lanes)}
        (lane, (t0, drafts, p, params)), = steps.items()
        if masks:
            kw["masks"] = masks[lane]
        em, nd = self.one[lane].step(t0, drafts, p, params=params, **kw)
        self.stats["spec_b1"] += 1
        return {lane: (list(em), list(nd))}

    def swap_lanes(self, a, b):
        """N54 S3b packed lanes: lanes `a` and `b` trade what they hold, between steps (no step in flight; the adapter
        is synchronous): the device states (model.swap_lane_states: GDP state + snapshots, small K / V, the prefill's
        hidden, the pool's table rows), the prefix cache's records (PrefixCache.swap_lanes), a prompt under way. A lane
        holding nothing (no pool blocks, no cache record, no prompt under way) takes no copy: the other's state is copied
        one way. Both lanes' decoder inputs and draft laws are dropped (_state_changed). One eager section (N52)."""
        from models.demos.blackhole.nc95.tt import residency as RS

        if a == b:
            return
        t0 = time.perf_counter()
        ea, eb = self._empty_lane(a), self._empty_lane(b)
        copies = 0
        with RS.section(self.m, "swap"):
            if not (ea and eb):  # (two empty lanes: nothing to move)
                dst, src = (a, b) if ea else (b, a)
                copies = self.m.swap_lane_states(self.states[dst], self.states[src], one_way=ea or eb)
        if self.cache is not None:
            self.cache.swap_lanes(a, b)
        la, lb = self.loading.pop(a, None), self.loading.pop(b, None)
        if la is not None:
            self.loading[b] = la
        if lb is not None:
            self.loading[a] = lb
        self._state_changed(a)
        self._state_changed(b)
        sec = time.perf_counter() - t0
        self.stats["swaps"] = self.stats.get("swaps", 0) + 1
        self.stats["swap_s"] = round(self.stats.get("swap_s", 0.0) + sec, 4)
        self.stats.setdefault("swap_events", []).append({"lanes": (a, b), "one_way": ea != eb, "copies": copies,
                                                         "s": round(sec, 4), "during": self._phase})

    def _empty_lane(self, lane):
        """the lane holds nothing a swap must keep: no prompt under way, no blocks on the shared pool, no prefix-cache
        record or lane point (its next prefill is cold and resets the state)"""
        if lane in self.loading:
            return False
        pools = getattr(self.m, "_pools", None)
        if pools is not None and lane in pools.pool.lanes:
            return False
        if self.cache is not None and (self.cache.lanes[lane] is not None or lane in self.cache.partial
                                       or self.cache.store.lane_points(lane)):
            return False
        return True

    def plain_step(self, lane, t0, p, params, mask=None):
        """mask (N53): vLLM's allowed set of the row; the step then returns its logits and the draw is the host's
        (sampling.host_sample, the model's own fallback law) over the allowed tokens"""
        self._phase = "decode"
        d = self.plain[lane]
        self.stats["plain"] += 1
        if mask is not None:
            from models.demos.blackhole.nc95.tt import grammar as GR
            from models.demos.blackhole.nc95.tt import sampling as SM

            with host_logits() as got:
                d.step([t0], p, params=self.logits_params)
            return SM.host_sample(GR.mask_logits(got[-1], mask), params, p + 1)
        if params is None:
            with host_logits() as got:
                d.step([t0], p, params=self.logits_params)
            return got[-1]
        return int(d.step([t0], p, params=params)[0])

    def release(self, lane, emitted=(), raw=(), verify=None, ahead=False, plain=False, delivered=None):
        """N52: one eager section (tt/residency.section). With NC95_COUNTERS_LOG=1 (N38 soak) the counters that
        otherwise print only at close follow every request's end ("nc95 counters: {...}"): vLLM's abort shutdown can
        kill the engine before the close lines."""
        from models.demos.blackhole.nc95.tt import residency as RS

        with RS.section(self.m, "release"):
            out = self._release_section(lane, emitted, raw, verify, ahead, plain, delivered)
        if COUNTERS_LOG:
            try:
                logger.info("nc95 counters: %s", json.dumps(self.counters(lane), default=str, separators=(",", ":")))
            except Exception as e:  # noqa: BLE001 (a log line must not fail a request)
                logger.warning("nc95 counters failed: %s: %s", type(e).__name__, e)
        return out

    def counters(self, lane=None) -> dict:
        """N38 soak: host-side counters (no device work but the allocator's DRAM view): the request's lane, the prefix
        cache, the shared pool's blocks (total / live / idle / free) and counters, the residency stats, the expert
        cache totals (hits / misses / dropped), DRAM free and largest free block per card (GB), host RSS (MB)"""
        from models.demos.blackhole.nc95.tt import residency as RS
        from models.demos.blackhole.nc95.tt import runtime as R

        out = {"t": round(time.time(), 3), "lane": lane}
        if self.cache is not None:
            c = self.cache.stats
            out["prefix"] = {"prefills": c["prefills"], "reused": c["reused"], "tokens": c["tokens"],
                             "modes": c["modes"], "hand_back": self.stats["hand_back"],
                             "hand_back_errors": self.stats.get("hand_back_errors", 0),
                             "store_mb": round(self.cache.store.used / (1 << 20), 1)}
        if getattr(self.m, "paged_shared_blocks", None) and getattr(self.m, "_pools", None) is not None:
            pool = self.m._pools.pool
            idle_lanes = getattr(pool, "idle", {}) or {}
            busy = {b for lane, ids in (getattr(pool, "lanes", {}) or {}).items() if lane not in idle_lanes for b in ids}
            # live: blocks on lanes, idle lanes' kept histories included (reclaimable); busy: lanes with a request
            out["pool"] = {"blocks": pool.nblocks, "live": len(pool.live_blocks()), "busy": len(busy),
                           "idle_lanes": sorted(idle_lanes), "idle": len(pool.idle_blocks()),
                           "free": sum(1 for r in pool.ref if r == 0), **pool.stats}
        out["residency"] = {k: v for k, v in RS.state(self.m).stats.items() if isinstance(v, (int, float))}
        cp = getattr(self.m, "cache_path", None)
        if cp is not None and cp.manager is not None:
            t = cp.manager.policy.total
            out["expert_cache"] = {"hits": t.hits, "misses": t.misses, "dropped": cp.manager.dropped_misses,
                                   "passes": cp.manager.passes}
        if getattr(self, "vision", None) is not None:
            out["images"] = self.vision.counters()
        dv = R.dram_view(self.m.mesh)
        out["dram"] = {"free_gb": round(dv["free_gb"], 4), "largest_gb": round(dv["largest_free_gb"], 4)}
        try:
            with open("/proc/self/status") as f:
                out["rss_mb"] = next(int(x.split()[1]) // 1024 for x in f if x.startswith("VmRSS:"))
        except OSError:
            pass
        return out

    def _release_section(self, lane, emitted=(), raw=(), verify=None, ahead=False, plain=False, delivered=None):
        """the lane's turn back to the prefix cache (core.hand_back); the state stays for the next prefill. A plain
        request on an MTP server is not continued: its decode steps wrote no drafter rows."""
        if self.cache is None:
            self._lane_idle(lane)
            return
        try:
            what = core.hand_back(self.cache, lane, emitted, raw, verify, ahead, keep=not (self.spec and plain),
                                  delivered=delivered)
        except Exception as e:  # a bookkeeping mismatch must not take the server down: the lane is not reused
            self.cache.forget(lane)
            self.stats["hand_back_errors"] += 1
            what = "error"
            logger.error("nc95 prefix cache: lane %d hand-back failed (%s: %s); its points are dropped", lane,
                         type(e).__name__, e)
        self.stats["hand_back"][what] = self.stats["hand_back"].get(what, 0) + 1
        self._lane_idle(lane)

    def _lane_idle(self, lane):
        """N54 S2: the lane's request ended. With a prefix cache its blocks hold the history (reclaimable when another
        stream needs them); with none they go back now (the next prefill on the lane is cold anyway)."""
        if not getattr(self.m, "paged_shared_blocks", None):
            return
        st = self.states[lane]
        if self.cache is None or (self.cache.lanes[lane] is None and not self.cache.store.lane_points(lane)):
            self.m.kv_finish(st)  # nothing on the lane can be reused
        else:
            self.m.kv_idle(st)

    def cache_summary(self):
        if self.cache is None:
            return "prefix cache off"
        c = self.cache.stats
        return (f"prefix cache {self.cache_mode}: {c['prefills']} prefills, {c['reused']}/{c['tokens']} tokens reused, "
                f"modes {c['modes']}, drafter {c['drafter']}, saved {c['saved']}, spills {c['spills']}, "
                f"rollbacks {c['rollbacks']}, hand-back {self.stats['hand_back']}")

    def pool_stats(self):
        """N54 S2: the shared pool's counters (idle_release with its blocks / rows / seconds, sync_spill, dry), or None"""
        if not getattr(self.m, "paged_shared_blocks", None) or getattr(self.m, "_pools", None) is None:
            return None
        pool = self.m._pools.pool
        return {**pool.stats, "extents": pool.extent_summary()}

    def expert_cache_summary(self):
        """N38 (coordinator 12-25): the decode expert cache's totals for the close-time log line, as one json string
        (hits / misses / hit rate / admissions / uploads / dropped misses and per layer, the CPU miss calls / pairs /
        ms, the segmented replay's host parts, the prefill stream's uploads), or None with the cache off"""
        import json

        cp = getattr(self.m, "cache_path", None)
        if cp is None:
            return None
        try:
            return json.dumps(cp.summary(), default=str, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001 (a log line must not fail the close)
            return f"summary failed: {type(e).__name__}: {e}"

    def expert_cache_launch(self):
        """N38 (T2 run 2, 12-25): the expert cache's queues and prefill stream mode, as one json string logged at the
        end of the serving-open line ("...; nc95 expert cache open: {...}"), or None with the cache off. vLLM's abort
        shutdown (timeout 0 s) can kill the engine before the close-time line is written, so a check of the launch
        must not rely on that one."""
        import json

        from models.demos.blackhole.nc95.tt import stream as ST
        from models.demos.blackhole.nc95.tt.cache_path import mesh_cqs

        cp = getattr(self.m, "cache_path", None)
        if cp is None:
            return None
        st = getattr(cp, "streamer", None)
        return json.dumps({"cqs": mesh_cqs(cp.mesh), "stream": st is not None,
                           "upload_cq": None if st is None else st.cq,
                           "nonblocking": None if st is None else st.nonblocking,
                           "pinned_limit": ST.pinned_limit_bytes(os.environ)}, separators=(",", ":"))

    def close(self):
        from models.demos.blackhole.nc95.tt.serving import close_serving

        logger.info("nc95: %s", self.cache_summary())
        pool = self.pool_stats()
        if pool is not None:
            logger.info("nc95 shared KV pool: %s", pool)
        xc = self.expert_cache_summary()
        if xc is not None:
            logger.info("nc95 expert cache: %s", xc)
        self.m.release_traces(force=True)
        if self.serving is not None:
            close_serving(self.m)
            self.serving = None


def require_resident_prefill_fit(m: Any, seg: int) -> tuple[float, float] | None:
    """N54 S3a open check (coordinator 2026-12-25): with chunked prefill a prompt's passes run between decode steps, so
    the device embedding table must stay resident through them (an eviction per chunk would move it: ~25 ms upload a
    chunk and every trace re-captured). Measured after every pool, decoder and the trace region (the serving open's
    budgets): the largest free DRAM block with the table resident must hold one `seg`-row pass (prefill_need_mb), the
    rule NC95Device._prefill_evicts applies per prefill. Else the launch is refused with both numbers (no silent
    fallback to one table upload per chunk). Returns (largest free MB, need MB), or None with no resident table."""
    from models.demos.blackhole.nc95.tt.model import EMB_EVICT, PREFILL_SEG_FRAC, prefill_need_mb

    emb = getattr(m, "emb_dev", None)
    if emb is None or not emb.resident or not EMB_EVICT:
        return None
    rb, _ = m._budgets()
    largest, need = rb / PREFILL_SEG_FRAC, prefill_need_mb(seg)
    if need > largest:
        raise core.NC95VLLMError(
            f"chunked prefill: the largest free DRAM block with the embedding table resident is {largest:.1f} MB per "
            f"card after the open, below the {need:.1f} MB one {seg}-row prefill pass needs; every chunk would evict "
            "and re-upload the table (free memory elsewhere: fewer resident layers, a smaller pool or trace region)")
    return largest, need


def require_spawned_engine() -> None:
    parent = multiprocessing.parent_process()
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "").strip() or "fork"
    if parent is not None and method != "spawn":
        raise core.NC95VLLMError("export VLLM_WORKER_MULTIPROC_METHOD=spawn (a forked EngineCore hangs in the model "
                                 "build; tools/nc95_vllm_serve.sh sets it)")


def launch_speculative_config() -> Any:
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    config = get_current_vllm_config_or_none()
    return None if config is None else getattr(config, "speculative_config", None)


def open_vision(images: bool) -> Any:
    """The images' side of the adapter, or None (NC95_VLLM_VISION_DEVICE=off, the default). images: the served class takes
    them. With "cuda" and no CUDA it raises here, before the cards load anything."""
    setting = nc95_vllm_vision.vision_setting()
    if images != (setting != "off"):
        raise core.NC95VLLMError(f"{nc95_vllm_vision.DEVICE_ENV}={setting} with the class for "
                                 f"{'images' if images else 'text only'}: launch with tools/nc95_vllm_serve.sh, which "
                                 "sets both")
    if not images:
        return None
    encoder = nc95_vllm_vision.HostEncoder(setting)
    logger.info("nc95 images: on, the encoder runs on %s (%s=%s), at most %d per prompt by default", encoder.device,
                nc95_vllm_vision.DEVICE_ENV, setting, nc95_vllm_vision.IMAGE_LIMIT)
    return nc95_vllm_vision.VisionInputs(encoder)


class NC95ForCausalLM(core.NC95VLLMAdapter):
    """nc95 (NemoChonk-Nano-95B-A7B) on two p150 cards (TP2) under vLLM."""

    images = False  # tools/nc95_vllm_images.NC95ImagesForCausalLM
    model_capabilities = {**core.capabilities(), "fabric_config": dict(FABRIC_CONFIG)}

    @classmethod
    def initialize_vllm_model(cls, hf_config: Any, mesh_device: Any, max_batch_size: int, max_seq_len: int,
                              tt_data_parallel: int = 1, optimizations: str | None = None,
                              **kwargs: Any) -> "NC95ForCausalLM":
        started = time.perf_counter()
        vision = open_vision(cls.images)
        require_spawned_engine()
        R.require_sim_or_card()
        R.require_kernel_root()
        if tt_data_parallel != 1:
            raise core.NC95VLLMError(f"tt data parallel {tt_data_parallel}: nc95 runs one TP2 replica")
        tp = int(mesh_device.get_num_devices())
        if tp != 2:
            raise core.NC95VLLMError(f"nc95 serves the 1x2 mesh (TP2), got {tp} devices")
        for name, want in (("num_hidden_layers", 72), ("hidden_size", 3072), ("vocab_size", core.VOCAB)):
            have = getattr(hf_config, name, want)
            if int(have) != want:
                raise core.NC95VLLMError(f"config.json {name} {have}: this port serves NemoChonk-Nano-95B-A7B ({want})")
        R.set_tp(tp)
        mesh_device.enable_program_cache()
        lanes = int(max_batch_size)
        spc = launch_speculative_config()
        depth = core.spec_depth()
        spec = spc is not None
        if spec:
            d = core.spec_plan_decision(str(getattr(spc, "method", None)), lanes,
                                        int(getattr(spc, "num_speculative_tokens", 0)), depth)
            if "reject" in d:
                raise core.NC95VLLMError(d["reject"])
        plan = None
        if core.kv_paged() and lanes > 1:  # N54 S2: the lanes share one pool (vLLM's account = pool - reserves)
            plan = core.shared_pool_plan(max_seq_len, lanes, depth, core.vllm_block_size(), core.pool_tokens())
            max_ctx = plan["lane_rows"]
        else:
            max_ctx = core.max_ctx_for(max_seq_len, lanes)
        from models.demos.blackhole.nc95.tt.model import NC95Device

        m = NC95Device(mesh_device, max_ctx=max_ctx, lanes=lanes, load_mtp=spec,
                       paged_shared_blocks=None if plan is None else plan["blocks"])
        logger.info("nc95: model loaded (%.1f s), max_ctx %d per lane, %d lane(s)", m.load_s, max_ctx, lanes)
        if plan is not None:
            logger.info("nc95: shared KV pool %d blocks (%d rows), vLLM account %d tokens, reserve %d rows per stream",
                        plan["blocks"], plan["rows"], plan["budget"], plan["reserve"])
        backend = NC95DeviceBackend(m, lanes, depth, spec,
                                    grammar=cls.model_capabilities.get("supports_device_grammar", False))
        if cls.model_capabilities.get("supports_chunked_prefill"):
            fit = require_resident_prefill_fit(m, backend.seg)
            logger.info("nc95: chunked prefill: %s", "no resident embedding table" if fit is None else
                        f"largest free block with the table resident {fit[0]:.1f} MB >= one pass {fit[1]:.1f} MB")
        model = cls(backend, lanes=lanes, depth=depth, speculative=spec, max_model_len=int(max_seq_len),
                    vision=vision)
        backend.vision = vision
        model.serving = backend.serving
        logger.info("nc95: prefill segment %s rows (%s)", backend.seg, backend.seg_info)
        logger.info("nc95: draft laws %s", "shared across the lanes' decoders (N45b)" if backend.laws is not None
                    else ("per decoder" if lanes > 1 and spec else "n/a (one lane or MTP off)"))
        logger.info("nc95: prefix cache %s (%s; vLLM's own prefix caching stays off)", backend.cache_mode,
                    "off" if backend.cache is None else f"host budget {backend.cache.store.budget / (1 << 30):.1f} GiB")
        logger.info("%s; serving open: %s programs, %.1f s; up in %.1f s; nc95 expert cache open: %s",
                    model.startup_summary(), (backend.serving or {}).get("programs"),
                    (backend.serving or {}).get("open_s", 0.0), time.perf_counter() - started,
                    backend.expert_cache_launch() or "off")
        return model


def _install_request_guard() -> None:
    """Refuse what nc95 does not serve in vLLM's frontend, as a 400 (tools/nc95_vllm_guard; q38fn's W15 guard)."""
    from models.demos.blackhole.nc95.tools import nc95_vllm_guard

    if nc95_vllm_guard.install_request_guard():
        logger.info("nc95: the request guard is installed on the platform's validate_request "
                    "(non-text input, media placeholder ids -> 400)")


_install_request_guard()
