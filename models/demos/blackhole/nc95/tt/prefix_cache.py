# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 B2: prefill from a cached prefix (q38fn W17b checkpoints + W19 host swap, ported to nc95's fixed-form plan;
design and the q38fn differences in the note `2026-12-20 - nc95 n34 prefix cache scoping`).

PrefixCache sits between a scheduler (tt/lanes.LaneDriver, or one state) and NC95Device.prefill. Per lane it knows the
tokens the lane's state covers; per prompt it picks the longest usable start and makes the state hold it:

  own    the lane's state covers a prefix of the prompt (a continuing conversation): continue at its position;
  lane   a restore point the lane still holds the KV rows of: GDP state from the host (H2D), continue at its h;
  host   a restore point whose KV rows are a host image: the lane's own points are spilled first (its KV image to the
         host, once), then KV + GDP H2D, continue at h;
  copy   (N38) a restore point held only by ANOTHER lane's rows (that lane may be busy: decoding, or a prompt under
         way): its KV rows [0, h) are copied out to a host image (read only; that lane keeps running and keeps the
         point), the GDP snapshot is on the host already; then as host. Every later lane restores from that image
         (host mode) without another copy. Several requests can so branch at once from one text on another lane.
  cold   nothing usable: the lane's points are spilled, the state is reset, prefill from 0.

Restore points (tt/prefix.Point in the B1 HostStore, one LRU under a byte budget):
  grid   h = k*seg reached by passes of the cold plan (a cold prefill, or a continuation from a grid point of the same
         kind): the state is bitwise the cold prefill's, so a hit is too (target; the drafter row h-1 also when the
         prompt's token h is the one it was written with, else that row is stale: acceptance only);
  cont   h = k*seg reached by a continuation from off the grid: bitwise to that lane's own continuation only;
  prompt h = P at the end of a prefill (state before decode; drafter row P-1 holds t0, the hidden is kept);
  turn   h = the lane's position at the end of a generation (after the overshoot rollback).
A stale drafter row (acceptance only) stays in the lane's history: points saved after it are not "grid".
strict_cold: only grid points whose drafter row matches, no own continuation (every prefill bitwise to the cold one,
drafter included; for gates).

Spec-decode overshoot (q38fn W19 note): a step may accept tokens after EOS / max_new that the frontend never emits.
end_turn rolls the GDP state back to the emitted ones with the last verify's snapshots (GDPLayer.commit(full=True));
KV rows past the position are rewritten by the next prefill. Decoders never move st["pos"]; the cache tracks
positions itself and sets st["pos"] before each prefill.

The device side is an `ops` object (DeviceOps here; tests use a host fake with the same methods).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from models.demos.blackhole.nc95.tt.image_ids import id_array
from models.demos.blackhole.nc95.tt.prefix import ChainKeys, Point, lcp
from models.demos.blackhole.nc95.tt.prefix_store import (DEFAULT_BUDGET, Entry, HostStore, KVImage, Transfers,
                                                         dsa_states, gdp_states, settle)

KINDS = ("grid", "cont", "prompt", "turn")
# N48: the cost rule. A host-mode hit (KV image H2D + the spill of the lane's own points) is taken only when it reuses
# at least MIN_HOST rows; shorter prefixes prefill cold. A lane whose points are all below it is dropped, not spilled
# (those points could never be taken). "own" / "lane" hits (no KV copy) are never affected. Default from the measured
# break-even of the row-range copies (N48 card run); 0 = every hit (N34 behaviour).
MIN_HOST = int(os.environ.get("NC95_PREFIX_MIN_HOST", "0"))


@dataclass
class LaneState:
    """tokens: [0, pos) the state covers, then the pending token at pos if known (the last emitted one, no KV row yet).
    clean: every pass so far is a pass of the cold plan (grid points saved now are bitwise to cold).
    verify: (p, a) of the last spec step (snapshots for rows p..p+a), None when the snapshots are stale."""

    tokens: list
    pos: int
    clean: bool
    verify: tuple | None = None


_KEEP = object()


@dataclass
class Partial:
    """N54 S3a: a prompt under way on a lane (chunked prefill): the state covers tokens[:pos] (pos: the last pass end)."""

    tokens: list
    mtp: bool
    params: object
    d: "Decision"
    keys: ChainKeys
    pos: int
    hook: object = None
    lane: int = -1  # N54 S3b: the lane it is under way on (a lane swap between chunks moves it)


class PromptKeys:
    """SP1: a waiting prompt as `cached_start` reads it: its tokens and prefix keys, each key hashed once however often
    the scheduler asks."""

    def __init__(self, tokens, seg: int):
        self.array = id_array(tokens)[0]
        self.tokens = self.array.tolist()
        self._chain, self._keys = ChainKeys(self.array, seg), {}

    def key(self, h: int) -> bytes:
        k = self._keys.get(h)
        if k is None:
            k = self._keys[h] = self._chain.key(h)
        return k


@dataclass
class Decision:
    mode: str  # own / lane / host / cold
    start: int
    entry: Entry | None = None
    drafter: str = "ok"  # ok / rewrite (row start-1 rewritten from the kept hidden) / stale (acceptance only)
    clean: bool = True
    info: dict = field(default_factory=dict)


class PrefixCache:
    def __init__(self, ops, lanes: int, seg: int, budget: int = DEFAULT_BUDGET, *, strict_cold: bool = False,
                 spill: bool = True, grid_points: bool = True, prompt_points: bool = True, turn_points: bool = True,
                 min_host: int | None = None, copy_lanes: bool = True):
        self.ops, self.seg = ops, seg
        self.copy_lanes = copy_lanes  # N38: copy points out of other lanes' rows on demand (the "copy" mode)
        self.min_host = MIN_HOST if min_host is None else int(min_host)
        self.store = HostStore(seg, budget)
        self.lanes: list[LaneState | None] = [None] * lanes
        self.strict_cold, self.spill = strict_cold, spill
        self.save_grid, self.save_prompt, self.save_turn = grid_points, prompt_points, turn_points
        self.stats = {"prefills": 0, "tokens": 0, "reused": 0, "modes": {}, "drafter": {}, "saved": {}, "spills": 0,
                      "rollbacks": 0, "copies": 0, "copy_rows": 0}
        self.last_decision: Decision | None = None
        self.partial: dict[int, Partial] = {}  # N54 S3a: lane -> the prompt under way (begin / advance / abort)
        # N48 step 2: per lane, the host KV image its caches came from and the row below which every row (target and
        # MTP caches) still equals that image: a spill shares the image's chunks below the mark and copies the rest.
        # Every rewrite of rows lowers the mark (a prefill from start, an MTP row rewrite, rows dropped above h); a new
        # history replaces it (restore) or clears it (reset).
        self.kv_base: list[list | None] = [None] * lanes

    # ---------------------------------------------------------------------------------------------- decide
    def decide(self, lane: int, tokens, mtp: bool = False) -> Decision:
        P = len(tokens)
        L = self.lanes[lane]
        best = Decision("cold", 0)
        if L is not None and not self.strict_cold:
            c = lcp(L.tokens, tokens)
            if c >= L.pos and L.pos < P:
                ok = c > L.pos or not mtp
                best = Decision("own", L.pos, drafter="ok" if ok else "stale", clean=L.clean and ok and L.pos % self.seg == 0)
        kinds = ("grid",) if self.strict_cold else KINDS
        oth = self.copy_lanes
        e = self.store.lookup_entry(tokens, kinds=kinds, lane=lane, others=oth)
        while e is not None and ((self.strict_cold and mtp and e.point.drafter_token != tokens[e.point.h])
                                 or (e.point.where != f"lane:{lane}" and e.point.h < self.min_host)):
            # drafter row bitwise too (strict_cold); N48 cost rule: a host hit shorter than min_host costs more than
            # cold (a shorter lane point may still be taken: no KV copy)
            e = self.store.lookup_entry(tokens, kinds=kinds, lane=lane, max_h=e.point.h - 1, others=oth)
        if e is not None and e.point.h > best.start:
            h = e.point.h
            if e.point.where == f"lane:{lane}":
                mode = "lane"
            elif e.kv is not None:
                mode = "host"
            else:  # N38: only another lane's rows hold it
                mode = "copy"
            dr = "ok" if e.point.drafter_token == tokens[h] else ("rewrite" if e.hidden is not None else "stale")
            best = Decision(mode, h, e, drafter=dr, clean=e.point.kind == "grid" and (dr == "ok" or not mtp))
            if mode == "copy":
                best.info["copy_from"] = int(e.point.where.split(":")[1])
        return best

    def cached_start(self, prompt: PromptKeys, free, mtp: bool = False):
        """SP1: where a prefill of the waiting `prompt` would start on the best of the `free` lanes, as decide() on each
        of them would find, without touching anything: (start, the point it starts from or None). With no lane free (a
        request that just ended is released only by the next step) the stored points alone count."""
        P, best = len(prompt.tokens), 0
        if not self.strict_cold:
            for lane in free:
                L = self.lanes[lane]
                if L is not None and best < L.pos < P and L.tokens[: L.pos] == prompt.tokens[: L.pos]:
                    best = L.pos
        kinds = ("grid",) if self.strict_cold else KINDS
        mine = {f"lane:{lane}" for lane in free}

        def usable(e):
            if e.point.kind not in kinds:
                return False
            if self.strict_cold and mtp and e.point.drafter_token != prompt.tokens[e.point.h]:
                return False
            return e.point.where in mine or (e.point.h >= self.min_host and (e.kv is not None or self.copy_lanes))

        e = self.store.peek_entry(prompt, P - 1, best, usable)
        return (best, None) if e is None else (e.point.h, e)

    # ---------------------------------------------------------------------------------------------- prefill
    def prefill(self, lane: int, tokens, mtp: bool = False, params=None, cold: bool = False, ready=None):
        """Prefill `tokens` (the whole prompt) on `lane` from the best cached start (cold: from 0, whatever is cached;
        N35: the retry after a failed cached prefill). Returns (t0, g_last, Decision); the decision is also kept as
        last_decision before any device work (the caller's view when this raises)."""
        assert lane not in self.partial, ("a whole prefill on a lane with a prompt under way", lane)
        return self.begin(lane, tokens, mtp, params, cold=cold, ready=ready)

    def begin(self, lane: int, tokens, mtp: bool = False, params=None, cold: bool = False, stop: int | None = None,
              ready=None):
        """N54 S3a: start a prefill of the whole prompt `tokens` on `lane` (decision and state setup as prefill) and run
        its passes that end at or below `stop` (None: all; model.chunk_passes). Returns prefill's (t0, g_last, Decision)
        when the prompt is done, else None: the prompt is under way (self.partial[lane]) and `advance` runs more.
        ready(start): called when the start is known, before the lane or the store is touched (images: makes the rows
        that a prefill from `start` reads), and again with 0 if the prompt has to start cold after all. A raise from the
        first call leaves the lane and the store as they were."""
        tokens = [int(t) for t in tokens]
        assert lane not in self.partial, ("a prompt is already under way on the lane", lane)
        self.last_decision = None  # a raise before the decision must not show the previous request's
        d = Decision("cold", 0) if cold else self.decide(lane, tokens, mtp)
        self.last_decision = d
        if ready is not None:
            ready(d.start)
        try:
            self.partial[lane] = self._setup(lane, tokens, mtp, params, d, ready)
            return self._run(lane, stop)
        except BaseException:
            # the lane's rows and GDP state are unknown after a raise (a pass may have stopped part way; rows below
            # the lane's points may be rewritten: a lane-mode / own front tile, the drafter row start-1): none of its
            # points may be spilled later, whether or not the caller runs drop_failed (a cold failure is not retried)
            self.partial.pop(lane, None)
            self.forget(lane)
            raise

    def advance(self, lane: int, stop: int | None = None, params=_KEEP):
        """N54 S3a: run the next passes of the prompt under way on `lane` (those ending at or below `stop`; None: to the
        end). params: the first token's sampling (the chunk that ends the prompt brings the request's; default: the
        ones given to begin). Returns (t0, g_last, Decision) when the prompt is done, else None. Raises as begin (the
        lane forgotten)."""
        assert lane in self.partial, ("advance without a prompt under way", lane)
        if params is not _KEEP:
            self.partial[lane].params = params
        self.last_decision = self.partial[lane].d
        try:
            return self._run(lane, stop)
        except BaseException:
            self.partial.pop(lane, None)
            self.forget(lane)
            raise

    def abort(self, lane: int):
        """N54 S3a: the prompt under way on `lane` ends unfinished (request aborted or preempted). Every pass that ran
        wrote whole rows, so the state covers tokens[:pos] exactly and every point saved so far (h <= pos) is valid:
        the lane keeps it as an own continuation (pending token tokens[pos]), reusable by a restart of the same prompt.
        Returns the rows the state covers (0: nothing; the lane is then forgotten)."""
        pa = self.partial.pop(lane, None)
        if pa is None:
            return 0
        if pa.pos <= 0:
            self.forget(lane)
            return 0
        # pending token tokens[pos]: the drafter row pos-1 was written with it, unless no pass ran and that row is the
        # decision's stale one (then no pending token: a restart sees the row as stale again)
        pend = pa.pos > pa.d.start or not (pa.mtp and pa.d.drafter == "stale")
        self.lanes[lane] = LaneState(pa.tokens[: pa.pos + int(pend)], pa.pos, pa.d.clean, None)
        self.stats["aborted"] = self.stats.get("aborted", 0) + 1
        return pa.pos

    def _setup(self, lane: int, tokens, mtp: bool, params, d: Decision, ready=None) -> "Partial":
        ops, store = self.ops, self.store
        if d.mode == "copy":
            d.entry.pins += 1
            try:
                ok = self._copy_out(d.info["copy_from"], d.entry)
            finally:
                d.entry.pins -= 1
            if not ok:  # the image does not fit the host budget: cold (the source lane is untouched either way)
                d.info["copy_failed"] = True
                d.mode, d.start, d.entry, d.drafter, d.clean = "cold", 0, None, "ok", True
                if ready is not None:
                    ready(0)
        if d.mode in ("host", "copy", "cold"):
            if d.entry is not None:
                d.entry.pins += 1  # the spill below must not evict it
            try:
                self._release_lane(lane)
                if d.mode in ("host", "copy"):
                    ops.restore_kv(lane, d.entry.kv)
                    self.kv_base[lane] = [d.entry.kv, d.entry.kv.rows]
                    ops.restore_gdp(lane, d.entry.gdp)
                else:
                    ops.reset(lane)
                    self.kv_base[lane] = None
            finally:
                if d.entry is not None:
                    d.entry.pins -= 1
        elif d.mode == "lane":
            with store.pinned(d.entry):  # the spill's image may evict to fit: not the point both histories share
                self._spill_lane_above(lane, d.start)
            ops.restore_gdp(lane, d.entry.gdp)
        self._drop_lane_above(lane, d.start)
        # the prefill writes rows from its first pass (floor32(start)); with the drafter, row start-1 may be rewritten
        self._kv_rewrite(lane, d.start - 1 if mtp else d.start)
        ops.set_pos(lane, d.start)
        if mtp and d.start > 0 and d.drafter == "rewrite":
            self._kv_rewrite(lane, d.start - 1)
            ops.mtp_row(lane, d.start - 1, tokens[d.start], d.entry.hidden)
        # the lane's state is the prompt under way's until it is done (or aborted): no continuation to offer meanwhile
        self.lanes[lane] = None
        pa = Partial(tokens, mtp, params, d, ChainKeys(tokens, self.seg), d.start, lane=lane)
        kind = "grid" if d.clean else "cont"

        def hook(b):
            pa.pos = b
            if self.save_grid and b % self.seg == 0:
                self._save(pa.lane, pa.keys, b, kind, tokens[b] if mtp else None)

        pa.hook = hook
        return pa

    def _run(self, lane: int, stop: int | None):
        pa = self.partial[lane]
        P = len(pa.tokens)
        if stop is not None and stop < P:
            t0, g = self.ops.prefill(lane, pa.tokens, pa.mtp, pa.params, pa.hook, stop=stop)
            assert t0 is None, ("a chunk below the prompt end returned a token", stop, P)
            self.stats["chunks"] = self.stats.get("chunks", 0) + 1
            return None
        t0, g = self.ops.prefill(lane, pa.tokens, pa.mtp, pa.params, pa.hook)
        return self._finish(lane, t0, g)

    def _finish(self, lane: int, t0: int, g):
        """the prompt under way on `lane` has run all its passes: what the lane now holds, its end point, the counts"""
        pa = self.partial.pop(lane)
        P = len(pa.tokens)
        d, tokens, mtp, keys = pa.d, pa.tokens, pa.mtp, pa.keys
        self.lanes[lane] = LaneState(tokens + [t0], P, d.clean, None)
        if self.save_prompt:
            self._save(lane, keys, P, "prompt", t0 if mtp else None, hidden=True)
        s = self.stats
        s["prefills"] += 1
        s["tokens"] += P
        s["reused"] += d.start
        s["modes"][d.mode] = s["modes"].get(d.mode, 0) + 1
        if mtp and d.start > 0:
            s["drafter"][d.drafter] = s["drafter"].get(d.drafter, 0) + 1
        return t0, g, d

    def prefill_group(self, items, mtp: bool = False, fits=None, ready=None):
        """SP1: prefill whole prompts together, items: (lane, tokens, params) in order. Decisions and state setups run
        in that order, as one after another; then the prompts' passes in lockstep (ops.prefill_group), then each one's
        records. fits(forms of every prompt's passes): whether prompts may run at once; one that no longer fits (its
        cached start shrank since the caller looked: a setup before it evicted the point) runs alone after the others.
        Returns per item {"t0", "decision", "order" (its place among the first tokens drawn), "copies": (from, to),
        "shared": (from, to)}: ranges of the transfer logs its own setup wrote. The drafter output of each last row is
        kept in the lane's buffer (ops.prefill_group / ops.keep_g_last). A raise leaves every lane of the group
        forgotten. ready: per item, begin's `ready` or None."""
        T = getattr(self.ops, "T", None)
        marks = lambda: (len(T.timings) if T is not None else 0,  # noqa: E731
                         len(T.shared) if T is not None and hasattr(T, "shared") else 0)
        lanes = [lane for lane, _, _ in items]
        assert len(set(lanes)) == len(lanes) and not any(lane in self.partial for lane in lanes), ("group lanes", lanes)
        out = []
        try:
            for i, (lane, tokens, params) in enumerate(items):
                tokens = [int(t) for t in tokens]
                n0, s0 = marks()
                d = self.decide(lane, tokens, mtp)
                rdy = ready[i] if ready is not None else None
                if rdy is not None:
                    rdy(d.start)
                self.partial[lane] = self._setup(lane, tokens, mtp, params, d, rdy)
                n1, s1 = marks()
                out.append({"decision": d, "copies": (n0, n1), "shared": (s0, s1)})
            together, alone, forms = [], [], []
            for i, lane in enumerate(lanes):
                f = self.ops.pass_forms(len(self.partial[lane].tokens), self.partial[lane].pos)
                if fits is not None and forms and not fits(forms + [f]):
                    alone.append(i)
                else:
                    together.append(i)
                    forms.append(f)
            pas = [self.partial[lanes[i]] for i in together]
            res = self.ops.prefill_group([(pa.lane, pa.tokens, pa.params, pa.hook) for pa in pas], mtp)
            for i, (t0, order) in zip(together, res):
                out[i].update(t0=t0, order=order)
                self._finish(lanes[i], t0, None)
            for k, i in enumerate(alone):
                t0, g, _ = self._run(lanes[i], None)
                if mtp:
                    self.ops.keep_g_last(lanes[i], g)
                out[i].update(t0=t0, order=len(together) + k)
        except BaseException:
            for lane in lanes:  # as begin(): rows and GDP state are unknown after a raise
                self.partial.pop(lane, None)
                self.forget(lane)
            raise
        s = self.stats
        s["groups"] = s.get("groups", 0) + 1
        s["grouped"] = s.get("grouped", 0) + len(together)
        s["group_late"] = s.get("group_late", 0) + len(alone)
        return out

    def end_turn(self, lane: int, emitted, raw=None, verify=None):
        """A generation on `lane` ended. emitted: the tokens the frontend got (t0 first); raw: every token the decode
        accepted (emitted is a prefix of it; default emitted); verify: (p, a) of the last spec step (its snapshots
        cover rows p..p+a). The state covers [0, P + len(raw) - 1) with raw[-1] pending; with overshoot it is rolled
        back to cover prompt + emitted (needs `verify`; else the lane's own continuation is dropped)."""
        assert lane not in self.partial, ("end_turn on a lane with a prompt under way", lane)
        L = self.lanes[lane]
        assert L is not None and L.pos + 1 == len(L.tokens), "end_turn without a prefill on the lane"
        raw = list(emitted) if raw is None else list(raw)
        emitted = [int(t) for t in emitted]
        assert raw[: len(emitted)] == emitted and raw[0] == L.tokens[-1], (raw[:4], emitted[:4], L.tokens[-1])
        prompt = L.tokens[:-1]
        pos = len(prompt) + len(raw) - 1
        toks = prompt + [int(t) for t in raw]
        if len(raw) > len(emitted):  # overshoot: keep prompt + emitted
            c = len(prompt) + len(emitted)
            if verify is not None and verify[0] + 1 <= c <= verify[0] + verify[1] + 1:
                self.ops.rollback(lane, c - 1 - verify[0])
                self.stats["rollbacks"] += 1
                self._drop_lane_above(lane, c)
                pos, toks = c, prompt + emitted
            else:  # no snapshot for it: the lane is not continued (its points up to P stay)
                self._drop_lane_above(lane, len(prompt))
                self.lanes[lane] = None
                return
        self.lanes[lane] = LaneState(toks, pos, L.clean and pos == len(prompt) and pos % self.seg == 0, verify)
        if self.save_turn and pos > len(prompt):
            pend = toks[pos] if len(toks) > pos else None
            self._save(lane, ChainKeys(toks, self.seg), pos, "turn", pend)

    def release_idle(self, lane: int) -> int:
        """N54 S2: the shared pool takes the blocks of `lane` (idle: no running request). Its points go to one host
        image (N48's spill, as when the lane takes another history) or are dropped; its continuation is forgotten, so
        a follow-up restores from the host (or prefills cold). Returns the rows copied (0: nothing kept)."""
        assert lane not in self.partial, ("idle release of a lane with a prompt under way", lane)
        mine = self.store.lane_points(lane)
        rows = max((e.point.h for e in mine), default=0)
        s0 = self.stats["spills"]
        self._release_lane(lane)
        self.stats["idle_releases"] = self.stats.get("idle_releases", 0) + 1
        return rows if self.stats["spills"] > s0 else 0

    def swap_lanes(self, a: int, b: int):
        """N54 S3b packed slots: the device states of lanes `a` and `b` traded places (the caller moved them: GDP state,
        snapshots, small caches, KV table rows, position). Relabel what the cache knows of each: its history
        (LaneState), its KV image mark, a prompt under way (between chunks), and its lane-resident stored points."""
        if a == b:
            return
        self.lanes[a], self.lanes[b] = self.lanes[b], self.lanes[a]
        self.kv_base[a], self.kv_base[b] = self.kv_base[b], self.kv_base[a]
        pa, pb = self.partial.pop(a, None), self.partial.pop(b, None)
        if pa is not None:
            pa.lane, self.partial[b] = b, pa
        if pb is not None:
            pb.lane, self.partial[a] = a, pb
        self.store.swap_lanes(a, b)
        self.stats["swaps"] = self.stats.get("swaps", 0) + 1

    def forget(self, lane: int):
        """the lane's state is changed by someone else (e.g. a prefill without the cache): drop what it holds"""
        self.store.drop_lane(lane)
        self.lanes[lane] = None
        self.kv_base[lane] = None
        self.partial.pop(lane, None)

    def drop_failed(self, lane: int, d: Decision) -> bool:
        """N35: a prefill on `lane` from decision `d` raised. The lane's history and points go (forget), and so does
        the stored point it started from: left in place, every later request sharing that prefix would pick it again,
        fail and go cold. Returns whether that point was dropped.
        - host: the point is a host image entry (where "host"): dropped (its image goes when no other point shares it;
          the image's other points stay).
        - lane: the point is this lane's own (where "lane:<lane>"): forget drops it with the lane's other points.
        - own: no stored point (the lane's live rows): forget drops the lane's points.
        A point that holds another lane's live rows (where "lane:<other>") is never dropped: lookups from this lane
        cannot reach it (HostStore._reachable), so it cannot be `d.entry`; checked anyway."""
        dropped = False
        e = d.entry
        if e is not None and e.kv is not None and e.point.where.startswith("lane:") and e.point.where != f"lane:{lane}":
            # N38: an image copied out of another lane's rows (copy / host mode): the image goes, the point stays that
            # lane's (its rows are not suspect: the failed pass ran on this lane)
            if e.pins == 0:
                self.store.detach_image(e)
                dropped = True
        elif e is not None and e.point.where in ("host", f"lane:{lane}"):
            k = next((k for k, v in self.store.entries.items() if v is e), None)
            if k is not None and e.pins == 0:
                self.store._drop(k)
                dropped = True
            elif k is None and e.point.where == f"lane:{lane}":
                dropped = True  # this lane's point, already dropped by prefill's failure cleanup (forget)
        self.forget(lane)
        return dropped

    # ---------------------------------------------------------------------------------------------- internals
    def _save(self, lane, keys: ChainKeys, h: int, kind: str, drafter_token, hidden: bool = False):
        k = keys.key(h)
        if (h, k) in self.store.entries:
            return
        gdp, nb = self.ops.save_gdp(lane)
        hid = None
        if hidden:
            hid, hb = self.ops.hidden(lane)
            nb += hb
        ok = self.store.put(Point(k, h, kind, f"lane:{lane}", drafter_token, bytes_host=nb), gdp, nb, hidden=hid)
        if ok:
            self.stats["saved"][kind] = self.stats["saved"].get(kind, 0) + 1

    def _copy_out(self, src: int, e) -> bool:
        """N38 copy mode: copy the KV rows [0, e.point.h) of lane `src` (which holds point `e`) to a host image, read
        only: `src` keeps running (a decode, or a prompt under way past h) and keeps its points; the image serves
        every point of `src` up to h (HostStore.attach_image). The chunks below `src`'s image mark are shared with
        the image it came from (N48 step 2), and `src`'s mark moves to the new image when that is higher (a later
        spill of `src` copies only the rows past it). False: the image does not fit (nothing attached)."""
        h = int(e.point.h)
        assert e.point.where == f"lane:{src}" and e.kv is None, (e.point.where, src)
        base = self.kv_mark(src)
        T = getattr(self.ops, "T", None)
        n0 = len(T.timings) if T is not None else 0
        kv = self.ops.save_kv(src, h) if base is None else self.ops.save_kv(src, h, base=base)
        if T is not None:  # the prefill log line's copies: the copy out apart from a spill of the taking lane
            T.timings[n0:] = [("kv_copy_d2h" if w == "kv_rows_d2h" else w, nb, s) for w, nb, s in T.timings[n0:]]
        if not self.store.attach_image(src, kv):
            return False
        self.stats["copies"] += 1
        self.stats["copy_rows"] += h
        mark = min(h, int(kv.rows)) // 32 * 32
        b = self.kv_base[src]
        if mark > 0 and (b is None or b[0].tensors is None or b[1] < mark):
            self.kv_base[src] = [kv, mark]
        return True

    def _kv_rewrite(self, lane: int, row: int):
        """rows >= row of the lane are (about to be) rewritten: its image mark drops to the 32-row tile holding row"""
        b = self.kv_base[lane]
        if b is not None:
            b[1] = min(b[1], max(0, int(row)) // 32 * 32)

    def kv_mark(self, lane: int):
        """(image, valid rows) the lane's caches share with a live host image, or None"""
        b = self.kv_base[lane]
        if b is None or b[0].tensors is None or b[1] <= 0:
            return None
        return b[0], b[1]

    def _drop_lane_above(self, lane: int, h: int):
        """KV rows >= h of the lane are about to be rewritten: its points past h go"""
        self._kv_rewrite(lane, h)
        st = self.store
        for k in [k for k, e in st.entries.items() if e.point.where == f"lane:{lane}" and e.point.h > h]:
            assert st.entries[k].pins == 0 or st.entries[k].kv is not None
            st.unlane(k)  # N38: a point with a copied-out image stays, as a host point

    def _spill_lane_above(self, lane: int, h: int):
        """N35: a lane-mode prefill keeps the lane's rows < h and rewrites the rest. The lane's points past h belong to
        the history it held (another conversation sharing the prefix up to h): spill them (one KV image of the rows up
        to the highest) instead of dropping them, as _release_lane does for a cold / host prefill. Without it two
        conversations sharing a prefix on one lane drop each other's deeper points every turn (post3 O1 chat ctx32k:
        start 8192 instead of 24576 / 32768, ~24k rows re-prefilled per turn)."""
        st = self.store
        above = [e for e in st.lane_points(lane) if e.point.h > h]
        if not above or not self.spill:
            return
        if all(e.kv is not None for e in above):  # N38: every one has a copied-out image already: no copy
            st.spill_lane(lane, None, above=h)
            return
        rows = max(e.point.h for e in above if e.kv is None)
        # N48: the image shares the chunks below the lane's mark with the image the lane came from (if any); after it
        # the lane's rows < h still equal the new image (they are kept), so the new image becomes the lane's base: a
        # switch back and forth between two conversations sharing a prefix copies only the rows past it
        base = self.kv_mark(lane)
        kv = self.ops.save_kv(lane, rows) if base is None else self.ops.save_kv(lane, rows, base=base)
        if st.spill_lane(lane, kv, above=h):
            self.stats["spills"] += 1
            self.kv_base[lane] = [kv, min(int(h), int(kv.rows)) // 32 * 32]

    def _release_lane(self, lane: int):
        """the lane takes another history: spill its points (one KV image) or drop them"""
        st = self.store
        mine = st.lane_points(lane)
        # no LaneState (end_turn dropped the continuation: overshoot without a snapshot, plain / ahead steps) still
        # leaves the points up to the prompt valid (_drop_lane_above(P) lowered the mark): spill them too
        if mine and all(e.kv is not None for e in mine):  # N38: all copied out already: to the host, no copy
            st.drop_lane(lane)
        elif mine and self.spill and max(e.point.h for e in mine) >= self.min_host:
            rows = max(e.point.h for e in mine if e.kv is None)
            base = self.kv_mark(lane)
            kv = self.ops.save_kv(lane, rows) if base is None else self.ops.save_kv(lane, rows, base=base)
            if st.spill_lane(lane, kv):
                self.stats["spills"] += 1
        else:
            st.drop_lane(lane)
        self.lanes[lane] = None
        self.kv_base[lane] = None  # the lane is about to be restored or reset


# ------------------------------------------------------------------------------------------------------ device ops


def serving_forbidden(m) -> bool:
    """tt/serving.open_serving(forbid=True) ran on `m` and close_serving did not: program-cache misses throw"""
    return bool((getattr(m, "serving", None) or {}).get("forbidden"))


class DeviceOps:
    """PrefixCache's device side for NC95Device lane states (tt/prefix_store.Transfers: whole tensors, blocking)."""

    def __init__(self, m, states, seg: int, transfers: Transfers | None = None):
        self.m, self.states, self.seg = m, list(states), seg
        self.T = transfers or Transfers(m.mesh, staging=getattr(m, "kv_staging", None))  # N48: row ranges when opened
        self.on_change = None  # callback(lane): a decoder's device-side inputs for the lane are stale

    def _changed(self, lane):
        if self.on_change is not None:
            self.on_change(lane)

    def save_gdp(self, lane):
        return self.T.save_gdp(gdp_states(self.m, self.states[lane]))

    def restore_gdp(self, lane, host):
        self.T.restore_gdp(host, gdp_states(self.m, self.states[lane]))
        self._changed(lane)

    def save_kv(self, lane, rows, base=None) -> KVImage:
        """base (N48 step 2): (image, valid rows) the lane's caches still equal below `valid`: its chunks there are
        shared, not copied"""
        return self.T.save_kv(dsa_states(self.m, self.states[lane]), rows, base=base)

    def restore_kv(self, lane, image: KVImage):
        st = self.states[lane]
        if getattr(self.m, "paged_shared_blocks", None):  # N54 S2: fresh blocks for the restored rows
            self.m.kv_finish(st)
            self.m.kv_grow(st, image.rows)
        self.T.restore_kv(image, dsa_states(self.m, st))
        self._changed(lane)

    def reset(self, lane):
        self.m.reset_state(self.states[lane])
        self._changed(lane)

    def set_pos(self, lane, pos):
        self.states[lane]["pos"] = int(pos)

    def hidden(self, lane):
        import ttnn

        t = ttnn.to_torch(ttnn.get_device_tensors(self.states[lane]["h_last"])[0]).float().reshape(-1).clone()
        return t, t.numel() * 4

    def mtp_row(self, lane, j, token, hidden):
        import ttnn

        g = self.m.mtp_row(self.states[lane], j, token, hidden, seg=self.seg)
        ttnn.deallocate(g)

    def rollback(self, lane, a):
        from models.demos.blackhole.nc95.tt.decode import commit_gdp

        sts = gdp_states(self.m, self.states[lane])
        settle(sts)  # N29: a pending folded commit is materialized first (as save_gdp / restore_gdp); snapshots stay
        # the decoders' own host-row commit (the gdp_commit program, warmed at the serving open: warm_rollback); the
        # eager per-state commit is refused while misses are forbidden (it would throw mid-way through the states)
        commit_gdp(sts, a, full=True, forbidden=serving_forbidden(self.m))
        self._changed(lane)

    def prefill(self, lane, tokens, mtp, params, hook, stop=None):
        # N29: an own continuation prefills on the lane's state as the last generation left it; when that generation's
        # end_turn saved no point (same history already stored) a folded commit is still pending, and GDP mix refuses
        # a pending state outside a folding verify. Settle it first (a no-op when nothing is pending).
        settle(gdp_states(self.m, self.states[lane]))
        self._changed(lane)
        h = None if hook is None else (lambda st, b: hook(b))
        return self.m.prefill(tokens, self.states[lane], seg=self.seg, mtp=mtp, params=params, hook=h, stop=stop)

    # ---- SP1: prompts in lockstep
    def pass_forms(self, P: int, start: int) -> tuple:
        from models.demos.blackhole.nc95.tt.model import plan_continue

        return tuple(p[3] for p in plan_continue(P, start, self.seg, self.m.cache_rows()))

    def prefill_group(self, jobs, mtp):
        """jobs: (lane, tokens, params, hook), as prefill's; [(first token, its place in their order)]"""
        out = []
        for lane, tokens, params, hook in jobs:
            settle(gdp_states(self.m, self.states[lane]))
            self._changed(lane)
            h = None if hook is None else (lambda st, b, hook=hook: hook(b))
            out.append({"tokens": tokens, "st": self.states[lane], "params": params, "hook": h})
        return self.m.prefill_group(out, self.seg, mtp)

    def keep_g_last(self, lane, g):
        self.m.keep_g_last(self.states[lane], g)
