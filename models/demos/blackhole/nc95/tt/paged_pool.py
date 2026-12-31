# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N54 stage 2, host part: one block pool shared by two streams (design: note "2026-12-25 - nc95 n54 paged pool
and four streams" §10). Imports no ttnn: the no-device tests drive all of it.

What differs from q38fn W16: there vLLM's KVCacheManager owns the block ids and the model only checks and mirrors them
(qwen38_vllm_batch.sync_blocks, qwen38_chain_mtp_lanes.check_lane_blocks). Here the model owns them, because a
finished stream's rows stay on the cards as a restore point (N34 / N48) that vLLM knows nothing about. vLLM only keeps
a token account (`get_max_tokens_all_users`); `vllm_budget` is the most that account may hold so that `ensure` never
runs dry (§10.6).

Holders. A block is held by live lanes (a stream on a table row) and by points (a finished stream's rows [0, rows), kept
for its own follow-up or a chat sharing its prefix). ref[b] counts the holders. A block with no holder is free; one held
only by points is idle. Rows of a block that a point covers are never written while the point holds it: a lane that
attaches a point at h shares the blocks below h's block, and copies h's block (rows below h) into a fresh one when
another holder covers rows past h in it (copy on write: `take_copies`, run by the caller before the next pass).

Clean / unclean. A point is clean when a host image holds all its rows (clean_rows == rows). `ensure` frees idle blocks
by evicting points, oldest first, clean ones first: a clean point's blocks are dropped (the point stays, on the host).
An unclean point is only evicted when nothing else is left; its rows are copied first (`spill`, synchronous, counted in
stats["sync_spill"] with its rows and seconds). Copies of unclean points are meant to happen off the hot path, in
pieces between steps (`spill_plan` / `mark_clean`), so the gates show sync_spill 0 in normal scenarios.

Idle lanes (coordinator, S2). vLLM's account counts running requests only, but a lane whose request ended keeps its
history (N34 / N48: the lane's KV for its own follow-up) and so its blocks. Such a lane is idle (`set_idle`, by the
serving backend at release); `ensure` / `admit` on a lane make it busy again (a running request, or a prompt under
way). When `ensure` falls short after the clean points, it takes the idle lane used longest ago: `release(lane)` (the
prefix cache's N48 path: the lane's points spilled to a host image, its history forgotten) and then the lane's blocks
go back (counted in stats["idle_release"] with its rows and seconds). A busy lane is never taken. With no idle lane, no
point and still short: PoolDry (vLLM's account, less the reserves, rules that out for running requests).

Step order (§10.4). All block changes for a step happen on the host between the previous step's read-back and the
next enqueue; one table flush (`TableMirror.flush`) then precedes the enqueue. `enqueue` refuses a dirty table, pending
copies or a lane whose blocks do not cover the rows the step writes; `ensure` / `admit` / `finish` refuse while a step
is in flight.
"""

from __future__ import annotations

import bisect
import time
from dataclasses import dataclass
from typing import Callable

from models.demos.blackhole.nc95.tt.paged import NULL, TABLE_ROWS, BlockPool, lbs_of

MAX_LANES = 4  # data structures: packed slots 0..3, one table row each
ENABLED_LANES = 4  # what the model wiring enables (N54 S3b: 3-4 packed lanes, user 2026-12-25 target configuration)
DEFAULT_LANES = 2  # a pool built without `lanes`


class PoolError(ValueError):
    pass


class PoolDry(RuntimeError):
    """ensure found no block to hand out even after evicting every point it may: the §10.6 budget was broken"""


# ---------------------------------------------------------------------------------------------- rows past vLLM


def spec_rows_ahead(k: int) -> int:
    """Rows past device_pos (exclusive) a speculative step at device_pos writes (tt/decode.SpecDecoder): target rows
    p..p+k, drafter rows p..p+k, then k-1 chain rows at p+a+1.. (a <= k accepted): up to p+2k-1."""
    return max(k + 1, 2 * k)


def decode_rows_past_vllm(k: int, queue: int | None = None) -> int:
    """Rows a decode step may write past vLLM's allocation for the request.

    vLLM, at a step whose input token sits at vpos with nd <= k drafts, allocates rows < vpos + 1 + nd + (k + 1) (the
    plugin's spec_lookahead_tokens: K + 1 for a model-owned drafter). The device's lane runs ahead of vpos by its commit
    queue: device_pos = vpos + len(queue), len(queue) <= k at a step (needs_step: nd >= len(queue); ride-along:
    len(queue) < R = k + 1), and the step verifies k drafts whatever nd is (device_drafts completes them). Worst case
    nd = 0 with a riding-along queue of k: rows < vpos + k + 2k against vLLM's vpos + k + 2.

    queue (N54 S3b packed lanes): the longest queue a lane steps with. Packed, every live speculating lane rides along
    while its queue is below 2R (tools/nc95_vllm_core, forced ride-along): queue = 2R - 1 = 2k + 1, so rows < vpos +
    queue + 2k against vpos + k + 2."""
    q = k if queue is None else int(queue)
    return max(0, (q + spec_rows_ahead(k)) - (k + 2))


def packed_queue(k: int) -> int:
    """the longest commit queue a packed lane steps with (forced ride-along below 2R, R = k + 1)"""
    return 2 * (k + 1) - 1


def max_pad(forms) -> int:
    """The most pad rows a prefill pass writes past the prompt: a tail of n rows runs as the smallest form >= n, and its
    ik tiles (pad rows zeroed) go through the table (dsa._write_rows_kvp)."""
    forms = sorted(int(f) for f in forms)
    gaps = [forms[0] - 1] + [b - a - 1 for a, b in zip(forms, forms[1:])]
    return max(gaps)


def stream_slack(bs: int, k: int, forms) -> int:
    """Rows one live stream may hold beyond vLLM's tokens for it: its last block's unused rows (< bs) plus the rows it
    writes past vLLM's allocation (prefill pad or decode lookahead, whichever is larger; the lookahead at the packed
    lanes' longest queue, which covers the 1-2 lane rule)."""
    return bs - 1 + max(max_pad(forms), decode_rows_past_vllm(k, packed_queue(k)))


def vllm_budget(nblocks: int, bs: int, streams: int, k: int, forms) -> int:
    """The largest vLLM token account (get_max_tokens_all_users) for which ensure never runs dry: the usable pool
    (block 0 is the null block) less each stream's slack. Soft reservations, shared prefixes and points (clean or
    not) need nothing here: reservations are free blocks, a shared prefix is counted by vLLM once per request, and a
    point's blocks are always reclaimable (unclean ones at the price of a synchronous copy)."""
    return (nblocks - 1) * bs - streams * stream_slack(bs, k, forms)


# ---------------------------------------------------------------------------------------------- pool


@dataclass(eq=False)
class PoolPoint:
    """A finished stream's rows [0, rows). ids: its blocks while resident on the cards (None once evicted: the host
    image holds it). clean_rows: rows a host image holds (N48: the image the lane came from, then the copies made since)."""

    pid: int
    ids: list | None
    rows: int
    clean_rows: int = 0
    last_use: int = 0
    pins: int = 0

    @property
    def clean(self) -> bool:
        return self.clean_rows >= self.rows

    @property
    def resident(self) -> bool:
        return self.ids is not None


class SharedBlockPool:
    """Block ids for up to MAX_LANES lanes on one pool, plus idle points (module docstring).

    nblocks: pool blocks including the null block 0. lane_rows: the most rows one lane may cover (its table width).
    reserve: blocks after each live lane's last one that other lanes avoid while anything else is free (soft
    reservation). spill(point, lo, hi) -> None: copy rows [lo, hi) of an unclean point to the host now (the sync path).
    release(lane) -> rows | None: an idle lane's history to the host (or dropped) before its blocks go back; rows: the
    rows copied (stats); None = no callback: the history is dropped (nothing on the host refers to its blocks)."""

    row = BlockPool.row
    runs = BlockPool.runs

    def __init__(self, nblocks: int, bs: int, lane_rows: int, *, lanes: int = DEFAULT_LANES, reserve: int = 4,
                 spill: Callable | None = None, release: Callable | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        lbs_of(bs)
        if not 1 <= lanes <= MAX_LANES:
            raise PoolError(f"nc95 paged: {lanes} lanes on one pool (the data structures hold up to {MAX_LANES})")
        if nblocks < 2:
            raise PoolError("nc95 paged: a pool needs the null block and one more")
        self.nblocks, self.bs, self.lane_rows, self.max_lanes = int(nblocks), int(bs), int(lane_rows), int(lanes)
        self.reserve, self.spill, self.release, self.clock = int(reserve), spill, release, clock
        self.free: list[int] = list(range(1, self.nblocks))
        self.ref = [0] * self.nblocks
        self.lanes: dict[int, list[int]] = {}
        self.base: dict[int, int] = {}  # a lane writes rows >= base (its attach row)
        self.gen: dict[int, int] = {}  # bumped at every admit / finish of the lane (TableMirror's moved-block check)
        self.points: dict[int, PoolPoint] = {}
        self.idle: dict[int, int] = {}  # live lanes with no running request -> tick when they went idle
        self.run_lengths: list[int] = []  # blocks per extent of every finished stream (the order real use produces)
        self.copies: list[tuple[int, int, int]] = []  # (src block, dst block, rows): copy on write, before the next pass
        self.in_flight = False
        self.dirty = True
        self._tick = 0
        self._pid = 0
        self.stats = {"ensure": 0, "grown": 0, "admits": 0, "finishes": 0, "cow": 0, "evict_clean": 0,
                      "sync_spill": 0, "sync_spill_rows": 0, "sync_spill_s": 0.0, "dropped_unclean": 0, "dry": 0,
                      "soft_taken": 0, "extent_breaks": 0, "trickle_rows": 0, "idle_release": 0,
                      "idle_release_blocks": 0, "idle_release_rows": 0, "idle_release_s": 0.0}

    # -- views
    @property
    def width_blocks(self) -> int:
        return -(-self.lane_rows // self.bs)

    def table_rows(self, width: int) -> list[list[int]]:
        return BlockPool.table_rows(self, width)

    def live_blocks(self) -> set:
        return {b for ids in self.lanes.values() for b in ids}

    def idle_blocks(self, clean: bool | None = None) -> set:
        """blocks held by points only (clean=True: only by clean unpinned points, i.e. droppable now; False: held by
        at least one unclean or pinned point)"""
        live = self.live_blocks()
        held: dict[int, bool] = {}
        for p in self.points.values():
            if p.ids is None:
                continue
            ok = p.clean and p.pins == 0
            for b in p.ids:
                if b not in live:
                    held[b] = held.get(b, True) and ok
        if clean is None:
            return set(held)
        return {b for b, ok in held.items() if ok == clean}

    def idle_lane_blocks(self, but: int | None = None) -> set:
        """blocks that go back when every idle lane (but `but`) is released: held by idle lanes and no other holder"""
        out = set()
        for lane in self.idle:
            if lane != but:
                out |= {b for b in self.lanes[lane] if self.ref[b] == 1}
        return out

    def available(self, clean_only: bool = True) -> int:
        """blocks ensure can hand out without a synchronous copy (clean_only) or at all (idle lanes included)"""
        idle = self.idle_blocks(True if clean_only else None)
        if not clean_only:
            pinned = {b for p in self.points.values() if p.ids is not None and p.pins for b in p.ids}
            idle = (idle - pinned) | self.idle_lane_blocks()
        return len(self.free) + len(idle)

    def admission(self, rows: int, attach: tuple | None = None) -> dict:
        """What a request of `rows` rows (attached at (point, h) or cold) needs against what is there: free blocks,
        clean idle blocks (droppable), unclean idle blocks (a synchronous copy each), and the shortfall that would
        need such a copy."""
        have = 0
        if attach is not None:
            have = attach[1] // self.bs  # full blocks shared with the point
        need = max(0, -(-rows // self.bs) - have)
        free, clean = len(self.free), len(self.idle_blocks(True))
        unclean = len(self.idle_blocks(False))
        return {"need": need, "free": free, "clean": clean, "unclean": unclean,
                "idle_lanes": len(self.idle_lane_blocks()), "sync_short": max(0, need - free - clean)}

    # -- placement
    def _reserved_by_other(self, b: int, lane: int | None) -> bool:
        for m, ids in self.lanes.items():
            if m != lane and ids and ids[-1] < b <= ids[-1] + self.reserve:
                return True
        return False

    def _free_runs(self, lane: int | None) -> list[tuple[int, int]]:
        """(start, length) of free runs, other lanes' reservations cut out"""
        runs, start, n = [], None, 0
        for b in self.free + [None]:
            ok = b is not None and not self._reserved_by_other(b, lane)
            if ok and start is not None and b == start + n:
                n += 1
                continue
            if start is not None:
                runs.append((start, n))
            start, n = (b, 1) if ok else (None, 0)
        return runs

    def _is_free(self, b: int) -> bool:
        i = bisect.bisect_left(self.free, b)
        return i < len(self.free) and self.free[i] == b

    def _choose(self, lane: int) -> int:
        ids = self.lanes.get(lane, [])
        if ids and self._is_free(ids[-1] + 1):
            return ids[-1] + 1  # the lane's own extent (its reservation)
        runs = self._free_runs(lane)
        if runs:
            start, n = max(runs, key=lambda r: (r[1], -r[0]))
            ends = [m_ids[-1] for m, m_ids in self.lanes.items() if m != lane and m_ids]
            if n > 1 and any(e < start <= e + self.reserve + 1 for e in ends):
                start += n // 2  # the run is another lane's growth room: start half-way into it
            if ids:
                self.stats["extent_breaks"] += 1
            return start
        self.stats["soft_taken"] += 1
        return self.free[0]

    def _take(self, lane: int) -> int:
        if not self.free:
            raise PoolDry("nc95 paged: no free block")
        b = self._choose(lane)
        self.free.remove(b)
        self.ref[b] += 1
        return b

    def _put(self, b: int):
        self.ref[b] -= 1
        assert self.ref[b] >= 0, b
        if self.ref[b] == 0:
            bisect.insort(self.free, b)

    # -- reclaim
    def _gain(self, p: PoolPoint) -> int:
        return sum(1 for b in p.ids if self.ref[b] == 1)

    def evict(self, p: PoolPoint):
        """the point's blocks off the cards (it must be clean, or the caller accepts losing it)"""
        assert p.pins == 0 and p.ids is not None
        for b in p.ids:
            self._put(b)
        p.ids = None
        self.dirty = True

    def drop(self, p: PoolPoint):
        """forget the point (host image too: the caller's store drops its entry)"""
        if p.ids is not None:
            self.evict(p)
        self.points.pop(p.pid, None)

    def _reclaim(self, n: int, lane: int | None = None):
        """make len(free) >= n for `lane` (the lane being served): evict clean points (oldest first, those that free a
        block first), then release idle lanes (longest idle first; never `lane`, never a busy lane), then unclean
        points (synchronous copy)"""
        while len(self.free) < n:
            cands = [p for p in self.points.values() if p.ids is not None and p.pins == 0]
            cands.sort(key=lambda p: (not p.clean, self._gain(p) == 0, p.last_use))
            idle = sorted((t, l) for l, t in self.idle.items() if l != lane)
            if idle and (not cands or not cands[0].clean):
                # N38 soak: why this lane (logged with the release: the blocks needed, free, idle lanes oldest first)
                self.last_reclaim = {"need": int(n), "free": len(self.free), "idle": [l for _, l in idle], "for": lane}
                try:
                    self._release_idle(idle[0][1])
                finally:
                    self.last_reclaim = None
                continue
            if not cands:
                self.stats["dry"] += 1
                busy = sorted(set(self.lanes) - set(self.idle))
                raise PoolDry(f"nc95 paged: {n} blocks needed, {len(self.free)} free and nothing left to reclaim "
                              f"(busy lanes {busy} hold {len(self.live_blocks())} of {self.nblocks - 1}; no idle lane, "
                              "no point)")
            p = cands[0]
            if not p.clean:
                if self.spill is None:
                    self.stats["dropped_unclean"] += 1
                    self.drop(p)
                    continue
                t0 = self.clock()
                self.spill(p, p.clean_rows, p.rows)
                self.stats["sync_spill"] += 1
                self.stats["sync_spill_rows"] += p.rows - p.clean_rows
                self.stats["sync_spill_s"] += self.clock() - t0
                p.clean_rows = p.rows
            else:
                self.stats["evict_clean"] += 1
            self.evict(p)

    def _release_idle(self, lane: int):
        """an idle lane's history goes (release callback: to the host, or dropped), then its blocks"""
        nb = len(self.lanes[lane])
        t0 = self.clock()
        rows = self.release(lane) if self.release is not None else None
        if lane not in self.lanes or lane not in self.idle:
            raise PoolError(f"nc95 paged: the release of idle lane {lane} changed its stream")
        self.finish(lane)
        self.stats["idle_release"] += 1
        self.stats["idle_release_blocks"] += nb
        self.stats["idle_release_rows"] += int(rows or 0)
        self.stats["idle_release_s"] += self.clock() - t0

    # -- lanes
    def set_idle(self, lane: int):
        """the lane's request ended; its blocks hold its history (reclaimable: _reclaim). ensure / admit on it, or
        set_busy, make it busy again."""
        if lane not in self.lanes:
            raise PoolError(f"nc95 paged: set_idle on lane {lane} with no stream")
        self._tick += 1
        self.idle[lane] = self._tick

    def set_busy(self, lane: int):
        """a request runs on the lane (from its prefill's start: a prompt under way is busy too)"""
        self.idle.pop(lane, None)

    def _idle(self, what: str):
        if self.in_flight:
            raise PoolError(f"nc95 paged: {what} while a step is in flight (block changes go between read-back and "
                            "the next enqueue)")

    def _others_cover_past(self, b: int, h: int) -> bool:
        if any(b in ids for ids in self.lanes.values()):
            return True
        return any(p.ids is not None and b in p.ids and p.rows > h for p in self.points.values())

    def admit(self, lane: int, attach: tuple | None = None) -> list[int]:
        """A stream takes `lane`, cold or attached at (point, h): it shares the point's blocks below h's block and owns
        the rest; h's block is shared when no other holder covers rows past h in it, else copied (rows below h)."""
        self._idle("admit")
        if not 0 <= lane < self.max_lanes or lane >= TABLE_ROWS:
            raise PoolError(f"nc95 paged: lane {lane} outside the pool's {self.max_lanes} lanes")
        if lane in self.lanes:
            raise PoolError(f"nc95 paged: lane {lane} is live")
        self.idle.pop(lane, None)
        ids: list[int] = []
        h = 0
        if attach is not None:
            p, h = attach
            h = int(h)
            if p.ids is None:
                raise PoolError(f"nc95 paged: point {p.pid} is not on the cards")
            if not 0 <= h <= p.rows:
                raise PoolError(f"nc95 paged: attach at {h} outside point {p.pid}'s {p.rows} rows")
            self._tick += 1
            p.last_use = self._tick
            p.pins += 1
            try:
                full = h // self.bs
                for b in p.ids[:full]:
                    self.ref[b] += 1
                    ids.append(b)
                if h % self.bs:
                    src = p.ids[full]
                    if self._others_cover_past(src, h):
                        self.lanes[lane] = ids  # placement next to the shared run
                        if not self.free:
                            self._reclaim(1, lane)
                        dst = self._take(lane)
                        self.copies.append((src, dst, h - full * self.bs))
                        self.stats["cow"] += 1
                        ids.append(dst)
                    else:
                        self.ref[src] += 1
                        ids.append(src)
            except Exception:
                for b in ids:
                    self._put(b)
                self.lanes.pop(lane, None)
                raise
            finally:
                p.pins -= 1
        self.lanes[lane] = ids
        self.base[lane] = h
        self.gen[lane] = self.gen.get(lane, 0) + 1
        self.dirty = True
        self.stats["admits"] += 1
        return list(ids)

    def _holders(self, b: int) -> list:
        return [p for p in self.points.values() if p.ids is not None and b in p.ids]

    def ensure(self, lane: int, end: int) -> list[int]:
        """the lane's blocks cover logical rows < end (before the pass / step that writes them is enqueued)"""
        self._idle("ensure")
        if lane not in self.lanes:
            raise PoolError(f"nc95 paged: ensure on lane {lane} with no stream")
        if end > self.lane_rows:
            raise PoolError(f"nc95 paged: lane {lane} rows {end} past its {self.lane_rows}")
        self.stats["ensure"] += 1
        self.idle.pop(lane, None)  # a lane that grows runs a request
        ids = self.lanes[lane]
        n = -(-int(end) // self.bs) - len(ids)
        new = []
        if n > 0:
            if len(self.free) < n:
                self._reclaim(n, lane)
            for _ in range(n):
                b = self._take(lane)
                ids.append(b)
                new.append(b)
            self.stats["grown"] += n
            self.dirty = True
        return new

    def covers(self, lane: int, p: int, rows: int) -> bool:
        """q38fn check_lane_blocks: rows [p, p + rows) of the lane have blocks"""
        return -(-(int(p) + int(rows)) // self.bs) <= len(self.lanes.get(lane, ()))

    def finish(self, lane: int, rows: int | None = None, clean_rows: int = 0) -> PoolPoint | None:
        """The lane's stream ended. rows None: nothing kept (release). Else its rows [0, rows) become a point (an idle
        holder of the blocks below rows); the lane's other blocks go back to the free list. clean_rows: rows a host
        image already holds (N48's kv_mark)."""
        self._idle("finish")
        if lane not in self.lanes:
            raise PoolError(f"nc95 paged: finish on lane {lane} with no stream")
        if any(d in self.lanes[lane] for _, d, _ in self.copies):
            raise PoolError(f"nc95 paged: lane {lane} finished with its copy on write not run")
        if rows is not None and -(-int(rows) // self.bs) > len(self.lanes[lane]):
            raise PoolError(f"nc95 paged: lane {lane} keeps {rows} rows on {len(self.lanes[lane])} blocks")
        ids = self.lanes.pop(lane)
        if len(self.run_lengths) < 4096:
            self.run_lengths.extend(self.runs_of(ids))
        self.base.pop(lane, None)
        self.idle.pop(lane, None)
        self.gen[lane] = self.gen.get(lane, 0) + 1
        point = None
        if rows is not None and rows > 0:
            nb = -(-int(rows) // self.bs)
            self._pid += 1
            self._tick += 1
            point = PoolPoint(self._pid, list(ids[:nb]), int(rows), min(int(clean_rows), int(rows)), self._tick)
            for b in point.ids:
                self.ref[b] += 1
            self.points[point.pid] = point
        for b in ids:
            self._put(b)
        self.dirty = True
        self.stats["finishes"] += 1
        return point

    def move(self, src: int, dst: int):
        """Packed slots: the stream on table row `src` moves to the free row `dst` (the last live slot filling the
        place of one that left). Host side only: its ids, attach row and both rows' generations; the caller moves the
        per-lane device state (GDP, small K / V) with it and flushes the table before the next step."""
        self._idle("move")
        if src not in self.lanes or dst in self.lanes or not 0 <= dst < self.max_lanes:
            raise PoolError(f"nc95 paged: move of lane {src} to {dst} (live {sorted(self.lanes)})")
        if any(d in self.lanes[src] for _, d, _ in self.copies):
            raise PoolError(f"nc95 paged: lane {src} moved with its copy on write not run")
        self.lanes[dst] = self.lanes.pop(src)
        self.base[dst] = self.base.pop(src)
        if src in self.idle:
            self.idle[dst] = self.idle.pop(src)
        for l in (src, dst):
            self.gen[l] = self.gen.get(l, 0) + 1
        self.dirty = True

    def swap(self, a: int, b: int):
        """N54 S3b packed slots: the streams on table rows `a` and `b` trade rows (either may hold none: then it is a
        move). Host side only, as `move`: ids, attach rows, idle ticks and both rows' generations; the caller swaps the
        per-lane device state with them and flushes the table before the next step."""
        self._idle("swap")
        for x in (a, b):
            if not 0 <= x < self.max_lanes:
                raise PoolError(f"nc95 paged: swap of lanes {a} and {b} (pool lanes {self.max_lanes})")
        if a == b:
            return
        moving = {x for x in (a, b) if x in self.lanes}
        if any(d in self.lanes[x] for x in moving for _, d, _ in self.copies):
            raise PoolError(f"nc95 paged: lanes {a} / {b} swapped with a copy on write not run")
        for d in (self.lanes, self.base, self.idle):
            va, vb = d.pop(a, None), d.pop(b, None)
            if va is not None:
                d[b] = va
            if vb is not None:
                d[a] = vb
        for x in (a, b):
            self.gen[x] = self.gen.get(x, 0) + 1
        self.stats["swaps"] = self.stats.get("swaps", 0) + 1
        self.dirty = True

    def take_copies(self) -> list[tuple[int, int, int]]:
        """the pending copy-on-write jobs (src block, dst block, rows from the block start): the caller runs them
        on CQ 0 before the next pass"""
        out, self.copies = self.copies, []
        return out

    # -- trickle copies of unclean points (off the hot path)
    def spill_plan(self, max_rows: int) -> tuple | None:
        """the next piece to copy to the host: (point, lo, hi) of the oldest unclean resident point, or None"""
        cands = [p for p in self.points.values() if p.ids is not None and not p.clean]
        if not cands:
            return None
        p = min(cands, key=lambda q: q.last_use)
        return p, p.clean_rows, min(p.rows, p.clean_rows + int(max_rows))

    def mark_clean(self, p: PoolPoint, rows: int):
        if rows < p.clean_rows or rows > p.rows:
            raise PoolError(f"nc95 paged: point {p.pid} clean rows {p.clean_rows} -> {rows} (of {p.rows})")
        self.stats["trickle_rows"] += rows - p.clean_rows
        p.clean_rows = int(rows)

    # -- step order
    def enqueue(self, mirror: "TableMirror", writes: dict | None = None):
        """a step / pass is about to be enqueued: the table must be flushed, copies run, and every lane in `writes`
        ({lane: end row exclusive}) covered (q38fn sync_blocks' "has N blocks")"""
        if self.in_flight:
            raise PoolError("nc95 paged: a step enqueued before the previous one was read back")
        if self.copies:
            raise PoolError(f"nc95 paged: {len(self.copies)} copies on write not run before the step")
        if self.dirty or mirror.stale(self):
            raise PoolError("nc95 paged: the table was not flushed before the step")
        for lane, end in (writes or {}).items():
            have = len(self.lanes.get(lane, ()))
            if -(-int(end) // self.bs) > have:
                raise PoolError(f"nc95 paged: lane {lane} has {have} blocks, the step writes rows < {end}")
        self.in_flight = True

    def read_back(self):
        if not self.in_flight:
            raise PoolError("nc95 paged: read-back with no step in flight")
        self.in_flight = False

    # -- invariants
    @staticmethod
    def runs_of(ids) -> list[int]:
        """lengths of the runs of consecutive block ids in a lane's list"""
        out = []
        for i, b in enumerate(ids):
            if i and b == ids[i - 1] + 1:
                out[-1] += 1
            else:
                out.append(1)
        return out

    def extent_summary(self) -> dict:
        """blocks per extent over finished streams and the live lanes: count, median, shortest, longest"""
        r = list(self.run_lengths) + [x for ids in self.lanes.values() for x in self.runs_of(ids)]
        if not r:
            return {"runs": 0}
        r.sort()
        return {"runs": len(r), "median": r[len(r) // 2], "min": r[0], "max": r[-1],
                "single_block_runs": sum(1 for x in r if x == 1)}

    def extents(self, lane: int) -> int:
        """runs of consecutive block ids in the lane's list"""
        ids = self.lanes.get(lane, [])
        return sum(1 for i, b in enumerate(ids) if i == 0 or b != ids[i - 1] + 1)

    def check(self):
        """every structural invariant (raises AssertionError): refcounts, free list, the null block, the lanes' limits,
        and W50's (no block a live lane writes is held by another lane or by a point covering rows the lane writes)"""
        count = [0] * self.nblocks
        for ids in self.lanes.values():
            for b in ids:
                count[b] += 1
        for p in self.points.values():
            assert 0 <= p.clean_rows <= p.rows, p
            if p.ids is not None:
                assert len(p.ids) == -(-p.rows // self.bs), p
                for b in p.ids:
                    count[b] += 1
        assert count == self.ref, "refcounts"
        assert count[NULL] == 0 and NULL not in self.free, "null block"
        assert self.free == sorted(set(self.free)), "free list"
        held = {b for b in range(1, self.nblocks) if count[b]}
        assert not held & set(self.free) and held | set(self.free) == set(range(1, self.nblocks)), "free / held"
        assert len(self.lanes) <= self.max_lanes
        assert set(self.idle) <= set(self.lanes), "idle lanes"
        for lane, ids in self.lanes.items():
            assert len(ids) <= self.width_blocks, (lane, len(ids))
            assert len(set(ids)) == len(ids), lane
            h = self.base[lane]
            for j in range(h // self.bs, len(ids)):
                b = ids[j]
                for m, other in self.lanes.items():
                    assert m == lane or b not in other, f"lanes {lane} and {m} share writable block {b}"
                for p in self._holders(b):
                    assert p.rows <= h, f"lane {lane} writes block {b} under point {p.pid} (rows {p.rows} > {h})"


# ---------------------------------------------------------------------------------------------- table


class TableMirror:
    """The table's host mirror: one write per flush, only when a row changed (q38fn Qwen38QSALaneTable). A live lane's
    entries never change between two flushes of the same stream (q38fn sync_blocks: "moved lane N's blocks").
    write(rows): the device upload (Pools: copy_host_to_device_tensor on CQ 0)."""

    def __init__(self, width: int, write: Callable[[list], None]):
        self.width, self.write = int(width), write
        self.rows: list | None = None
        self.lanes: dict = {}  # the pool's lanes that `rows` stands for (a copy)
        self.gens: dict = {}
        self.uploads = 0

    def stale(self, pool) -> bool:
        return self.rows != pool.table_rows(self.width)

    def flush(self, pool) -> bool:
        if getattr(pool, "in_flight", False):
            raise PoolError("nc95 paged: table flush while a step is in flight")
        gens = dict(getattr(pool, "gen", {}))
        # table_rows reads nothing of the pool but `lanes`: the same lists give the same rows, which needn't be built
        rows = self.rows
        if rows is None or pool.lanes != self.lanes:
            rows = pool.table_rows(self.width)
        lanes = {lane: list(ids) for lane, ids in pool.lanes.items()} if rows is not self.rows else self.lanes
        if rows == self.rows:
            if hasattr(pool, "dirty"):
                pool.dirty = False
            self.lanes, self.gens = lanes, gens
            return False
        if self.rows is not None:
            for lane in getattr(pool, "lanes", {}):
                if lane in self.gens and gens.get(lane) == self.gens[lane]:
                    old = [b for b in self.rows[lane] if b != NULL]
                    if rows[lane][: len(old)] != old:
                        raise PoolError(f"nc95 paged: moved lane {lane}'s blocks {old} -> "
                                        f"{[b for b in rows[lane] if b != NULL]}")
        self.write(rows)
        self.rows, self.lanes, self.gens = rows, lanes, gens
        self.uploads += 1
        if hasattr(pool, "dirty"):
            pool.dirty = False
        return True
