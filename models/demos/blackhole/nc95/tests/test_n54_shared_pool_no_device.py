# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 stage 2's host part (tt/paged_pool.py): one block pool shared by two streams.

Ported from q38fn W16 first (each names the q38fn test it ports), then nc95's own: the step order, placement, copy on
write, the null block, and the property test that drives a model of vLLM's admission with `vllm_budget` and shows that
`ensure` never runs dry. A FakeKV stands for the pools: every write goes through the lane's table, and every read-back
of a lane or a point must equal what that stream wrote. Imports no ttnn."""

import random

import pytest

from models.demos.blackhole.nc95.tt import paged as P
from models.demos.blackhole.nc95.tt import paged_pool as S

BS = 64
FORMS = (32, 64, 128, 256)  # small stand-ins for prefill_forms (max pad 127)
K = 2


class FakeKV:
    """The pools as one row array: lanes write through the pool's table, copies on write copy block rows."""

    def __init__(self, pool):
        self.pool = pool
        self.rows = [0] * (pool.nblocks * pool.bs)

    def write(self, lane, g, v):
        self.rows[self.pool.row(lane, g)] = v

    def read(self, lane, g):
        return self.rows[self.pool.row(lane, g)]

    def read_point(self, p, g):
        return self.rows[p.ids[g // self.pool.bs] * self.pool.bs + g % self.pool.bs]

    def copies(self):
        bs = self.pool.bs
        for src, dst, n in self.pool.take_copies():
            self.rows[dst * bs : dst * bs + n] = self.rows[src * bs : src * bs + n]

    def null_zero(self):
        return not any(self.rows[: self.pool.bs])


def form_of(n):
    return next(f for f in FORMS if f >= n)


class Stream:
    """One request's device side: its reference rows (what it wrote) and the step order around every pass."""

    def __init__(self, pool, mirror, kv, lane, tag, attach=None, ref=None):
        self.pool, self.mirror, self.kv, self.lane, self.tag = pool, mirror, kv, lane, tag
        pool.admit(lane, attach)
        kv.copies()
        self.h = 0 if attach is None else attach[1]
        self.ref = {g: v for g, v in (ref or {}).items() if g < self.h}
        self.pos = self.h

    def run(self, end, rows):
        """one pass / step: ensure, flush, enqueue, write `rows` ({logical row: value}), read back"""
        self.pool.ensure(self.lane, end)
        self.kv.copies()
        self.mirror.flush(self.pool)
        self.pool.enqueue(self.mirror, {self.lane: end})
        for g, v in rows.items():
            assert g >= self.h, (g, self.h)
            self.kv.write(self.lane, g, v)
            self.ref[g] = v
        self.pool.read_back()

    def prefill(self, P_, chunk=128):
        a = self.h // 32 * 32
        start = self.h
        while start < P_:
            n = min(chunk, P_ - a)
            f = form_of(n)
            rows = {g: (self.tag, g) for g in range(start, a + n)}
            rows.update({g: 0 for g in range(a + n, a + f)})  # pad rows: zero ik rows through the table
            self.run(a + f, rows)
            a, start = a + n, a + n
        self.pos = P_

    def step(self, device_pos, lo=None):
        """a spec step at device_pos; lo: also (re)write rows from lo (the queued rows between vLLM's view and
        device_pos, written by earlier steps on the cards)"""
        end = device_pos + S.spec_rows_ahead(K)
        self.run(end, {g: (self.tag, g, "d") for g in range(device_pos if lo is None else lo, end)})
        self.pos = device_pos

    def verify(self):
        for g, v in self.ref.items():
            assert self.kv.read(self.lane, g) == v, (self.tag, g)


def new_pool(nblocks=24, lane_rows=1024, **kw):
    pool = S.SharedBlockPool(nblocks, BS, lane_rows, **kw)
    uploads = []
    mirror = S.TableMirror(P.table_width(pool.width_blocks), uploads.append)
    return pool, mirror, FakeKV(pool), uploads


# ------------------------------------------------------------------------------------- ported from q38fn W16


def test_lane_table_rows_are_the_lanes_ids_and_null_elsewhere():
    """q38fn test_lanes_pool: test_no_device_lane_table_rows_are_the_lanes_ids_and_null_elsewhere"""
    pool, mirror, kv, uploads = new_pool()
    pool.admit(0)
    pool.ensure(0, 2 * BS)
    pool.admit(1)
    pool.ensure(1, 1)
    rows = pool.table_rows(16)
    assert rows[0][:3] == pool.lanes[0] + [P.NULL] and rows[1][:2] == pool.lanes[1] + [P.NULL]
    assert all(r == [P.NULL] * 16 for r in rows[2:]) and len(rows) == P.TABLE_ROWS
    with pytest.raises(S.PoolError, match="past its"):
        pool.ensure(0, 1024 + 1)
    with pytest.raises(S.PoolError, match="outside the pool's 2 lanes"):
        pool.admit(2)
    with pytest.raises(S.PoolError, match="hold up to 4"):
        S.SharedBlockPool(8, BS, 512, lanes=5)
    # N54 S3b: the model wiring enables the 4 lanes the data structures hold (packed lanes)
    assert S.SharedBlockPool(8, BS, 512, lanes=4).max_lanes == 4 and S.ENABLED_LANES == 4


def test_lane_table_mirror_uploads_only_a_changed_row():
    """q38fn test_lanes_pool: test_no_device_lane_table_mirror_uploads_only_a_changed_row"""
    pool, mirror, kv, uploads = new_pool()
    pool.admit(0)
    pool.ensure(0, 10)
    assert mirror.flush(pool) and len(uploads) == 1 and uploads[-1][0][0] == pool.lanes[0][0]
    assert not mirror.flush(pool) and len(uploads) == 1  # unchanged: no upload
    pool.admit(1)
    pool.ensure(1, 10)
    pool.ensure(0, BS + 1)  # two rows changed: still one upload
    assert mirror.flush(pool) and len(uploads) == 2 and mirror.uploads == 2
    assert uploads[-1][0][:2] == pool.lanes[0] and uploads[-1][1][0] == pool.lanes[1][0]
    pool.finish(1)
    assert mirror.flush(pool) and uploads[-1][1] == [P.NULL] * mirror.width  # a released row is null


def test_block_allocator_claims_releases_and_forks():
    """q38fn test_lanes_pool: test_no_device_block_allocator_claims_releases_and_forks (fork_plan: share the full
    pages, copy the rest) as nc95's attach: full blocks below h shared, h's block copied when another holder covers
    rows past h, fresh blocks past it; everything back on the free list at the end"""
    pool, mirror, kv, _ = new_pool(nblocks=12, lane_rows=8 * BS)
    pool.admit(0)
    pool.ensure(0, 3 * BS + 1)  # 4 blocks
    a = list(pool.lanes[0])
    assert a == [1, 2, 3, 4] and P.NULL not in a
    pa = pool.finish(0, 3 * BS + 1)
    assert pa.ids == a
    pool.admit(1, (pa, 2 * BS + 5))  # keeps rows below 2*BS+5: blocks 0, 1 shared, block 2 copied
    forked = list(pool.lanes[1])
    assert forked[:2] == a[:2] and forked[2] not in a and len(forked) == 3
    assert pool.copies == [(a[2], forked[2], 5)]
    kv.copies()
    pool.ensure(1, 6 * BS)  # a longer continuation: fresh blocks past the copy
    assert set(pool.lanes[1][3:]).isdisjoint(a) and len(pool.lanes[1]) == 6
    pool.check()
    pool.admit(0)
    pool.ensure(0, 5 * BS)  # 11 usable, 3 free: the unclean point (no spill callback) is dropped for its 2 own blocks
    assert pool.stats["dropped_unclean"] == 1 and pa.pid not in pool.points
    with pytest.raises(S.PoolDry):
        pool.ensure(0, 6 * BS)  # nothing left to evict
    assert pool.stats["dry"] == 1
    pool.finish(0)
    pool.finish(1)
    pool.check()
    assert pool.free == list(range(1, 12))


def test_paged_lanes_rows_follow_the_pool():
    """q38fn test_lanes_pool: test_no_device_paged_lanes_rows_follow_vllms_table (rows follow the allocator; one
    upload at the admissions, one when a table grows, none otherwise; a finished lane's row is null before the next
    replay; a newcomer takes the freed blocks; every lane reads back what it wrote)"""
    pool, mirror, kv, uploads = new_pool(nblocks=10, lane_rows=8 * BS)
    a = Stream(pool, mirror, kv, 0, "a")
    b = Stream(pool, mirror, kv, 1, "b")
    a.prefill(BS - 8, chunk=32)
    b.prefill(23, chunk=32)
    n0 = len(uploads)
    flushes = []
    for i in range(8):
        a.step(BS - 8 + i)  # crosses into a's second block at its 5th step (rows < pos + 4)
        b.step(23 + i)
        flushes.append(len(uploads) - n0)
    assert len(pool.lanes[0]) == 2 and flushes[0] == 0 and flushes[-1] == 1
    a.verify()
    b.verify()
    freed = set(pool.lanes[1])
    pool.finish(1)
    a.step(BS + 1)
    assert mirror.rows[1] == [P.NULL] * mirror.width  # b's row null before the next step
    c = Stream(pool, mirror, kv, 1, "c")
    c.prefill(30, chunk=32)
    assert freed <= set(pool.free) | set(pool.lanes[1]) and not set(pool.lanes[1]) & set(pool.lanes[0])
    for i in range(4):
        c.step(30 + i)
        a.step(BS + 2 + i)
    a.verify()
    c.verify()
    pool.check()


def test_paged_lanes_refuse_moved_or_short_tables():
    """q38fn test_lanes_pool: test_no_device_paged_lanes_refuse_moved_or_short_tables"""
    pool, mirror, kv, _ = new_pool()
    a = Stream(pool, mirror, kv, 0, "a")
    a.prefill(40, chunk=64)
    pool.lanes[0][0] = pool.free.pop()  # a block moved under the live stream
    with pytest.raises(S.PoolError, match="moved lane 0's blocks"):
        mirror.flush(pool)
    pool, mirror, kv, _ = new_pool()
    a = Stream(pool, mirror, kv, 0, "a")
    a.prefill(BS - 4, chunk=64)  # one block
    mirror.flush(pool)
    with pytest.raises(S.PoolError, match="has 1 blocks"):
        pool.enqueue(mirror, {0: BS + 2})  # no ensure: the step's rows past the block
    pool.ensure(0, BS + 4)
    with pytest.raises(S.PoolError, match="not flushed"):
        pool.enqueue(mirror, {0: BS + 4})


def test_paged_chain_prefix_reuse_only_while_its_blocks_hold_it():
    """q38fn test_lanes_pool: test_no_device_paged_chain_prefix_reuse_only_while_its_blocks_hold_it. Here a point's
    blocks are never handed to another lane while the point holds them; once evicted, the point cannot be attached."""
    pool, mirror, kv, _ = new_pool(nblocks=6, lane_rows=8 * BS)
    a = Stream(pool, mirror, kv, 0, "a")
    a.prefill(2 * BS + 10, chunk=128)
    pa = pool.finish(0, 2 * BS + 10, clean_rows=0)
    held = set(pa.ids)
    b = Stream(pool, mirror, kv, 1, "b")
    b.prefill(BS - 32, chunk=64)  # 2 free blocks: b fits without touching the point
    assert held.isdisjoint(pool.lanes[1]) and pa.resident
    a2 = Stream(pool, mirror, kv, 0, "a2", attach=(pa, pa.rows), ref=a.ref)  # own follow-up: no copy
    assert pool.lanes[0] == pa.ids and not pool.copies
    a2.verify()
    pool.finish(0)
    pool.mark_clean(pa, pa.rows)
    b.step(BS)  # b grows: the free block first
    assert pa.resident
    b.step(2 * BS)  # then the clean point is evicted
    assert not pa.resident and pool.stats["evict_clean"] == 1 and pool.stats["sync_spill"] == 0
    with pytest.raises(S.PoolError, match="not on the cards"):
        pool.admit(0, (pa, 10))
    b.verify()
    pool.check()


def test_check_lane_blocks():
    """q38fn test_mtp_lanes_pool: test_no_device_check_lane_blocks (a verify's rows [p, p + rows) are covered; the
    block at p itself may be new)"""
    pool, mirror, kv, _ = new_pool()
    pool.admit(0)
    pool.ensure(0, BS - 2)
    R = S.spec_rows_ahead(K)
    assert pool.covers(0, 0, BS - 2) and not pool.covers(0, BS - 2, R)  # the step's rows cross the block
    pool.ensure(0, BS - 2 + R)
    assert pool.covers(0, BS - 2, R) and len(pool.lanes[0]) == 2
    assert not pool.covers(1, 0, 1)


def test_rows_ahead_match_the_decoder_and_the_plugin():
    """SpecDecoder.step at p: target and drafter rows p..p+k, chain rows p+a+1..p+a+k-1; vLLM allocates
    1 + nd + (k + 1) from the input row; the queue is at most k (nc95_vllm_core: needs_step / ride-along < R)"""
    for k in (1, 2, 3, 4):
        a = k
        rows = set(range(0, k + 1)) | set(range(a + 1, a + k))
        assert S.spec_rows_ahead(k) == max(rows) + 1
        worst = max(q + S.spec_rows_ahead(k) - (1 + nd + k + 1) for nd in range(k + 1) for q in range(k + 1))
        assert S.decode_rows_past_vllm(k) == max(0, worst)
    assert S.decode_rows_past_vllm(2) == 2
    from models.demos.blackhole.nc95.tt.model import prefill_forms

    assert S.max_pad(prefill_forms(8192)) == 511
    assert S.max_pad(FORMS) == 127


def test_table_width_covers_the_lane_rows():
    """q38fn test_qsa_paged: test_no_device_table_width_covers_the_index_window / page size refusals"""
    for rows in (1, 2048, 131072 + 64, 262144 + 64):
        pool = S.SharedBlockPool(4, 2048, rows)
        assert P.table_width(pool.width_blocks) * 2048 >= rows
    for bs in (16, 96):
        with pytest.raises(ValueError):
            S.SharedBlockPool(8, bs, 512)


def test_the_spill_runs_before_its_block_is_handed_out():
    """q38fn test_qwen38_vllm_swap: test_the_save_queue_runs_urgent_copies_first (a copy of a block about to be reused
    runs before the forward). Here: an unclean point's rows are copied (sync spill, counted, timed) before its blocks
    reach a lane; clean points go first; trickle pieces copy the oldest unclean point."""
    log = []
    t = iter(range(1000))
    pool, mirror, kv, _ = new_pool(nblocks=5, lane_rows=8 * BS,
                                   spill=lambda p, lo, hi: log.append(("spill", p.pid, lo, hi, list(p.ids))),
                                   clock=lambda: float(next(t)))
    for lane, rows in ((0, 2 * BS), (1, BS)):
        pool.admit(lane)
        pool.ensure(lane, rows)
    p0 = pool.finish(0, BS + 3, clean_rows=BS)
    p1 = pool.finish(1, BS)
    assert pool.admission(4 * BS)["sync_short"] == 3 and pool.available() == 1
    assert pool.spill_plan(16) == (p0, BS, BS + 3) and pool.spill_plan(2) == (p0, BS, BS + 2)  # the oldest unclean point, from its clean rows
    pool.mark_clean(p1, BS)  # p1 copied by trickle pieces: clean
    assert pool.admission(4 * BS) == {"need": 4, "free": 1, "clean": 1, "unclean": 2, "idle_lanes": 0, "sync_short": 2}
    pool.admit(0)
    pool.ensure(0, 2 * BS)  # the free block, then the clean point: no copy
    assert not p1.resident and log == [] and p0.resident
    pool.ensure(0, 3 * BS)
    assert log[0][:4] == ("spill", p0.pid, BS, BS + 3) and len(log) == 1
    assert set(log[0][4]) & set(pool.lanes[0])  # blocks it copied are handed out after the copy
    assert pool.stats["sync_spill"] == 1 and pool.stats["sync_spill_rows"] == 3 and pool.stats["sync_spill_s"] == 1.0
    pool.check()


def test_reference_pair_lanes_decode_their_own_blocks():
    """q38fn test_vllm_batch_ref: test_reference_pair_lanes_decode_their_own_blocks"""
    pool, mirror, kv, _ = new_pool()
    a, b = Stream(pool, mirror, kv, 0, "a"), Stream(pool, mirror, kv, 1, "b")
    a.prefill(100)
    b.prefill(100)
    for i in range(40):
        a.step(100 + i)
        b.step(100 + i)
    a.verify()
    b.verify()
    assert not set(pool.lanes[0]) & set(pool.lanes[1])
    pool.check()
    pool.finish(0)
    pool.finish(1)
    assert pool.free == list(range(1, pool.nblocks))


def test_one_shared_writable_block_fails_the_check():
    """q38fn test_vllm_batch_ref: test_one_shared_table_fails_the_check (W50: lane 1's prefill overwrote lane 0's
    KV through one table): two live lanes on one writable block, or a lane writing under a point, fail check()"""
    pool, mirror, kv, _ = new_pool()
    pool.admit(0)
    pool.ensure(0, 10)
    pool.admit(1)
    pool.lanes[1].append(pool.lanes[0][0])
    pool.ref[pool.lanes[0][0]] += 1
    with pytest.raises(AssertionError, match="share writable block"):
        pool.check()
    pool, mirror, kv, _ = new_pool()
    pool.admit(0)
    pool.ensure(0, 40)
    p = pool.finish(0, 40)
    pool.admit(0, (p, 40))  # shares the block, writes rows >= 40: fine
    pool.check()
    pool.base[0] = 20  # the lane would write rows the point holds
    with pytest.raises(AssertionError, match="under point"):
        pool.check()


# ------------------------------------------------------------------------------------- nc95's own


def test_block_changes_are_refused_while_a_step_is_in_flight():
    pool, mirror, kv, _ = new_pool()
    pool.admit(0)
    pool.ensure(0, 10)
    mirror.flush(pool)
    pool.enqueue(mirror, {0: 10})
    for f in (lambda: pool.ensure(0, BS + 1), lambda: pool.admit(1), lambda: pool.finish(0, 10),
              lambda: mirror.flush(pool)):
        with pytest.raises(S.PoolError, match="in flight"):
            f()
    with pytest.raises(S.PoolError, match="before the previous one"):
        pool.enqueue(mirror, {0: 10})
    pool.read_back()
    with pytest.raises(S.PoolError, match="no step in flight"):
        pool.read_back()
    pool.admit(1)
    with pytest.raises(S.PoolError, match="not flushed"):
        pool.enqueue(mirror)


def test_two_growing_streams_keep_their_extents():
    """a lone stream is one extent; two streams growing in turn keep one extent each while free runs exist (the
    newcomer starts half-way into the run after the other's end; the reservation keeps the run's front)"""
    pool, *_ = new_pool(nblocks=65, lane_rows=64 * BS)
    pool.admit(0)
    pool.ensure(0, 8 * BS)
    assert pool.extents(0) == 1
    pool.admit(1)
    for i in range(1, 25):
        pool.ensure(0, (8 + i) * BS)
        pool.ensure(1, i * BS)
    assert pool.extents(0) == 1 and pool.extents(1) == 1 and pool.stats["extent_breaks"] == 0
    pool.check()


def test_divergence_copies_exactly_one_partial_block():
    pool, mirror, kv, _ = new_pool(nblocks=24, lane_rows=16 * BS)
    a = Stream(pool, mirror, kv, 0, "a")
    a.prefill(5 * BS + 20)
    p = pool.finish(0, 5 * BS + 20)
    b = Stream(pool, mirror, kv, 0, "b", attach=(p, 3 * BS + 7), ref=a.ref)  # diverges inside block 3
    c = Stream(pool, mirror, kv, 1, "c", attach=(p, 3 * BS + 7), ref=a.ref)  # the same chat again, on lane 1
    assert pool.stats["cow"] == 2  # one copy each, of block 3 only
    assert pool.lanes[0][:3] == p.ids[:3] == pool.lanes[1][:3]
    assert len({pool.lanes[0][3], pool.lanes[1][3], p.ids[3]}) == 3
    b.prefill(6 * BS)
    c.prefill(4 * BS)
    b.verify()
    c.verify()
    for g in range(p.rows):  # the point still holds a's rows
        assert kv.read_point(p, g) == a.ref[g]
    q = pool.finish(0, 4 * BS)  # at a block end: the follow-up at its end shares everything, no copy
    pool.admit(0, (q, 4 * BS))
    assert pool.stats["cow"] == 2
    pool.check()


def test_the_null_block_is_never_written():
    pool, mirror, kv, _ = new_pool(nblocks=12, lane_rows=8 * BS)
    for r in range(3):
        a = Stream(pool, mirror, kv, 0, ("a", r))
        b = Stream(pool, mirror, kv, 1, ("b", r))
        a.prefill(150 + r)
        b.prefill(90)
        for i in range(10):
            a.step(150 + r + i)
            b.step(90 + i)
        pool.mark_clean(pool.finish(0, 150), 150)
        pool.finish(1, 60)  # unclean: dropped (no spill callback) when its blocks are needed
    assert kv.null_zero()
    mirror.flush(pool)
    assert all(row == [P.NULL] * len(row) for row in mirror.rows)
    pool.check()


# ------------------------------------------------------------------------------------- vLLM's account (§10.6)


class VLLMAccount:
    """vLLM's KV manager as nc95 sees it: num_blocks = budget // vbs, requests allocated in vbs-token blocks, no
    prefix caching (every request counts its whole prompt), preemption of a running request when its step's
    allocation fails."""

    def __init__(self, budget, vbs=16):
        self.cap, self.vbs, self.alloc = budget // vbs, vbs, {}

    def allocate(self, req, tokens) -> bool:
        n = -(-tokens // self.vbs)
        extra = max(0, n - self.alloc.get(req, 0))
        if sum(self.alloc.values()) + extra > self.cap:
            return False
        self.alloc[req] = max(n, self.alloc.get(req, 0))
        return True

    def free(self, req):
        self.alloc.pop(req, None)


def simulate(seed, *, nblocks=40, max_len=900, steps=400, trickle=None, idle_copy=False, budget_slack=True,
             spill=True, keep_history=False, plen=None, arrive=0.7):
    """Two streams on one pool under vLLM's account: prefills (pad rows), spec steps (queue <= k, rows ahead),
    finishes into points, follow-ups attached to points (own lane or shared prefix), vLLM preemptions, trickle copies.
    keep_history (today's serving, coordinator S2 item 1): a finished or preempted stream keeps its lane and blocks
    (idle, set_idle); its follow-up continues on them (own) or the lane takes another history; ensure takes idle lanes
    back through `release`. Returns the pool's stats; raises PoolDry if ensure runs dry."""
    rng = random.Random(seed)
    spilled = []
    held: dict = {}  # keep_history: idle lane -> [stream, rows it holds]
    released = []

    def release(lane):
        s_, rows_ = held.pop(lane)
        for g in range(0, rows_, 5):  # the history is still readable when the callback runs (copied to the host)
            assert kv.read(lane, g) == s_.ref[g], (lane, g)
        released.append(rows_)
        return rows_

    pool = S.SharedBlockPool(nblocks, BS, max_len + 64,
                             spill=(lambda p, lo, hi: spilled.append(hi - lo)) if spill else None, release=release)
    mirror = S.TableMirror(P.table_width(pool.width_blocks), lambda rows: None)
    kv = FakeKV(pool)
    budget = S.vllm_budget(nblocks, BS, 2, K, FORMS) if budget_slack else (nblocks - 1) * BS
    assert budget >= max_len
    vllm = VLLMAccount(budget)
    live: dict = {}  # lane -> [stream, req, vpos]
    points: dict = {}  # pid -> reference rows
    req_id = 0
    slack = S.stream_slack(BS, K, FORMS)
    for _ in range(steps):
        for lane in range(2):  # admissions: vLLM admits when its account holds the whole prompt
            if lane in live or rng.random() >= arrive:
                continue
            P_ = rng.randint(*(plen or (1, max_len // 2)))
            req_id += 1
            if not vllm.allocate(req_id, P_):
                continue
            if idle_copy:  # the normal case: finished streams were copied in the idle time before this request
                while (job := pool.spill_plan(1 << 30)) is not None:
                    pool.mark_clean(job[0], job[2])
            if lane in held and P_ > held[lane][1] and rng.random() < 0.6:  # own follow-up on the lane's history
                s, rows = held.pop(lane)
                pool.set_busy(lane)
                s.ref = {g: v for g, v in s.ref.items() if g < rows}
                s.h, s.tag = rows, req_id
                s.prefill(P_, chunk=rng.choice((64, 128, 256)))
                live[lane] = [s, req_id, P_]
                continue
            if lane in held:  # the lane takes another history (the prefix cache's cold / host prefill)
                held.pop(lane)
                pool.finish(lane)
            attach, ref = None, None
            res = [p for p in pool.points.values() if p.resident]
            if res and rng.random() < 0.6:
                p = rng.choice(res)
                h = rng.randint(1, min(p.rows, P_))
                attach, ref = (p, h), points[p.pid]
            s = Stream(pool, mirror, kv, lane, req_id, attach=attach, ref=ref)
            s.prefill(P_, chunk=rng.choice((64, 128, 256)))
            live[lane] = [s, req_id, P_]
        for lane in list(live):  # one decode step per live stream
            s, rq, vpos = live[lane]
            nd = rng.randint(0, K)
            done = vpos + 1 + nd + K + 1 > max_len or rng.random() < 0.03
            if keep_history and (done or not vllm.allocate(rq, vpos + 1 + nd + K + 1)):
                pool.set_idle(lane)  # finished or preempted: the lane keeps its history (rows < vpos)
                held[lane] = [s, vpos]
                vllm.free(rq)
                del live[lane]
                continue
            if done:
                rows = rng.randint(1, vpos)  # finish: the committed rows become a point
                p = pool.finish(lane, rows, clean_rows=rng.choice((0, min(s.h, rows))))
                points[p.pid] = {g: v for g, v in s.ref.items() if g < rows}
                vllm.free(rq)
                del live[lane]
                continue
            if not vllm.allocate(rq, vpos + 1 + nd + K + 1):
                p = pool.finish(lane, vpos)  # vLLM preempts it: its rows become an unclean point
                points[p.pid] = {g: v for g, v in s.ref.items() if g < vpos}
                vllm.free(rq)
                del live[lane]
                continue
            s.step(vpos + rng.randint(0, K), lo=vpos)  # the device runs ahead of vLLM by its commit queue (<= k)
            live[lane][2] = vpos + rng.randint(1, K + 1)
        if trickle:
            job = pool.spill_plan(trickle)
            if job is not None:
                pool.mark_clean(job[0], job[2])
        pool.check()
        for s, *_ in live.values():
            s.verify()
        for lane, (s, rows) in held.items():
            for g in range(0, rows, 7):
                assert kv.read(lane, g) == s.ref[g], ("held", lane, g)
        for pid, ref in points.items():
            p = pool.points.get(pid)
            if p is not None and p.resident:
                for g in range(0, p.rows, 7):
                    assert kv.read_point(p, g) == ref[g], (pid, g)
        # the accounting invariant (§10.6): busy lanes' rows <= vLLM's tokens + one slack per running stream
        busy = {b for lane in live for b in pool.lanes[lane]}
        assert len(busy) * BS <= sum(vllm.alloc.values()) * vllm.vbs + len(live) * slack
    assert kv.null_zero()
    stats = dict(pool.stats)
    stats["spilled_rows"] = sum(spilled)
    stats["released_rows"] = sum(released)
    return stats


@pytest.mark.parametrize("seed", range(12))
def test_ensure_never_runs_dry_under_vllms_budget(seed):
    s = simulate(seed, trickle=48)
    assert s["dry"] == 0 and s["admits"] > 10 and s["grown"] > 0


def test_the_stress_case_pays_sync_spills_but_never_runs_dry():
    totals = {"sync_spill": 0, "evict_clean": 0, "cow": 0}
    for seed in range(6):
        s = simulate(100 + seed)
        for k in totals:
            totals[k] += s[k]
        assert s["dry"] == 0
    assert totals["sync_spill"] > 0 and totals["cow"] > 0


def test_normal_case_has_no_sync_spill():
    """finished streams copied in the idle time before the next request: the gates' normal scenarios must show
    stats["sync_spill"] == 0"""
    evicted = 0
    for seed in range(6):
        s = simulate(200 + seed, idle_copy=True, trickle=32)
        assert s["dry"] == 0 and s["sync_spill"] == 0
        evicted += s["evict_clean"]
    assert evicted > 0


def test_the_slack_is_needed():
    """the budget without each stream's slack lets vLLM admit what the pool cannot hold: two prompts whose padded
    last passes each need one block more than vLLM's tokens"""
    pool, mirror, kv, _ = new_pool(nblocks=5, lane_rows=8 * BS)  # 4 usable blocks = 256 rows
    full = VLLMAccount(4 * BS)
    assert full.allocate(1, 65) and full.allocate(2, 129)  # 194 tokens: vLLM admits both
    a = Stream(pool, mirror, kv, 0, "a")
    a.prefill(65, chunk=64)  # rows < 96: 2 blocks
    b = Stream(pool, mirror, kv, 1, "b")
    with pytest.raises(S.PoolDry):
        b.prefill(129, chunk=128)  # rows < 129 + 31 = 160: 3 blocks
    ok = VLLMAccount(S.vllm_budget(5, BS, 2, K, (32, 64, 128)), vbs=1)
    assert not (ok.allocate(1, 65) and ok.allocate(2, 129))


def test_admission_sees_unclean_points_as_unavailable():
    pool, mirror, kv, _ = new_pool(nblocks=9, lane_rows=8 * BS)
    pool.admit(0)
    pool.ensure(0, 6 * BS)
    p = pool.finish(0, 6 * BS, clean_rows=2 * BS)
    a = pool.admission(4 * BS)
    assert a["free"] == 2 and a["clean"] == 0 and a["unclean"] == 6 and a["sync_short"] == 2
    assert pool.available(clean_only=True) == 2 and pool.available(clean_only=False) == 8
    pool.mark_clean(p, 6 * BS)
    assert pool.admission(4 * BS)["sync_short"] == 0
    assert pool.admission(7 * BS, attach=(p, 6 * BS))["need"] == 1  # attached: only the rows past the point


def test_without_the_slack_the_pool_runs_dry():
    """the control: with vLLM's account at the whole pool (no per-stream slack) some of the same random runs do run
    ensure dry (10 of these 40 seeds at the time of writing)"""
    dry = 0
    for seed in range(40):
        try:
            simulate(seed, budget_slack=False, max_len=1500, nblocks=26)
        except S.PoolDry:
            dry += 1
    assert dry > 0


@pytest.mark.parametrize("seed", range(12))
def test_finished_lanes_keep_their_history_and_ensure_never_runs_dry(seed):
    """coordinator S2 item 1: today's serving keeps a finished (or preempted) stream's history on its lane, which
    vLLM's account no longer counts; ensure takes idle lanes back (longest idle first) and never a running one"""
    s = simulate(300 + seed, keep_history=True, max_len=1500, nblocks=40, plen=(300, 1400), arrive=0.05, steps=1200)
    assert s["dry"] == 0 and s["admits"] > 20
    assert s["sync_spill"] == 0 and s["finishes"] >= s["idle_release"]


def test_finished_lanes_keep_their_history_releases_happen():
    rel = sum(simulate(300 + seed, keep_history=True, max_len=1500, nblocks=40, plen=(300, 1400), arrive=0.05, steps=1200)["idle_release"] for seed in range(12))
    assert rel > 10  # 20 at the time of writing


def test_without_idle_release_kept_histories_run_the_pool_dry():
    """the control: the same runs with idle lanes never taken back (6083f9f6's behaviour) do run dry (9 of 12 at the
    time of writing)"""
    dry = 0
    for seed in range(12):
        try:
            orig = S.SharedBlockPool._release_idle
            S.SharedBlockPool._release_idle = lambda self, lane: (_ for _ in ()).throw(S.PoolDry("no idle release"))
            try:
                simulate(300 + seed, keep_history=True, max_len=1500, nblocks=40, plen=(300, 1400), arrive=0.05, steps=1200)
            finally:
                S.SharedBlockPool._release_idle = orig
        except S.PoolDry:
            dry += 1
    assert dry > 0


def test_extent_summary_counts_runs_of_finished_and_live_streams():
    pool = S.SharedBlockPool(40, BS, 2048)
    pool.admit(0)
    pool.admit(1)
    for end in range(BS, 8 * BS + 1, BS):  # two streams growing in turns
        pool.ensure(0, end)
        pool.ensure(1, end)
    runs0 = S.SharedBlockPool.runs_of(pool.lanes[0])
    assert sum(runs0) == 8
    pool.finish(0)
    s = pool.extent_summary()
    assert s["runs"] == len(runs0) + len(S.SharedBlockPool.runs_of(pool.lanes[1])) and s["min"] >= 1
    assert S.SharedBlockPool.runs_of([3, 4, 5, 9, 10, 2]) == [3, 2, 1]


@pytest.mark.parametrize("seed", range(6))
def test_a_flush_builds_the_rows_only_after_a_change_and_never_misses_one(seed):
    """Random pool operations with flushes in between, also changes that set no `dirty` (the open's warm writes the lanes
    itself): after every flush the device has the rows that a full build gives, a flush uploads if and only if they
    changed, and one without a change in the lanes builds nothing."""
    import random

    rng = random.Random(seed)
    pool = S.SharedBlockPool(40, BS, 1024, lanes=4)
    device, builds = [], []
    mirror = S.TableMirror(P.table_width(pool.width_blocks), lambda rows: device.append([list(r) for r in rows]))
    build = pool.table_rows
    pool.table_rows = lambda width: builds.append(1) or build(width)
    last, skipped, points = None, 0, []
    for _ in range(400):
        for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
            lane, other = rng.sample(range(4), 2)
            op = rng.choice(("grow", "grow", "grow", "finish", "keep", "attach", "swap", "move", "idle", "point", "direct"))
            if op == "grow":
                if lane not in pool.lanes:
                    pool.admit(lane)
                end = min(1024, len(pool.lanes[lane]) * BS + rng.choice((-3, 0, 1, BS)))
                if end > 0 and pool.available(clean_only=False) > 4:
                    pool.ensure(lane, end)
            elif op in ("finish", "keep") and lane in pool.lanes:
                pool.take_copies()
                rows = len(pool.lanes[lane]) * BS if op == "keep" else None
                points += [p for p in [pool.finish(lane, rows, rows or 0)] if p is not None]
            elif op == "attach" and lane not in pool.lanes and any(p.resident for p in points) and pool.free:
                p = rng.choice([p for p in points if p.resident])
                pool.admit(lane, (p, rng.randrange(p.rows + 1)))
            elif op == "swap":
                pool.take_copies()
                pool.swap(lane, other)
            elif op == "move" and lane in pool.lanes and other not in pool.lanes:
                pool.take_copies()
                pool.move(lane, other)
            elif op == "idle" and lane in pool.lanes:
                pool.set_idle(lane)
            elif op == "point" and any(p.resident for p in points):
                pool.evict(rng.choice([p for p in points if p.resident]))
            elif op == "direct" and pool.lanes.get(lane) and pool.free and pool.ref[pool.lanes[lane][-1]] == 1:
                old, new = pool.lanes[lane][-1], pool.free.pop(0)  # as if the stream were another one: a new generation
                pool.lanes[lane][-1] = new
                pool.ref[old], pool.ref[new] = 0, 1
                pool.free = sorted(pool.free + [old])
                pool.gen[lane] += 1
                pool.dirty = False
        want, n, uploads, before = build(mirror.width), len(builds), len(device), dict(mirror.lanes)
        same = mirror.rows is not None and before == pool.lanes
        assert mirror.flush(pool) == (want != last) == (len(device) > uploads)
        assert device[-1] == want == mirror.rows and not mirror.stale(pool) and not pool.dirty and mirror.gens == pool.gen
        builds.pop()  # stale's
        assert len(builds) - n == (0 if same else 1)
        skipped += same
        last = want
        pool.check()
    assert skipped > 50 and len(device) > 100 and pool.stats["admits"] > 20


def test_a_block_that_moved_without_a_mark_is_still_refused():
    """The skip compares the lanes themselves, not a flag: a live lane's block that changed under a clean pool is found."""
    pool, mirror, _, uploads = new_pool()
    pool.admit(0)
    pool.ensure(0, 3 * BS)
    mirror.flush(pool)
    assert not pool.dirty and not mirror.flush(pool)
    pool.lanes[0][1] = pool.free.pop()
    for _ in range(2):  # and stays refused
        with pytest.raises(S.PoolError, match="moved lane 0's blocks"):
            mirror.flush(pool)
    pool.in_flight = True
    with pytest.raises(S.PoolError, match="in flight"):
        mirror.flush(pool)
