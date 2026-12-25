# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 S2's idle lanes (coordinator, S2 item 1): a lane whose request ended keeps its history (its
blocks) for its own follow-up, but vLLM's account counts running requests only, so `ensure` must be able to take those
blocks back. The pool asks the prefix cache to release the idle lane used longest ago (N48's spill: its points to a
host image, its history forgotten), then frees its blocks; a lane with a running request, or with its prompt under
way, is never taken.

  - the coordinator's example at real numbers (262,144-row pool, 2,048-row blocks): lane 0 idle with a 200k chat, a
    200k prompt on lane 1 in 8,192-row chunks; the same during lane 1's decode;
  - busy lanes (decoding, or mid-prompt) are never taken: PoolDry instead (the account rules that out);
  - the prefix cache on a host fake (tests/test_prefix_cache_no_device.FakeOps) whose lanes draw their blocks from
    one SharedBlockPool: both lanes idle and full with a new prompt; the reused chat restores from the host with the
    right rows; a released lane's device rows are poisoned, so any use of them fails the fake's prefill checks;
  - the serving backend's wiring (busy at prefill, idle at release, the release hook).
Imports no ttnn."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tt import paged_pool as S
from models.demos.blackhole.nc95.tt import prefix_cache as PC
from models.demos.blackhole.nc95.tt.model import plan_continue

from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import SEG, FakeOps, _toks

BS = 2048
POOL_ROWS = 262_144
CHUNK = 8192
PAD = 511  # max_pad(prefill_forms(8192))
K = 2


def _pool(rows=POOL_ROWS, release=None, lanes=2):
    return S.SharedBlockPool(1 + rows // BS, BS, rows, lanes=lanes, release=release)


def _prefill(pool, lane, P, start=0, on_chunk=None):
    """the chunked passes of a P-token prompt from `start`: ensure before each (its padded end)"""
    a = start
    while a < P:
        n = min(CHUNK, P - a)
        pool.ensure(lane, min(a + n + PAD, pool.lane_rows))
        a += n
        if on_chunk is not None:
            on_chunk(a)


def _finished_chat(pool, lane, rows):
    pool.admit(lane)
    _prefill(pool, lane, rows)
    pool.set_idle(lane)


# ---------------------------------------------------------------------------------- the coordinator's example


def test_a_200k_prompt_takes_back_an_idle_200k_lane_at_prefill():
    log = []

    def release(lane):
        log.append((lane, len(pool.lanes[lane]), len(pool.free)))  # called while the lane still holds its blocks
        return 200_000

    pool = _pool(release=release)
    _finished_chat(pool, 0, 200_000)
    held0 = len(pool.lanes[0])
    assert held0 == 98 and len(pool.free) == 128 - 98  # ~62k rows free
    pool.admit(1)
    seen = []
    _prefill(pool, 1, 200_000, on_chunk=lambda a: seen.append((a, len(log))))
    assert log == [(0, 98, log[0][2])] and 0 not in pool.lanes and 0 not in pool.idle
    first = next(a for a, n in seen if n)  # the chunk whose ensure released lane 0
    assert 55_000 < first < 70_000, first  # once the ~62k free rows were used
    assert pool.stats["idle_release"] == 1 and pool.stats["idle_release_blocks"] == 98
    assert pool.stats["idle_release_rows"] == 200_000 and pool.stats["dry"] == 0 and pool.stats["sync_spill"] == 0
    assert len(pool.lanes[1]) == -(-(200_000 + PAD) // BS)
    pool.check()


def test_a_decoding_lane_takes_back_an_idle_lane():
    released = []
    pool = _pool(release=lambda lane: released.append(lane) or 0)
    _finished_chat(pool, 0, 200_000)
    pool.admit(1)
    _prefill(pool, 1, 60_000)
    assert not released
    p = 60_000
    while p < 120_000:  # spec steps, each ensuring its rows ahead
        pool.ensure(1, p + S.spec_rows_ahead(K))
        p += K + 1
    assert released == [0] and pool.stats["idle_release"] == 1 and pool.stats["dry"] == 0
    pool.check()


def test_the_idle_lane_used_longest_ago_goes_first_and_only_as_much_as_needed():
    order = []
    pool = _pool(release=lambda lane: order.append(lane) or 0, lanes=4)
    for lane, rows in ((2, 60_000), (0, 60_000), (1, 60_000)):  # idle in this order
        _finished_chat(pool, lane, rows)
    pool.admit(3)
    _prefill(pool, 3, 150_000)
    assert order == [2, 0] and 1 in pool.lanes and 1 in pool.idle
    pool.check()


def test_busy_lanes_are_never_taken():
    """a lane decoding, or with its prompt under way, keeps its blocks: ensure runs dry instead (vLLM's account, which
    counts those requests, rules that out in serving)"""
    called = []
    pool = _pool(release=lambda lane: called.append(lane) or 0)
    pool.admit(0)
    _prefill(pool, 0, 150_000)  # lane 0's prompt is under way (or it decodes): busy
    pool.admit(1)
    with pytest.raises(S.PoolDry, match=r"busy lanes \[0, 1\]"):
        _prefill(pool, 1, 150_000)
    assert called == [] and len(pool.lanes[0]) == -(-(150_000 + PAD) // BS)
    pool.set_idle(0)
    pool.set_busy(0)  # a new request on the lane (backend.prefill): busy again
    with pytest.raises(S.PoolDry):
        pool.ensure(1, 150_000)
    assert called == []
    pool.set_idle(0)
    pool.ensure(0, 150_000 + PAD + 1)  # the lane's own ensure (its follow-up): busy again, nothing released
    assert 0 not in pool.idle and called == []


def test_a_release_that_changes_the_lane_is_refused():
    pool = _pool()
    _finished_chat(pool, 0, 200_000)
    pool.release = lambda lane: pool.finish(lane)
    pool.admit(1)
    with pytest.raises(S.PoolError, match="release of idle lane 0 changed its stream"):
        _prefill(pool, 1, 200_000)


def test_admission_and_available_count_idle_lanes():
    pool = _pool()
    _finished_chat(pool, 0, 100_000)
    a = pool.admission(200_000)
    assert a["idle_lanes"] == len(pool.lanes[0]) == 50 and a["free"] == 78  # 100,000 + 511 pad rows
    assert pool.available(clean_only=False) == 128 and pool.available() == 78


# ---------------------------------------------------------------------------------- with the prefix cache


class PooledOps(FakeOps):
    """FakeOps whose lanes draw their blocks from one SharedBlockPool (DeviceOps + NC95Device's kv_grow / kv_finish /
    kv_idle, scaled down). A lane the pool takes back has its device rows poisoned."""

    def __init__(self, lanes, nblocks, bs=64, room=4096):
        super().__init__(lanes, room=room)
        self.pool = S.SharedBlockPool(nblocks, bs, room, lanes=lanes, release=self._release)
        self.cache = None
        self.released = []

    def _release(self, lane):
        rows = self.cache.release_idle(lane)
        self.released.append((lane, rows))
        self.st[lane]["kv"] = ["poison"] * len(self.st[lane]["kv"])
        self.st[lane]["dr"] = ["poison"] * len(self.st[lane]["dr"])
        return rows

    def grow(self, lane, end):
        if lane not in self.pool.lanes:
            self.pool.admit(lane)
        self.pool.ensure(lane, end)

    def finish(self, lane):
        if lane in self.pool.lanes:
            self.pool.finish(lane)

    # DeviceOps.restore_kv / reset: fresh blocks for the restored rows, none for a reset
    def restore_kv(self, lane, image):
        self.finish(lane)
        self.grow(lane, image.rows)
        super().restore_kv(lane, image)

    def reset(self, lane):
        self.finish(lane)
        super().reset(lane)

    def prefill(self, lane, tokens, mtp, params, hook):
        start = self.st[lane]["pos"]
        for a, f, n, F in plan_continue(len(tokens), start, self.seg, self.room):
            self.grow(lane, min(a + F, self.room))  # the pass's padded rows (NC95Device.forward_x's kv_grow)
        return super().prefill(lane, tokens, mtp, params, hook)

    def decode(self, lane, e, mtp=True):
        self.grow(lane, self.st[lane]["pos"] + max(len(e), S.spec_rows_ahead(K)))
        return super().decode(lane, e, mtp)


def _served(nblocks, lanes=2):
    ops = PooledOps(lanes, nblocks)
    cache = PC.PrefixCache(ops, lanes, SEG, budget=1 << 40)
    ops.cache = cache
    return ops, cache


def _serve_turn(ops, cache, lane, prompt, n_new):
    """backend.prefill (busy) + decode + backend.release (hand back, idle)"""
    if lane in ops.pool.lanes:
        ops.pool.set_busy(lane)
    t0, _, d = cache.prefill(lane, prompt, mtp=True)
    gen = [t0] + [5000 + (len(prompt) + i) % 900 for i in range(n_new - 1)]
    v = None
    for i in range(1, len(gen), 3):
        v = ops.decode(lane, gen[i : i + 3])
    cache.end_turn(lane, gen, gen, v)
    ops.pool.set_idle(lane)
    return gen, d


def test_the_released_chat_restores_from_the_host_with_its_rows():
    ops, c = _served(nblocks=1 + 24)  # 1,536 rows: one 900-row chat and a bit
    a = _toks(900, 11)
    em_a, d = _serve_turn(ops, c, 0, a, 12)
    assert d.mode == "cold" and 0 in ops.pool.idle
    b = _toks(800, 12)
    _serve_turn(ops, c, 1, b, 8)  # lane 1 needs lane 0's blocks: A goes to the host
    assert ops.released == [(0, 911)] and c.lanes[0] is None and ops.pool.stats["idle_release"] == 1
    assert c.stats["spills"] == 1 and all(e.point.where == "host" for e in c.store.entries.values()
                                          if e.point.h in (911, 900, 896))
    a2 = a + em_a + _toks(40, 13)
    _, d = _serve_turn(ops, c, 0, a2, 5)  # A's follow-up: from the host turn point, rows checked by the fake
    assert (d.mode, d.start, d.entry.point.kind) == ("host", 911, "turn")
    assert ops.released[-1][0] == 1  # and B (idle) made room for it
    assert ops.pool.stats["dry"] == 0 and ops.pool.stats["sync_spill"] == 0
    ops.pool.check()


def test_both_lanes_idle_and_full_with_a_new_prompt():
    ops, c = _served(nblocks=1 + 24)
    a, b = _toks(700, 21), _toks(700, 22)
    em_a, _ = _serve_turn(ops, c, 0, a, 6)
    em_b, _ = _serve_turn(ops, c, 1, b, 6)
    assert set(ops.pool.idle) == {0, 1} and len(ops.pool.free) < 6
    _, d = _serve_turn(ops, c, 0, _toks(1300, 23), 4)  # cold on lane 0: its own history goes first, then lane 1's
    assert d.mode == "cold" and [l for l, _ in ops.released] == [1]
    assert c.stats["spills"] == 2  # A spilled by the cold prefill (_release_lane), B by the pool
    _, d = _serve_turn(ops, c, 1, b + em_b + _toks(30, 24), 3)
    assert (d.mode, d.start) == ("host", 705)
    _, d = _serve_turn(ops, c, 0, a + em_a + _toks(30, 25), 3)
    assert (d.mode, d.start) == ("host", 705)
    assert ops.pool.stats["dry"] == 0
    ops.pool.check()


def test_own_follow_up_keeps_the_lane_when_there_is_room():
    ops, c = _served(nblocks=1 + 40)
    a = _toks(600, 31)
    em, _ = _serve_turn(ops, c, 0, a, 6)
    _serve_turn(ops, c, 1, _toks(600, 32), 6)
    _, d = _serve_turn(ops, c, 0, a + em + _toks(20, 33), 3)
    assert (d.mode, d.start) == ("own", 605) and ops.released == []


# ---------------------------------------------------------------------------------- the serving backend's wiring


def test_backend_marks_busy_at_prefill_idle_at_release_and_releases_through_the_cache(monkeypatch):
    nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
    log = []
    m = SimpleNamespace(paged_shared_blocks=8, kv_busy=lambda st: log.append(("busy", st["lane"])),
                        kv_idle=lambda st: log.append(("idle", st["lane"])),
                        kv_finish=lambda st: log.append(("finish", st["lane"])))
    be = nv.NC95DeviceBackend.__new__(nv.NC95DeviceBackend)
    be.m, be.states, be.spec, be.laws, be.one, be.multi = m, [{"lane": 0}, {"lane": 1}], True, None, None, None
    be.plain, be.loading = [None, None], {}
    be.stats = {"hand_back": {}, "hand_back_errors": 0, "prefill": 0}
    lanes = [SimpleNamespace(), None]
    be.cache = SimpleNamespace(lanes=lanes, store=SimpleNamespace(lane_points=lambda lane: []),
                               release_idle=lambda lane: log.append(("cache_release", lane)) or 123)
    monkeypatch.setattr(nv.core, "hand_back", lambda *a, **k: "end_turn")
    be.release(0)
    be.release(1)  # nothing reusable on lane 1 (no history, no points): its blocks go back now
    assert log == [("idle", 0), ("finish", 1)]
    log.clear()
    assert be._release_idle(0) == 123 and log == [("cache_release", 0)] and be.stats["idle_releases"] == 1
    be.cache = None
    log.clear()
    be.release(0)
    assert log == [("finish", 0)]  # no prefix cache: nothing is reused, blocks back at once


def test_a_cold_prompt_takes_an_empty_lane_first_on_the_shared_pool():
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core

    ops, c = _served(nblocks=1 + 40)
    a = _toks(600, 41)
    _serve_turn(ops, c, 0, a, 6)
    b = _toks(500, 42)
    assert core.choose_lane(c, b, [0, 1], True) == 0  # today's rule (no shared pool): the first free lane
    assert core.choose_lane(c, b, [0, 1], True, prefer_empty=True) == 1  # A's history stays on lane 0
    assert core.choose_lane(c, a + _toks(9, 43), [0, 1], True, prefer_empty=True) == 0  # A's follow-up: its own lane


def test_a_release_during_the_other_lanes_decode_spills_while_it_waits():
    """coordinator: the release can come in the middle of the other stream's reply (its decode needs the blocks);
    the spill then stalls that step. The decoding lane stays busy and keeps its rows; the idle history goes to the
    host; the stall is counted per event (pool stats seconds, the backend's log line)."""
    ops, c = _served(nblocks=1 + 24)
    t = iter(float(i) for i in range(1000))
    ops.pool.clock = lambda: next(t)
    a = _toks(800, 51)
    em_a, _ = _serve_turn(ops, c, 0, a, 6)  # idle with ~806 rows (13 blocks)
    b = _toks(400, 52)
    t0, _, d = c.prefill(1, b, mtp=True)
    assert ops.released == []  # the prompt fit beside A
    gen, p0 = [t0], len(b)
    while not ops.released:  # B's reply grows into A's blocks
        e = [6000 + len(gen) + i for i in range(3)]
        ops.decode(1, e)
        gen += e
    assert ops.released == [(0, 805)] and 1 not in ops.pool.idle and c.lanes[0] is None
    assert ops.pool.stats["idle_release"] == 1 and ops.pool.stats["idle_release_s"] == 1.0  # one clock tick
    assert ops.st[1]["kv"][:p0] == b  # the decoding lane's rows are untouched
    v = (ops.st[1]["pos"] - 3, 2)
    c.end_turn(1, gen, gen, v)
    ops.pool.set_idle(1)
    _, _, d = c.prefill(0, a + em_a + _toks(5, 53), mtp=True)
    assert (d.mode, d.start) == ("host", 805)


def test_backend_logs_each_release_with_its_seconds_and_phase(monkeypatch):
    nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
    be = nv.NC95DeviceBackend.__new__(nv.NC95DeviceBackend)
    be.m, be.laws, be.one, be.multi, be.plain = SimpleNamespace(), None, None, None, [None, None]
    be.stats, be.loading = {}, {}
    be.cache = SimpleNamespace(release_idle=lambda lane: 805)
    be._phase = "decode"
    assert be._release_idle(0) == 805
    (ev,) = be.stats["idle_release_events"]
    assert ev["lane"] == 0 and ev["rows"] == 805 and ev["during"] == "decode" and ev["s"] >= 0


def test_backend_release_line_splits_copies_and_verify(monkeypatch, caplog):
    """run 5b: with NC95_PREFIX_VERIFY the release seconds were mostly row checks (2.3-3.7 s at 0.15-0.32 GB/s; the raw
    copy ~2.3 GB/s): the event and the log line carry the copy seconds and the verify seconds apart (the store's
    timings, as the prefill line's copies)"""
    import logging

    nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
    be = nv.NC95DeviceBackend.__new__(nv.NC95DeviceBackend)
    be.m, be.laws, be.one, be.multi, be.plain = SimpleNamespace(), None, None, None, [None, None]
    be.stats, be.loading = {}, {}
    T = SimpleNamespace(timings=[("kv_rows_h2d", 10, 9.0)])  # an earlier prefill's: not this release's

    def release_idle(lane):
        T.timings += [("kv_rows_d2h", 1175, 0.5), ("kv_rows_verify", 0, 3.0), ("gdp_d2h", 60, 0.25)]
        return 100426

    be.cache = SimpleNamespace(release_idle=release_idle, ops=SimpleNamespace(T=T))
    be._phase = "prefill"
    with caplog.at_level(logging.INFO):
        assert be._release_idle(0) == 100426
    (ev,) = be.stats["idle_release_events"]
    assert (ev["copy_s"], ev["verify_s"]) == (0.75, 3.0) and ev["during"] == "prefill"
    line = next(r.getMessage() for r in caplog.records if "released for another stream" in r.getMessage())
    assert line.endswith("during prefill (copies 0.750 s, verify 3.000 s)"), line


def test_four_finished_120k_chats_then_a_250k_prompt_at_the_target_pool():
    """N38 soak run 2 (coordinator): the target pool (524,288 rows, 4 lanes). Four 120k chats finish and their lanes
    keep their histories (blocks counted as lane blocks: the soak's "live" counter). Then a 250k prompt goes onto one
    of those lanes: the cache releases that lane's own history (a cold prefill spills the lane first), and the
    prompt's ensures take back as many of the other idle lanes as the prompt needs, oldest first, without running dry.
    """
    order = []
    pool = None

    def release(lane):
        order.append(lane)
        return 120_000

    pool = _pool(rows=524_288, release=release, lanes=4)
    for lane in (0, 1, 2, 3):
        _finished_chat(pool, lane, 120_000)
    held = sum(len(ids) for ids in pool.lanes.values())
    assert held == 4 * -(-(120_000 + PAD) // BS) and set(pool.idle) == {0, 1, 2, 3}
    pool.release(3)  # the cache's cold prefill on lane 3 (N48: its points to the host), then the pool drops its stream
    pool.finish(3)
    pool.admit(3)
    _prefill(pool, 3, 250_000)
    assert order[0] == 3 and order[1:] == [0] and 1 in pool.idle and 2 in pool.idle  # one more lane was enough
    assert pool.stats["dry"] == 0 and pool.stats["sync_spill"] == 0
    assert len(pool.lanes[3]) == -(-(250_000 + PAD) // BS)
    pool.check()
