# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 soak: the shared pool's idle-lane release states its reason (tt/paged_pool._reclaim's last_reclaim: blocks
needed, free blocks before, idle lanes oldest first), which the backend logs with the release line and the soak client
checks per release (the oldest idle lane, only while free < need). Run 4 (12-25) released four lanes, each by this
policy; its saved log had no reason, so the cards' order was checked by hand from the counters lines."""

from __future__ import annotations

from models.demos.blackhole.nc95.tt import paged_pool as S

BS, ROWS = 64, 64 * 40


def _pool(nblocks=1 + 24):
    seen = []
    box = {}

    def release(lane):
        seen.append((lane, dict(box["pool"].last_reclaim)))
        return 0

    p = S.SharedBlockPool(nblocks, BS, ROWS, lanes=4, release=release)
    box["pool"] = p
    return p, seen


def _fill(p, lane, blocks):
    p.admit(lane)
    p.ensure(lane, blocks * BS)


def test_releases_carry_need_free_and_the_idle_order():
    p, seen = _pool()
    _fill(p, 0, 8)
    _fill(p, 1, 8)
    _fill(p, 2, 6)
    p.set_idle(1)  # idle first: the oldest
    p.set_idle(0)
    p.set_idle(2)
    _fill(p, 3, 1)
    free0 = len(p.free)
    p.ensure(3, (1 + free0 + 10) * BS)  # needs more than the free blocks + the oldest idle lane's 8
    assert [l for l, _ in seen] == [1, 0]
    (l1, w1), (l0, w0) = seen
    assert w1["idle"] == [1, 0, 2] and w1["for"] == 3 and w1["free"] < w1["need"]
    assert w0["idle"] == [0, 2] and w0["free"] == w1["free"] + 8 and w0["free"] < w0["need"]
    assert p.last_reclaim is None  # cleared after each release
    p.check()


def test_a_release_outside_reclaim_has_no_reason():
    p, seen = _pool()
    _fill(p, 0, 4)
    p.set_idle(0)
    p.last_reclaim = {}  # (the callback reads it; n52_target_ref's append calls _release_idle directly)
    p._release_idle(0)
    assert seen == [(0, {})]
