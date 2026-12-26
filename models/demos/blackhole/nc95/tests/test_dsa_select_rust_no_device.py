# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DSA's selection for all lanes in one program (tt/fused/dsa_select/deal.py, rust.py), without a device: the deal of the
cores, and that a row's result depends on nothing but its scores and its position."""

import random

import pytest
import torch

from models.demos.blackhole.nc95.tt.fused.dsa_select import deal as D
from models.demos.blackhole.nc95.tt.fused.dsa_select import rust

MOST = 128  # chunks of 262,144 positions
EDGES = [0, 1, 2045, 2046, 2047, 2048, 6143, 8111, 9000, 32744, 65533, 65534, 65535, 65536, 65537, 122879, 131070, 131071, 131072,
         196607, 196608, 249999, 262141]


def cases(n=300, seed=5):
    r = random.Random(seed)
    yield from (([p], rows, cores) for p in EDGES for rows in (1, 3, 4) for cores in (110, 72, 37))
    yield from (([p] * 4, rows, cores) for p in EDGES for rows in (1, 3, 4) for cores in (110, 72))
    for _ in range(n):
        lanes = r.randint(1, 4)
        yield [r.choice((r.choice(EDGES), r.randrange(262142), r.randrange(9000))) for _ in range(lanes)], r.choice((1, 3, 4)), r.choice((110, 96, 72))


def works(positions, rows, cores, most=MOST):
    shares = D.deal(positions, rows, cores, most)
    return shares, [D.work(c, shares, positions, rows, most) for c in range(cores)]


def test_every_chunk_has_one_core():
    for positions, rows, cores in cases():
        shares, all_ = works(positions, rows, cores)
        assert sum(rows << s.span for s in shares) <= cores
        for s in shares:
            assert s.base % (1 << s.span) == 0
        seen = {}
        for w in filter(None, all_):
            assert w.first // 32 == (w.first + w.chunks - 1) // 32 == w.block and 1 <= w.tail <= D.K
            for c in range(w.first, w.first + w.chunks):
                assert seen.setdefault((w.lane, w.row, c), w) is w
        for l, p in enumerate(positions):
            for r in range(rows):
                n = min((p + r) // D.K + 1, MOST)
                assert all((l, r, c) in seen for c in range(n)) and (l, r, n) not in seen
                last = seen[l, r, n - 1]
                assert (n - 1) * D.K + last.tail == min(p + r + 1, MOST * D.K)
                assert sum(w.root for w in filter(None, all_) if (w.lane, w.row) == (l, r)) == 1


def test_each_result_is_sent_and_waited_for():
    """what the cores wait for is what the others send, over partners that don't depend on the deal"""
    for positions, rows, cores in cases():
        shares, all_ = works(positions, rows, cores)
        waits, sends = set(), set()
        for c, w in enumerate(all_):
            if w is None:
                continue
            senders, to = D.peers(c, cores)
            split = shares[w.lane].split
            waits |= {(senders[i], c, i, "run") for i in range(w.children)}
            waits |= {(senders[split + i], c, split + i, "block") for i in range(w.others)}
            if not w.root:
                sends.add((c, *to, "run" if w.place else "block"))
        assert waits == sends


def test_the_blocks_depend_only_on_the_position():
    """the number of a row's blocks, and of those merged, at any place, beside any lanes"""
    for p in (65534, 65535, 65536, 131071, 131072, 200000):
        seen = set()
        for positions, rows, cores in cases(80):
            for row in range(rows):
                if p - row < 0:
                    continue
                for lane in range(len(positions)):
                    mine = [*positions[:lane], p - row, *positions[lane + 1:]]
                    _, all_ = works(mine, rows, cores)
                    seen.add(tuple(sorted((w.block, w.others) for w in filter(None, all_) if (w.lane, w.row, w.place) == (lane, row, 0))))
        assert len(seen) == 1, (p, seen)


def test_most_chunks_of_a_core():
    """the deals that the design note counts with, 110 cores"""
    want = {(8111,): 1, (32744,): 1, (65000,): 1, (122879,): 2, (250000,): 4, (8111,) * 4: 1, (32744,) * 4: 2, (122879,) * 4: 8, (250000,) * 4: 16,
            (1803, 8111, 32744, 122879): 4}
    for positions, most in want.items():
        assert max(w.chunks for w in filter(None, works(positions, 3, 110)[1])) == most, positions


def test_too_few_cores():
    with pytest.raises(ValueError):
        D.deal([250000] * 4, 3, 47, MOST)
    assert max(w.chunks for w in filter(None, works([250000] * 4, 3, 48)[1])) == 32


# The tree with real numbers: fused words within a block, then scores and positions apart. What the merge of blocks does with
# equal scores isn't known here, so it is some fixed rule that isn't the position's order.
def _word(scores, at):
    b = scores.to(torch.int64) & 0xFFFF
    w = b << 16 | D.stamp(torch.arange(at, at + len(b)))
    return torch.where(w >> 31 == 1, -(w & 0x7FFFFFFF) - 1, w)


def _best(x):
    return x.sort(descending=True).values[: D.K]


def _positions(words):
    """fused words back to scores and places"""
    w = torch.where(words < 0, -(words + 1) | 1 << 31, words)
    s = w & 0xFFFF
    column, row, tile = s >> 6 & 31, s & 31, s >> 5 & 1
    return w >> 16, s >> 11 << 11 | tile << 10 | (row >> 4) << 9 | (column >> 4) << 8 | (row & 15) << 4 | column & 15


def _value(b):
    return torch.where(b >> 15 == 1, -(b & 0x7FFF), b)


def run(rows_of, positions, rows, cores, most):
    """{(lane, row): 2048 positions}. rows_of(lane, row): the scores"""
    shares, all_ = works(positions, rows, cores, most)
    runs, results, out = {}, {}, {}
    for c in reversed(range(cores)):  # senders have higher numbers
        w = all_[c]
        if w is None:
            continue
        x = rows_of(w.lane, w.row)
        at = lambda i: x[i * D.K : i * D.K + (w.tail if i + 1 == w.first + w.chunks else D.K)]  # noqa: E731
        best = _best(torch.cat([_word(at(i), (i % 32) * D.K) for i in range(w.first, w.first + w.chunks)]))
        senders, _ = D.peers(c, cores)
        for i in range(w.children):
            best = _best(torch.cat([best, runs.pop(senders[i])]))
        if w.place:
            runs[c] = best
            continue
        b, p = _positions(best)
        p = torch.where(b == D.NEG_INF, D.NONE, p + (w.block << 16))
        for i in range(w.others):
            b2, p2 = results.pop(senders[shares[w.lane].split + i])
            order = torch.sort(_value(torch.cat([b2, b])), descending=True, stable=True).indices[: D.K]  # the other block first
            b, p = torch.cat([b2, b])[order], torch.cat([p2, p])[order]
        results[c] = b, p
        if w.root:
            out[w.lane, w.row] = torch.cat([p, torch.full((D.K - len(p),), D.NONE)])
            del results[c]
    assert not runs and not results
    return out


def scores(n, seed, values=40):
    """bf16 with many equal numbers, of both signs, with both zeros"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(-values, values, (n,), generator=g).float() / 8
    x[torch.randint(0, n, (n // 50 + 1,), generator=g)] = -0.0
    return x.to(torch.bfloat16).view(torch.int16)


def test_one_position_one_row():
    """One position as row 0, 1, 2 beside any lanes and on any number of cores gives the same 2048, and `judge` agrees. After a
    row's own position are NaN and the largest numbers, which nobody may read as scores."""
    most = 72  # 147,456 positions: up to three blocks
    x = scores(most * D.K, 1)
    bad = torch.tensor([0x7FC0, 0x7F80, 0x7F7F], dtype=torch.int16).repeat(most * D.K // 3)

    def rows_of(positions):
        def f(lane, row):
            n = positions[lane] + row + 1
            return torch.cat([x[:n], bad[n:]])
        return f

    for p in (0, 1804, 2047, 2048, 9000, 65535, 65536, 140000):
        seen = []
        for positions, row, rows, cores in (([p], 0, 1, 110), ([p], 0, 3, 110), ([p - 1], 1, 3, 72), ([5000, p - 2], 2, 3, 110), ([p, 140000, 70000, 3], 0, 3, 110),
                                            ([p] * 4, 0, 1, 37)):
            if min(positions) >= 0:
                lane = positions.index(p - row)
                seen.append(run(rows_of(positions), positions, rows, cores, most)[lane, row])
        assert all(torch.equal(s, seen[0]) for s in seen)
        assert D.judge(seen[0], x, p) is None
        assert int((seen[0] != D.NONE).sum()) == min(p + 1, D.K)


def test_minus_infinity_is_marked():
    x = scores(4096, 2)
    x[100:3000] = D.NEG_INF - (1 << 16)
    got = run(lambda l, r: x, [4095], 1, 110, 2)[0, 0]
    assert D.judge(got, x, 4095) is None and int((got == D.NONE).sum()) == 2048 - (4096 - 2900)


def test_judge_notices():
    x = scores(140000, 3)
    for p in (9000, 139999):
        good = D.in_order(x, p)
        assert D.judge(good, x, p) is None
        first = x[good[0]]
        other = next(i for i in range(1, D.K) if x[good[i]] != first)
        swapped = good.clone()
        swapped[[0, other]] = good[[other, 0]]
        twice = good.clone()
        twice[1] = good[0]
        marked = good.clone()
        marked[-1] = D.NONE
        for wrong in (swapped, twice, marked):
            assert D.judge(wrong, x, p)
    assert D.judge(D.in_order(x, 9000, by_position=True), x, 9000)
    late = D.in_order(x, 139999)
    assert int(late.max()) > 139000 and D.judge(late, x, 139000)


def test_stamp():
    p = torch.arange(65536)
    assert torch.equal(D.stamp(p).sort().values, p) and D.stamp(1803) == int(D.stamp(p)[1803])
    w = _word(torch.zeros(65536, dtype=torch.int16), 0)
    assert torch.equal(_positions(w)[1], p)


def test_pool_rows():
    t = torch.tensor([7, 3, 0])
    assert D.pooled(torch.tensor([5, 2048, D.NONE]), t).tolist() == [7 * 2048 + 5, 3 * 2048, D.NONE]


FORM = dict(lanes=4, rows=3, width=262144, paged=True, block_rows=2048, cores=110)


def test_switch(monkeypatch):
    monkeypatch.setattr(rust, "RAN", {"rust": 0, "cpp": 0, "cpp_because": {}})
    monkeypatch.delenv(rust.SWITCH, raising=False)
    assert not rust.select(**FORM)
    monkeypatch.setenv(rust.SWITCH, "1")
    assert rust.select(**FORM) and not rust.select(**{**FORM, "paged": False})
    assert rust.RAN == {"rust": 1, "cpp": 2, "cpp_because": {"no page table": 1}}
    monkeypatch.setenv(rust.SWITCH, "yes")
    with pytest.raises(ValueError):
        rust.enabled()


def test_forms():
    ok = lambda **k: rust.unsupported(**{**FORM, **k}) is None  # noqa: E731
    assert ok() and ok(rows=1) and ok(lanes=1, rows=4) and ok(rows=4)
    assert not ok(rows=7) and not ok(lanes=5) and not ok(width=2560) and not ok(width=262144 + 2048) and not ok(block_rows=1024) and not ok(cores=47)
    # what it takes always has cores, at the greatest depth
    for lanes in range(1, 5):
        for rows in range(1, 17):
            if ok(lanes=lanes, rows=rows):
                D.deal([262143 - rows] * lanes, rows, 110, MOST)
