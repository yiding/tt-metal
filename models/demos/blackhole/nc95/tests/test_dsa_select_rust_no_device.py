# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DSA's selection for all lanes in one program (tt/fused/dsa_select/deal.py, rust.py), without a device: the deal of the
cores, and that a row's result depends on nothing but its scores and its position."""

import array
import glob
import os
import random
import shutil
import subprocess

import pytest
import torch

from models.demos.blackhole.nc95.tt.fused.dsa_select import deal as D
from models.demos.blackhole.nc95.tt.fused.dsa_select import rust

MOST = 128  # chunks of 262,144 positions
EDGES = [0, 1, 2045, 2046, 2047, 2048, 6143, 8111, 9000, 32744, 65533, 65534, 65535, 65536, 65537, 122879, 131070, 131071, 131072,
         196607, 196608, 249999, 262141]


def cases(n=300, seed=5):
    r = random.Random(seed)
    yield from (([p], rows, cores) for p in EDGES for rows in (1, 3, 4) for cores in (109, 72, 37))
    yield from (([p] * 4, rows, cores) for p in EDGES for rows in (1, 3, 4) for cores in (109, 72))
    for _ in range(n):
        lanes = r.randint(1, 4)
        yield [r.choice((r.choice(EDGES), r.randrange(262142), r.randrange(9000))) for _ in range(lanes)], r.choice((1, 3, 4)), r.choice((109, 96, 72))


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


def test_each_core_waits_for_what_its_partners_send_in_order():
    """Both ends count on their own, from the row's position. For each core: the senders of its runs, then those of its blocks,
    in the order of their turns, are exactly the cores that send to it with these turns; nobody else sends anything, also
    where a row has a chunk or a block less than its lane's last one, and cores without work are left out. Every sender has a
    higher number than its receiver, so waiting for turns in order can't go round in a circle."""
    short = idle = 0
    for positions, rows, cores in cases():
        shares, all_ = works(positions, rows, cores)
        for link in ("run", "block"):
            to = {}
            for c, w in enumerate(all_):
                if w and not w.root and (link == "run") == (w.place != 0):
                    partner, turn = D.peers(c, cores)[1]
                    assert partner < c and all_[partner] is not None
                    to.setdefault(partner, []).append((turn, c))
            for c, w in enumerate(all_):
                senders, _ = D.peers(c, cores)
                if w is None:
                    assert c not in to
                    idle += 1
                    continue
                split = shares[w.lane].split
                turns = range(w.children) if link == "run" else range(split, split + w.others)
                assert [(i, senders[i]) for i in turns] == sorted(to.get(c, []))
                short += link == "run" and w.place == 0 and w.children < split
    assert short > 100 and idle > 100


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
    """the deals that the design note counts with, 109 cores"""
    want = {(8111,): 1, (32744,): 1, (65000,): 1, (122879,): 2, (250000,): 4, (8111,) * 4: 1, (32744,) * 4: 2, (122879,) * 4: 8, (250000,) * 4: 16,
            (1803, 8111, 32744, 122879): 4}
    for positions, most in want.items():
        assert max(w.chunks for w in filter(None, works(positions, 3, 109)[1])) == most, positions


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
    assert not ok(rows=7) and not ok(lanes=5) and not ok(width=2560) and not ok(width=262144 + 2048) and not ok(block_rows=1024) and not ok(cores=48) and ok(cores=49)
    # what it takes always has cores, at the greatest depth
    for lanes in range(1, 5):
        for rows in range(1, 17):
            if ok(lanes=lanes, rows=rows):
                D.deal([262143 - rows] * lanes, rows, 109, MOST)


def test_lanes_of_different_shapes_take_the_ops():
    assert rust.unsupported(**FORM, alike=False) == "lanes of different shapes"


def test_arguments_of_the_cores():
    """The kernel's arguments have each core's partners as `peers` says, the same for both trees, and nothing about positions."""
    from types import SimpleNamespace

    noc = [(100 + c, 200 + c) for c in range(109)]
    args = rust.core_args(SimpleNamespace(Args=SimpleNamespace), noc, pages=[2, 0], first=[0, 3])
    for c, a in enumerate(args):
        senders, to = D.peers(c, 109)
        assert a.core == c and a.runs == a.blocks == [noc[s] for s in senders]
        assert a.run == a.block == (None if to is None else (noc[to[0]], to[1]))
        assert a.pages == [2, 0, 0, 0] and a.first == [0, 3, 0, 0]


def test_calls_that_share_an_output(monkeypatch):
    """Each lane's rows go to their place in the output of its call (sparse_attend.call_plan)."""
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt.fused.sparse_attend import call_plan
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    ran = []
    monkeypatch.setattr(rust, "RAN", {"rust": 0, "cpp": 0, "cpp_because": {}})
    monkeypatch.setattr(rust, "run", lambda lanes, mesh: ran.append(lanes))
    monkeypatch.setattr(fp, "allocate", lambda shape, *_: tuple(shape))
    table = object()
    for lanes in range(1, 5):
        for rows in (1, 3):
            sc = [SimpleNamespace(shape=(1, 1, rows, 262144), device=lambda: mesh) for _ in range(lanes)]
            views = [SimpleNamespace(table=table, bs=2048, lane=l) for l in range(lanes)]
            calls = call_plan(lanes, rows)
            monkeypatch.setenv(rust.SWITCH, "0")
            assert rust.pool_rows(sc, [None] * lanes, views, calls) is None and not ran  # tools give no positions
            monkeypatch.setenv(rust.SWITCH, "1")
            outs = rust.pool_rows(sc, [[l] * rows for l in range(lanes)], views, calls)
            assert [o[-2] for o in outs] == [n for _, n, _ in calls]
            (got,) = ran
            assert [p for _, p, _, _, _ in got] == list(range(lanes))
            of = [i for i, (_, _, ls) in enumerate(calls) for _ in ls]
            assert [(o, r) for *_, o, r in got] == [(outs[i], l * rows - calls[i][0]) for l, i in enumerate(of)]
            ran.clear()


HOST = """
mod deal;
use std::io::Read;
fn main() {
    let mut x = Vec::new(); std::io::stdin().read_to_end(&mut x).unwrap();
    let x: Vec<u32> = x.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut out: Vec<u8> = Vec::new();
    for c in x.chunks(8) {
        let (lanes, rows, cores, most, p) = (c[0] as usize, c[1], c[2], c[3], &c[4..4 + c[0] as usize]);
        let shares = deal::deal(p, rows, cores, most).expect("cores");
        for s in shares { assert_eq!(s, deal::Share::of(s.word())); for w in [s.base, s.span, s.split] { out.extend(w.to_le_bytes()) } }
        for core in 0..cores {
            let w = deal::Work::of(core, &shares[..lanes], p, rows, most).map_or([u32::MAX; deal::WORDS], |w| w.words());
            for w in w { out.extend(w.to_le_bytes()) }
        }
    }
    std::io::Write::write_all(&mut std::io::stdout(), &out).unwrap();
}
"""


def rusts_deal(tmp_path, sets):
    """deal.rs, compiled for the host: for each (positions, rows, cores, most), its numbers"""
    found = [shutil.which("rustc"), *sorted(glob.glob(os.path.expanduser("~/.rustup/toolchains/*/bin/rustc")))]
    (tmp_path / "none.rs").write_text("fn main() {}")
    works_ = lambda r: subprocess.run([r, "-o", tmp_path / "none", tmp_path / "none.rs"], capture_output=True).returncode == 0  # noqa: E731
    rustc = next((r for r in found if r and works_(r)), None)
    if rustc is None:
        pytest.skip("no rustc for this machine (the kernels' toolchain has only the one for the cores)")
    shutil.copy(os.path.join(rust.KDIR, "deal.rs"), tmp_path)
    (tmp_path / "main.rs").write_text(HOST)
    subprocess.run([rustc, "--edition", "2021", "-O", "-C", "overflow-checks=on", "-o", tmp_path / "main", tmp_path / "main.rs"], check=True)
    words = array.array("I", [w for p, rows, cores, most in sets for w in (len(p), rows, cores, most, *p, *[0] * (4 - len(p)))])
    out = array.array("I")
    out.frombytes(subprocess.run([tmp_path / "main"], input=words.tobytes(), stdout=subprocess.PIPE, check=True).stdout)
    return out.tolist()


def pythons_deal(positions, rows, cores, most):
    shares, all_ = works(positions, rows, cores, most)
    out = [x for s in shares for x in (s.base, s.span, s.split)] + [0] * 3 * (4 - len(shares))
    for w in all_:
        out += [w.lane, w.row, w.block, w.place, w.first, w.chunks, w.tail, w.children, w.others] if w else [0xFFFFFFFF] * 9
    return out


def test_rusts_deal(tmp_path):
    """the kernel's deal against deal.py, on random sets of positions. NC95_SELECT_DEAL_SETS: how many"""
    n = int(os.environ.get("NC95_SELECT_DEAL_SETS", "3000"))
    sets = [(*c, most) for most in (MOST, 1, 36, 72) for c in cases(n // 4, seed=most) if most == MOST or len(c[0]) > 1]
    got, at = rusts_deal(tmp_path, sets), 0
    for s in sets:
        want = pythons_deal(*s)
        assert got[at : at + len(want)] == want, s
        at += len(want)
    assert at == len(got) and len(sets) > n // 2
