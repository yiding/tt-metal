# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the indexer's scores in Rust (tt/fused/dsa_select: score, score_lanes, kernels/score.rs and share.rs).

- Which core scores what (share.rs, compiled for this machine), over many sets of positions: every tile of every lane is scored by
  exactly one core, every lane has at least one core, no core has two lanes, and none is taken for fewer than 4 tiles; 1 to 4 lanes,
  lanes that grow across the borders of tiles and buckets from step to step.
- What a call gives the kernel, one program for flat and paged keys each, whatever the positions, and the forms that are refused.
- When a step's lanes go together (dsa.score_lanes_applies).
The kernel itself: tools/score_rust_check.py, on the simulator or a card."""

import array
import glob
import os
import random
import shutil
import subprocess
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import Tensor, library  # noqa: E402,F401
from models.demos.blackhole.nc95.tests.test_small_rust_no_device import small  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import dsa  # noqa: E402
from models.demos.blackhole.nc95.tt import fused as F  # noqa: E402
from models.demos.blackhole.nc95.tt.decode import MIN_BUCKET, bucket  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import dsa_select as DS  # noqa: E402

CORES, SMAX, LEAST = 110, 262144, 4
KERNELS = os.path.dirname(DS.SCORE)

# ------------------------------------------------------------------------------------------------ share.rs
HOST = """
mod share;
use share::*;
use std::io::Read;
fn main() {
    let mut x = Vec::new(); std::io::stdin().read_to_end(&mut x).unwrap();
    let x: Vec<u32> = x.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut out: Vec<u8> = Vec::new();
    for c in x.chunks(6) {
        let (lanes, cores) = (c[0] as usize, c[1]);
        let of: [Share; LANES] = core::array::from_fn(|l| Share { lane: 0, i: 0, n: 0, start: 0, end: c[2 + l], search: 7 + l as u32, positions: [l as u32; ROWS] });
        for core in 0..cores {
            let s = share(of, lanes, core, cores);
            assert_eq!(Share::of(s.words()).words(), s.words());
            assert!(s.n == 0 || s.search == 7 + s.lane as u32 && s.positions == [s.lane as u32; ROWS]);
            for w in [s.lane as u32, s.i, s.n, s.start, s.end] { out.extend(w.to_le_bytes()) }
        }
    }
    std::io::Write::write_all(&mut std::io::stdout(), &out).unwrap();
}
"""


@pytest.fixture(scope="module")
def shares(tmp_path_factory):
    """[(the lanes' tiles, cores)] -> for each, every core's (lane, which of the lane's cores, their number, its first tile, the end)"""
    tmp = tmp_path_factory.mktemp("share")
    found = [shutil.which("rustc"), *sorted(glob.glob(os.path.expanduser("~/.rustup/toolchains/*/bin/rustc")))]
    (tmp / "none.rs").write_text("fn main() {}")
    works = lambda r: subprocess.run([r, "-o", tmp / "none", tmp / "none.rs"], capture_output=True).returncode == 0  # noqa: E731
    rustc = next((r for r in found if r and works(r)), None)
    if rustc is None:
        pytest.skip("no rustc for this machine (the kernels' toolchain has only the one for the cores)")
    shutil.copy(os.path.join(KERNELS, "share.rs"), tmp)
    (tmp / "main.rs").write_text(HOST)
    subprocess.run([rustc, "--edition", "2021", "-O", "-C", "overflow-checks=on", "-o", tmp / "main", tmp / "main.rs"], check=True)

    def of(sets):
        words = array.array("I", [w for tiles, cores in sets for w in (len(tiles), cores, *tiles, *[0] * (4 - len(tiles)))])
        out = array.array("I")
        out.frombytes(subprocess.run([tmp / "main"], input=words.tobytes(), stdout=subprocess.PIPE, check=True).stdout)
        rows, at = [tuple(out[i : i + 5]) for i in range(0, len(out), 5)], 0
        for tiles, cores in sets:
            yield tiles, cores, rows[at : at + cores]
            at += cores
        assert at == len(rows)
    return of


def check(tiles, cores, got):
    """the lanes' numbers of cores"""
    n = [next((x[2] for x in got if x[2] and x[0] == l), 0) for l in range(len(tiles))]
    assert all(n) and sum(n) <= cores and all(k <= max(1, -(-t // LEAST)) for k, t in zip(n, tiles)), (tiles, n)
    want = [(l, i) for l, k in enumerate(n) for i in range(k)]  # each lane's cores one after the other
    assert [x[:2] for x in got if x[2]] == want and all(x[2] == n[x[0]] for x in got if x[2]) and all(x[2] for x in got[: len(want)]), (tiles, got)
    for l, t in enumerate(tiles):
        parts = [x[3:] for x in got if x[2] and x[0] == l]
        assert parts[0][0] == 0 and parts[-1][1] == t and all(a[1] == b[0] for a, b in zip(parts, parts[1:])), (tiles, parts)
        assert all(0 <= b - a - t // n[l] <= 1 for a, b in parts) and all(b > a for a, b in parts)
    assert all(x[3] == x[4] for x in got if not x[2])
    return n


def tiles_of(position, rows):
    """score.rs: the lane's tiles with a key that a row can see"""
    return min((position + rows - 1) // 32 + 1, max(bucket(position + rows, SMAX), DS.TOPK) // 32)


def test_each_tile_has_one_core(shares):
    rng, sets = random.Random(1), []
    for lanes in (1, 2, 3, 4):
        for rows in (1, 3, 4):
            for _ in range(500):
                kinds = (rng.randrange(0, 2048), rng.randrange(SMAX - 4096, SMAX - rows), rng.randrange(0, SMAX - rows), rng.randrange(0, SMAX - rows))
                sets.append(([tiles_of(rng.choice(kinds), rows) for _ in range(lanes)], rng.choice((110, 110, 109, 64, 8, 4))))
    sets += [(t, 110) for t in ([1], [8192], [64, 8192], [64] * 4, [8192] * 4, [1, 1], [1, 1, 1, 1], [1, 8192], [65, 8191], [257, 1030, 3843, 7811])]
    sets += [([64, 64, 7811, 3], cores) for cores in range(4, 12)]
    for x in shares(sets):
        check(*x)


@pytest.mark.parametrize("rows", [3, 1])
def test_lanes_that_grow(shares, rows):
    """step by step across borders of tiles, of the 4 tiles that are worth a core, and of a bucket"""
    rng, position, sets = random.Random(rows), [2040, 8187, 32760, SMAX - 1500], []
    for _ in range(300):
        position = [min(SMAX - rows - 1, p + rng.randrange(1, rows + 2)) for p in position]
        sets += [([tiles_of(p, rows) for p in position[:lanes]], CORES) for lanes in (1, 2, 3, 4)]
    for x in shares(sets):
        check(*x)


def test_no_lane_waits_for_a_longer_one(shares):
    """The most tiles of a core with all lanes in one program, against one program for each lane after the other: the reason for score_lanes
    (for lanes of the same great length it makes no difference)"""
    for tiles, cores, got in shares([([257, 1030, 3843, 7811], CORES), ([257] * 4, CORES), ([8192] * 4, CORES), ([64, 8192], CORES)]):
        most = max(x[4] - x[3] for x in got)
        alone = [-(-t // min(cores, -(-t // LEAST))) for t in tiles]
        assert most <= 1.15 * sum(tiles) / cores and most <= 1.02 * sum(alone), (tiles, most, alone)


# ------------------------------------------------------------------------------------------------ the call
class Shaped(Tensor):
    def __init__(self, shape, address, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        super().__init__(shape, address)
        self.dtype, self.layout, self.padded_shape = dtype, layout, tuple(-(-v // 32) * 32 if i > 1 and layout == ttnn.TILE_LAYOUT else v for i, v in enumerate(shape))


@pytest.fixture
def ran(small, monkeypatch):  # noqa: F811
    new, small.ran = iter(range(1000, 9000, 8)), []
    monkeypatch.setattr(F, "allocate", lambda shape, dtype, layout, mesh: Shaped(tuple(shape), next(new), dtype, layout))
    monkeypatch.setattr(F, "run", lambda io, d: small.ran.append([t.address for t in io]))
    return small


def inputs(rows):
    return Shaped((1, 1, rows, 512), 1), Shaped((1, 1, rows, 4), 2, ttnn.float32), Shaped((1, 1, SMAX, 128), 3)


def lanes_of(n, rows=3, smax=SMAX, table=Tensor((1, 1, 32, 128), 4)):
    views = [SimpleNamespace(table=table, lane=l, lbs=11, rows=SMAX, width=128) for l in range(n)]
    return [(Tensor((1, 1, rows, 1), 10 + l), (Tensor((1, 1, 1, 1), 20 + l), rows, smax), v, l * rows, rows) for l, v in enumerate(views)]


def test_lanes_in_one_program(ran):
    qi, w, keys = inputs(12)
    out = DS.score_lanes(qi, w, keys, lanes_of(4))
    ((source, constants, tensors, at, shared),) = ran.built
    assert source == DS.SCORE and constants == dict(WIDTH=SMAX, TABLE=128) and [a for _, a in at] == [dict(core=i) for i in range(110)]
    assert [t.address for t in tensors["at"]] == [10, 11, 12, 13, 20, 21, 22, 23] and tensors["table"].address == 4
    assert [(tuple(s.shape), tuple(e.shape)) for s, e in out] == [((1, 1, 3, SMAX), (1, 1, 1, 1))] * 4 and list(zip(tensors["out"], tensors["length"])) == out
    assert shared == dict(cores=110, lanes=4, rows=3, first=[0, 3, 6, 9], entry=[0, 1, 2, 3], shift=11, paged=True, fixed=0, add=3, least=MIN_BUCKET, most=SMAX)
    # What the launch waits for, and what it writes, is there
    assert ran.ran == [[1, 3, 2, 10, 11, 12, 13, 20, 21, 22, 23, 4, *(t.address for x in zip(*out) for t in x)]]


def test_one_program_for_every_position_and_row_count(ran):
    qi, w, keys = inputs(12)
    for rows in (3, 1, 2):
        DS.score_lanes(qi, w, keys, lanes_of(3, rows))
    assert len(ran.built) == 1 and ran.renewed == 2


def test_a_lane_alone(ran):
    qi, w, keys = inputs(3)
    position, base = Tensor((1, 1, 3, 1), 10), Tensor((1, 1, 1, 1), 20)
    (s, _), (s2, _) = DS.score(qi, w, keys, position, 4096), DS.score(qi, w, keys, position, 0, rt=(base, 3, SMAX - 32))
    flat = [(b[1], [t and t.address for t in b[2]["at"]], b[2]["table"], b[4]) for b in ran.built]
    none = dict(cores=110, lanes=1, rows=3, first=[0] * 4, entry=[0] * 4, shift=0, paged=False, least=MIN_BUCKET)
    assert flat[0] == (dict(WIDTH=4096, TABLE=16), [10] + [None] * 7, None, none | dict(fixed=4096, add=0, most=4096))
    assert flat[1] == (dict(WIDTH=SMAX, TABLE=16), [10, None, None, None, 20, None, None, None], None, none | dict(fixed=0, add=3, most=SMAX - 32))
    assert s.shape == (1, 1, 3, 4096) and s2.shape == (1, 1, 3, SMAX)


def test_forms_without_a_kernel(ran):
    qi, w, keys = inputs(12)
    lanes, other = lanes_of(4), Tensor((1, 1, 32, 128), 99)
    def refused(lanes, sp=None, qi=qi, w=w):
        why = DS.unsupported(qi, w, keys, lanes, sp)
        if why:
            with pytest.raises(ValueError, match="score: there is no kernel for this form"):
                DS._scores(qi, w, keys, lanes, sp, None)
        return why
    assert refused(lanes) is None
    assert refused(lanes + lanes[:1]) == "5 lanes" and refused([]) == "0 lanes"
    p, rt, v, row0, n = lanes[1]
    for x in ((p, None, v, row0, n), (p, rt, None, row0, n), (p, rt, v, row0, n - 1), (p, (rt[0], 4, SMAX), v, row0, n), (p, (rt[0], 3, 4096), v, row0, n)):
        assert refused([lanes[0], x]) == "lanes of different forms"
    assert refused([lanes[0], (p, rt, SimpleNamespace(**{**vars(v), "table": other}), row0, n)]) == "two page tables"
    assert refused([(p, rt, v, 10, 3)]) == "rows 10 to 12" and refused([(p, None, None, 0, 1)] * 2, 4096) == "several lanes without a pool"
    for sp in (1024, 4097, 2 * SMAX):
        assert refused([(p, None, None, 0, 1)], sp) == f"{sp} keys"
    assert "FLOAT32" in refused(lanes, w=Shaped((1, 1, 12, 4), 2)).upper() or refused(lanes, w=Shaped((1, 1, 12, 4), 2))


def test_the_kernels_constants():
    score, share = (open(os.path.join(KERNELS, n)).read() for n in ("score.rs", "share.rs"))
    assert "#![forbid(unsafe_code)]" in score and "unsafe" not in share + score.replace("#![forbid(unsafe_code)]", "")
    assert f"LANES: usize = {DS.LANES_MAX};" in share and f"ROWS: usize = {DS.ROWS_MAX};" in share and f"const LEAST: u32 = {LEAST};" in share
    assert f"const CHUNK: u32 = {DS.TOPK};" in score


# ------------------------------------------------------------------------------------------------ dsa.score_lanes_applies
def test_when_lanes_go_together(monkeypatch):
    def applies(rts, tables):
        return dsa.score_lanes_applies([{"pv": SimpleNamespace(table=t)} for t in tables], SimpleNamespace(lanes=[SimpleNamespace(rt=rt) for rt in rts], rows=3))

    monkeypatch.setattr(dsa, "RT_WIDTH", 1)
    t = object()
    assert applies([("b0", 3, SMAX), ("b1", 3, SMAX)], [t, t])
    assert not applies([("b0", 3, SMAX)], [t])
    assert not applies([("b0", 3, SMAX), None], [t, t])
    assert not applies([("b0", 3, SMAX), ("b1", 3, 131072)], [t, t])  # another smax
    assert not applies([("b0", 3, SMAX), ("b1", 3, SMAX)], [t, object()])
    assert not applies([("b", 3, SMAX)] * 5, [t] * 5)
