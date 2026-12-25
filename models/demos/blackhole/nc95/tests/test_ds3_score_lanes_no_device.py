# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of DS3 (one DSA score program for every lane, tt/fused/dsa_select.score_lanes).

- The core split (dsa_select.lane_cores / lane_assignment, mirrored by score_reader.cpp's LANES setup) over many
  position sets: every live key tile of every lane is scored by exactly one core, every lane has at least one core,
  no core has two lanes, at most cores cores and at most one core per min_tiles tiles; 2 / 3 / 4 lanes, R = 3 and 1,
  a lane at the 2048-key floor beside 250k ones, lanes growing across tile / batch borders between steps.
- score_reader.cpp's lane_cores itself, compiled on the host (g++) and run against the Python mirror.
- lane_tiles = the reader's bound rule; score_lanes_applies.
- The cost model the design note prices C with.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_ds3_score_lanes_no_device.py
"""

from __future__ import annotations

import random
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsa  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import dsa_select as DS  # noqa: E402

CORES = 110
SMAX = 262144
MIN_BUCKET = 8192


def _check_split(nts, cores=CORES):
    n = DS.lane_cores(nts, cores)
    assert len(n) == len(nts) and all(k >= 1 for k in n), (nts, n)
    assert sum(n) <= cores, (nts, n)
    need = [-(-t // DS.MIN_TILES) for t in nts]
    assert all(k <= max(1, nd) for k, nd in zip(n, need)), (nts, n)
    asg = DS.lane_assignment(nts, cores)
    seen = [[0] * t for t in nts]
    groups = [[] for _ in nts]
    for core, a in enumerate(asg):
        if a is None:
            continue
        lane, ci, c0, nc = a
        groups[lane].append((core, ci))
        assert nc >= 1, ("a core of a lane with no tiles", nts, a)
        for t in range(c0, c0 + nc):
            seen[lane][t] += 1
    for lane, s in enumerate(seen):
        assert all(v == 1 for v in s), ("tiles not covered exactly once", nts, lane)
        cs = [c for c, _ in groups[lane]]
        assert cs == list(range(cs[0], cs[0] + len(cs))) and [ci for _, ci in groups[lane]] == list(range(len(cs)))
        assert len(cs) == n[lane]
    return n


def _tiles(pos_rows, base, R):
    return DS.lane_tiles(pos_rows, base, R, SMAX, MIN_BUCKET)


@pytest.mark.parametrize("lanes", [2, 3, 4])
@pytest.mark.parametrize("R", [3, 1])
def test_split_covers_every_tile_once_random(lanes, R):
    rng = random.Random(100 * lanes + R)
    for _ in range(3000):
        ctx = []
        for _ in range(lanes):
            kind = rng.random()
            if kind < 0.2:
                p = rng.randrange(0, 2048)  # the floor: 64 tiles
            elif kind < 0.4:
                p = rng.randrange(SMAX - 4096, SMAX - R)
            else:
                p = rng.randrange(0, SMAX - R)
            ctx.append(p)
        nts = [_tiles([p + r for r in range(R)], p, R) for p in ctx]
        _check_split(nts)


def test_split_edges():
    for nts in ([64, 8192], [64, 64], [64] * 4, [8192] * 4, [64, 64, 64, 8192], [8192, 64], [65, 8191],
                [257, 1030, 3843, 7811], [1, 1], [1, 8192], [1, 1, 1, 1]):
        _check_split(nts)
    # fewer cores than the lanes' minimum would leave a lane without a core: never on the 110-core grid, but the rule
    # still gives each lane one core down to cores = lanes
    for cores in range(4, 12):
        _check_split([64, 64, 7811, 3], cores)


@pytest.mark.parametrize("R", [3, 1])
def test_lanes_growing_across_borders(R):
    """lanes decoding step by step (each step +R accepted at most): the split changes as a lane crosses a 32-key tile,
    a min_tiles batch (4 tiles) and a bucket; every step's split covers every tile once"""
    rng = random.Random(R)
    pos = [2040, 8187, 32760, 262000 - 64]
    for _ in range(400):
        for l in range(4):
            pos[l] = min(SMAX - R - 1, pos[l] + rng.randrange(1, R + 2))
        for lanes in (2, 3, 4):
            nts = [_tiles([p + r for r in range(R)], p, R) for p in pos[:lanes]]
            _check_split(nts)


def test_lane_tiles_is_the_reader_rule():
    assert _tiles([0, 1, 2], 0, 3) == 64  # the 2048-key floor
    assert _tiles([2047], 2047, 1) == 64 and _tiles([2048], 2048, 1) == 65  # ceil32(2049)
    assert _tiles([8189, 8190, 8191], 8189, 3) == 256
    assert _tiles([SMAX - 1], SMAX - 1, 1) == SMAX // 32
    # the bucket caps the bound: base + add past the position never lowers it below the live keys
    for p in range(0, 40000, 997):
        assert _tiles([p], p, 1) * 32 >= p + 1


_CPP_MAIN = r"""
#include <cstdint>
#include <cstdio>
constexpr uint32_t min_tiles = %d;
constexpr uint32_t lanes_max = 4;
%s
int main() {
    uint32_t L, cores;
    while (std::scanf("%%u %%u", &L, &cores) == 2) {
        uint32_t nt[4], n[4];
        for (uint32_t l = 0; l < L; ++l) std::scanf("%%u", &nt[l]);
        lane_cores(nt, L, cores, n);
        for (uint32_t l = 0; l < L; ++l) std::printf("%%u ", n[l]);
        std::printf("\n");
    }
}
"""


def test_kernel_lane_cores_equals_the_python_mirror(tmp_path):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    src = Path(DS.__file__).with_name("kernels").joinpath("score_reader.cpp").read_text()
    m = re.search(r"inline void lane_cores\(.*?\n}\n", src, re.S)
    assert m, "lane_cores not found in score_reader.cpp"
    (tmp_path / "lc.cpp").write_text(_CPP_MAIN % (DS.MIN_TILES, m.group(0)))
    subprocess.run([cxx, "-O1", "-std=c++17", "-o", str(tmp_path / "lc"), str(tmp_path / "lc.cpp")], check=True)
    rng = random.Random(7)
    cases = [(4, [257, 1030, 3843, 7811], 110), (2, [64, 8192], 110), (4, [64, 64, 7811, 3], 5)]
    for _ in range(3000):
        L = rng.choice([2, 3, 4])
        cases.append((L, [rng.choice([64, 65, 256, 257, rng.randrange(64, 8193)]) for _ in range(L)],
                      rng.choice([110, 110, 110, 64, 8, 4])))
    inp = "".join(f"{L} {c} {' '.join(map(str, nts))}\n" for L, nts, c in cases)
    out = subprocess.run([str(tmp_path / "lc")], input=inp, capture_output=True, text=True, check=True).stdout
    got = [list(map(int, line.split())) for line in out.strip().splitlines()]
    assert len(got) == len(cases)
    for (L, nts, c), g in zip(cases, got):
        assert g == DS.lane_cores(nts, c), (nts, c, g)


def _cost(nts_list, cores=CORES, a=41.6, b=3.5):
    """design-note cost model (µs per call): a + b * the most key tiles on one core (DP14 fit: 8k 55.6, 250k 290.1)"""
    old = sum(a + b * -(-nt // min(cores, -(-nt // DS.MIN_TILES))) for nt in nts_list)
    n = DS.lane_cores(nts_list, cores)
    new = a + b * max(-(-nt // k) for nt, k in zip(nts_list, n))
    return old, new


def test_cost_model_keeps_c_over_half_its_low_end():
    """C's design low ends (ms per step, 10 calls, x 0.5): T1 -0.72 / near 8k -0.82 at 4 lanes; the model of the
    split as written must give at least half of those (coordinator's stop rule)"""
    t1 = [257, 1030, 3843, 7811]
    near = [257] * 4
    for nts, low in ((t1, 0.72), (near, 0.82)):
        old, new = _cost(nts)
        saved = (old - new) * 10 / 1e3 * 0.5
        assert saved >= low / 2, (nts, old, new, saved)


def _lp(rts, tables):
    lanes = [SimpleNamespace(rt=rt) for rt in rts]
    sts = [{"pv": SimpleNamespace(table=t)} for t in tables]
    return sts, SimpleNamespace(lanes=lanes, rows=3)


def test_score_lanes_applies(monkeypatch):
    monkeypatch.setattr(DS, "SCORE_LANES", True)
    monkeypatch.setattr(dsa, "RT_WIDTH", 1)
    t = object()
    assert dsa.score_lanes_applies(*_lp([("b0", 3, SMAX), ("b1", 3, SMAX)], [t, t]))
    assert not dsa.score_lanes_applies(*_lp([("b0", 3, SMAX)], [t]))  # one lane: today's call
    assert not dsa.score_lanes_applies(*_lp([("b0", 3, SMAX), None], [t, t]))
    assert not dsa.score_lanes_applies(*_lp([("b0", 3, SMAX), ("b1", 3, 131072)], [t, t]))  # another smax
    assert not dsa.score_lanes_applies(*_lp([("b0", 3, SMAX), ("b1", 3, SMAX)], [t, object()]))
    assert not dsa.score_lanes_applies(*_lp([("b", 3, SMAX)] * 5, [t] * 5))
    monkeypatch.setattr(DS, "SCORE_LANES", False)
    assert not dsa.score_lanes_applies(*_lp([("b0", 3, SMAX), ("b1", 3, SMAX)], [t, t]))
