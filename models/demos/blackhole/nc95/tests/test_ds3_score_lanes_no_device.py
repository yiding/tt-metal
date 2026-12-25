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


# ---- DS3 A: the live-row score compute (score_live.h) mirrors these LLK sources; a change there must be re-checked
TT = Path("/data/tt-metal") if Path("/data/tt-metal/tt_metal").is_dir() else Path(ttnn.__file__).resolve().parents[2]
SFPU = TT / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu"
LLK = TT / "tt_metal/tt-llk/tt_llk_blackhole"
KDIR = Path(DS.__file__).resolve().parent / "kernels"


def _body(src: str, start: str) -> str:
    """the brace-balanced block that follows the first `start` in src"""
    i = src.index(start)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += src[k] == "{"
        depth -= src[k] == "}"
        if depth == 0:
            return re.sub(r"\s+", " ", src[j:k + 1])
    raise AssertionError(start)


@pytest.mark.skipif(not SFPU.is_dir() or not LLK.is_dir(), reason="no tt-metal LLK sources")
def test_live_compute_mirrors_the_llk_calls():
    api = (TT / "tt_metal/hw/inc/api/compute").resolve()
    relu = (api / "eltwise_unary/relu.h").read_text()
    binsfpu = (api / "eltwise_binary_sfpu.h").read_text()
    # the calls the full path makes (8 iterations, RC): relu_min float form with threshold 0, MUL / ADD fp32 dest
    assert re.search(r"_relu_min_,\s*\(sfpi::vFloat /\*VectorType\*/, APPROX /\*APPROXIMATION_MODE\*/, 8 /\*ITERATIONS\*/, "
                     r"uint32_t /\*T\*/\),\s*idst,\s*VectorMode::RC,\s*0 /\*threshold\*/", relu)
    assert "calculate_sfpu_binary_mul,\n        (APPROX, ckernel::BinaryOp::MUL, 8 /* ITERATIONS */, is_fp32_dest_acc_en)" in binsfpu
    assert ("calculate_sfpu_binary,\n        (APPROX, ckernel::BinaryOp::ADD, 8 /* ITERATIONS */, is_fp32_dest_acc_en, "
            "dst_rounding_mode)") in binsfpu
    # the per-face functions take ITERATIONS as a template argument and step dst_reg once per vector
    rs = (SFPU / "ckernel_sfpu_relu.h").read_text()
    assert ("for (int d = 0; d < iterations; d++) { VecType a = sfpi::dst_reg[0]; v_if(a < threshold) "
            "{ sfpi::dst_reg[0] = threshold; } v_endif; sfpi::dst_reg++; }") in re.sub(r"\s+", " ", rs)
    assert "_relu_min_impl_<VectorType, APPROXIMATION_MODE, ITERATIONS>(ITERATIONS, v_threshold, threshold_sign);" in rs
    bs = (SFPU / "ckernel_sfpu_binary.h").read_text()
    mul = _body(bs, "inline void calculate_sfpu_binary_mul(")
    assert "for (int d = 0; d < ITERATIONS; d++)" in mul and "sfpi::dst_reg++;" in mul and "result = in0 * in1;" in mul
    add = _body(bs, "inline void calculate_sfpu_binary(\n")
    assert "for (int d = 0; d < ITERATIONS; d++)" in add and "result = in0 + in1;" in add
    # the params wrappers: unary starts at the tile, binary at 0; RC = 4 faces of (fn, face step); done after
    up = (LLK / "llk_lib/llk_math_eltwise_unary_sfpu_params.h").read_text()
    bp = (LLK / "llk_lib/llk_math_eltwise_binary_sfpu_params.h").read_text()
    assert "_llk_math_eltwise_sfpu_start_(dst_index);" in up and "_llk_math_eltwise_sfpu_done_();" in up
    assert "_llk_math_eltwise_sfpu_start_(0);" in bp and "_llk_math_eltwise_sfpu_done_();" in bp
    common = (LLK / "llk_lib/llk_math_eltwise_sfpu_common.h").read_text()
    rc = _body(common, "if (vector_mode == VectorMode::RC)")
    assert "for (int face = 0; face < 4; face++) { sfpu_func(args...); _llk_math_eltwise_sfpu_inc_dst_face_addr_(); }" in rc
    step = _body(common, "inline void _llk_math_eltwise_sfpu_inc_dst_face_addr_()")
    assert step == "{ math::inc_dst_addr<8>(); math::inc_dst_addr<8>(); }"
    # the face step is a carriage-return SETRWC (from CR_D, not from the advanced pointer): stopping early is safe
    cm = (LLK / "common/inc/cmath_common.h").read_text()
    assert "TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, num_rows, 0, 0, p_setrwc::SET_D);" in _body(
        cm, "inline void inc_dst_addr()")
    # score_live.h makes those calls with ITERATIONS = NV over faces 0 and 1
    live = re.sub(r"\s+", " ", (KDIR / "score_live.h").read_text())
    assert "_llk_math_eltwise_sfpu_start_(idst); for (int face = 0; face < 2; face++) { _relu_min_<sfpi::vFloat, APPROX, NV, std::uint32_t>(0u); _llk_math_eltwise_sfpu_inc_dst_face_addr_(); } _llk_math_eltwise_sfpu_done_();" in live
    assert "_llk_math_eltwise_sfpu_start_(0); for (int face = 0; face < 2; face++) { calculate_sfpu_binary_mul<APPROX, BinaryOp::MUL, NV, DST_ACCUM_MODE>(in0, in1, out); _llk_math_eltwise_sfpu_inc_dst_face_addr_(); } _llk_math_eltwise_sfpu_done_();" in live
    assert "_llk_math_eltwise_sfpu_start_(0); for (int face = 0; face < 2; face++) { calculate_sfpu_binary<APPROX, BinaryOp::ADD, NV, DST_ACCUM_MODE, DstRoundingMode::Default>(in0, in1, out); _llk_math_eltwise_sfpu_inc_dst_face_addr_(); } _llk_math_eltwise_sfpu_done_();" in live


def test_live_compute_order_matches_the_full_path():
    """the live block makes the full block's SFPU calls in the same order (relu x4, mul x4, add 0+1, 0+2, 0+3), the
    writer reads rows < rows of faces 0 and 1 only, and nv covers rows 0 .. rows-1"""
    src = (KDIR / "score_compute.cpp").read_text()
    live = src[src.index("#if defined(SCORE_LIVE)", src.index("kernel_main")):src.index("return;\n#endif")]
    full = src[src.index("return;\n#endif"):]
    seq = lambda s: re.findall(r"(relu_tile|score_relu_live<nv>|mul_binary_tile|score_mul_live<nv>|add_binary_tile|score_add_live<nv>)\((?!\))([^;]*)\);", s)  # noqa: E731
    norm = lambda s: [(n.replace("score_", "").replace("_live<nv>", "").replace("_tile", "").replace("_binary", ""), a) for n, a in seq(s)]  # noqa: E731
    assert norm(live) == norm(full)
    assert "constexpr int nv = 2 * ((get_named_compile_time_arg_val(\"rows\") + 3) / 4);" in live
    w = (KDIR / "score_writer.cpp").read_text()
    assert "tile[(c >> 4) * 256 + r * 16 + (c & 15)]" in w and "for (uint32_t r = 0; r < rows; ++r)" in w
    for R in range(1, 17):
        nv = 2 * ((R + 3) // 4)
        # vector pair p of faces 0 / 1 holds rows 4p .. 4p + 3: rows 0 .. R-1 lie in pairs < nv / 2
        assert (R - 1) // 4 < nv // 2 and nv <= 8


def test_score_live_switch(monkeypatch):
    """NC95_DSA_SCORE_LIVE: on adds SCORE_LIVE + the rows named arg to the score compute (no new runtime args, the
    program key is the score's own: R is already compile-time in the reader and writer); off or a debug define keeps
    the full path's compute exactly"""
    got = []
    monkeypatch.setattr(DS.F, "compute", lambda src, crs, **kw: got.append(kw) or kw)
    monkeypatch.setattr(DS.F, "kernel_source", lambda name, f: f)
    monkeypatch.setattr(DS, "SCORE_LIVE", True)
    on = DS._score_compute("crs", 3, [])
    assert ("SCORE_LIVE", "1") in on["defines"] and on["named"] == {"kb": DS.KB, "rows": 3}
    monkeypatch.setattr(DS, "SCORE_LIVE", False)
    off = DS._score_compute("crs", 3, [])
    assert off["defines"] == [] and off["named"] == {"kb": DS.KB}
    assert off["unpack_to_dest_fp32"] == on["unpack_to_dest_fp32"] and off["full_sync"] and on["fp32_dest"]
    monkeypatch.setattr(DS, "SCORE_LIVE", True)
    dbg = DS._score_compute("crs", 3, [("SCORE_DEBUG", "1")])
    assert dbg["defines"] == [("SCORE_DEBUG", "1")] and dbg["named"] == {"kb": DS.KB}


# ---- tools/ds3_score_real off the cards: fakes for the target open, the backend's steps and the score ops
def _real_fakes(monkeypatch, bug_rows=None):
    import torch

    from models.demos.blackhole.nc95.tools import ds3_score_real as SR  # noqa: F401
    from models.demos.blackhole.nc95.tools import n38_target_run as TR

    calls = []

    def fake_out(qi, rows, row0, pos, live):
        n = 2048 if pos < 2048 else (pos + 1 + 2047) // 2048 * 2048
        x = torch.arange(rows * n, dtype=torch.int16).view(1, 1, rows, n) + row0 + pos
        if live and bug_rows is not None and rows in bug_rows:
            x = x.clone()
            x[0, 0, rows - 1, 0] += 1
        return SimpleNamespace(cards=[x, x.clone()]), SimpleNamespace(cards=[torch.tensor([n])] * 2)

    def score(qi, wts, ik, pos_f, Sp, cores=None, rt=None, pv=None, row0=0, rows=None):
        calls.append(("score", DS.SCORE_LIVE, rows))
        return fake_out(qi, rows or 3, row0, pos_f, DS.SCORE_LIVE)

    def score_lanes(qi, wts, ik, lanes, cores=None):
        calls.append(("score_lanes", DS.SCORE_LIVE, len(lanes)))
        return [fake_out(qi, rows, row0, pos_f, DS.SCORE_LIVE) for pos_f, rt, pv, row0, rows in lanes]

    class Be:
        seg = 8

        def __init__(self):
            self.n, self.one, self.multi_n = 0, [SimpleNamespace(use_trace=True) for _ in range(4)], {}
            self.eager_steps = 0

        def prefill_chunk(self, lane, toks, stop):
            pass

        def prefill(self, lane, toks, params, spec, logits):
            self.n += 1
            return 7, None, [1, 2]

        def release(self, lane, emitted=(), raw=(), verify=None):
            self.n -= 1

        def spec_step(self, req):
            if not self.one[0].use_trace:
                self.eager_steps += 1
                pos = [r[2] for _, r in sorted(req.items())]
                if len(req) >= 2 and DS.SCORE_LANES:
                    for _ in range(2):  # two DSA layers
                        DS.score_lanes("qi", "w", "ik", [(p, ("b", 3, 262144), "pv", 3 * l, 3) for l, p in enumerate(pos)])
                else:
                    for p in pos:
                        DS.score("qi", "w", "ik", p, 262144, rt=("b", 3, 262144), pv="pv", row0=0, rows=3)
            return {l: ([5, 6], [8, 9]) for l in req}

    be = Be()
    mesh = SimpleNamespace(set_program_cache_misses_allowed=lambda v: calls.append(("misses", v)))
    monkeypatch.setattr(TR, "open_target", lambda a: (mesh, None, be, {"seg": 8}))
    monkeypatch.setattr(TR, "close_target", lambda *x: None)
    monkeypatch.setattr(TR, "counters", lambda m, b: {})
    monkeypatch.setattr(TR, "delta", lambda x, y: {})
    monkeypatch.setattr(DS, "score", score)
    monkeypatch.setattr(DS, "score_lanes", score_lanes)
    monkeypatch.setattr(DS, "SCORE_LIVE", True)
    monkeypatch.setattr(DS, "SCORE_LANES", True)
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda t: t.cards)
    monkeypatch.setattr(ttnn, "to_torch", lambda t: t)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    return be, calls


def _real_prompts(tmp_path):
    import json

    from models.demos.blackhole.nc95.tools import dp14_profile as DP

    f = tmp_path / "p.json"
    f.write_text(json.dumps([{"id": i, "tokens": [k + 1] * n} for k, (i, n) in
                             enumerate(zip(DP.CTX_IDS, (9, 20, 33, 41)))]))
    return str(f)


def test_score_real_compares_every_call_with_the_old_path(tmp_path, monkeypatch):
    import json

    from models.demos.blackhole.nc95.tools import ds3_score_real as SR

    be, calls = _real_fakes(monkeypatch)
    rc = SR.main(["--prompts", _real_prompts(tmp_path), "--out", str(tmp_path / "r.json"), "--warm", "2"])
    r = json.loads((tmp_path / "r.json").read_text())
    assert rc == 0 and r["ok"] and r["error"] is None
    assert [p["point"] for p in r["points"]] == ["ctx:1", "ctx:2", "ctx:3", "ctx:4", "solo:4"]
    assert [p["ids"] for p in r["points"]][-1] == ["t250k"] and be.eager_steps == 5
    assert [p["score_lanes_calls"] for p in r["points"]] == [0, 2, 2, 2, 0]
    assert [p["steps"][0]["compared"] for p in r["points"]] == [2, 8, 12, 16, 2]  # per card, lane and layer
    # each new call (live) is followed by the old path's per-lane calls with the full-tile compute
    assert ("misses", True) in calls and ("score_lanes", True, 4) in calls and ("score", False, 3) in calls
    assert DS.SCORE_LIVE is True
    assert all(d.use_trace for d in be.one)  # the eager sections are closed


def test_score_real_fails_on_a_difference(tmp_path, monkeypatch):
    import json

    from models.demos.blackhole.nc95.tools import ds3_score_real as SR

    _real_fakes(monkeypatch, bug_rows={3})
    rc = SR.main(["--prompts", _real_prompts(tmp_path), "--out", str(tmp_path / "r.json"), "--warm", "0",
                  "--points", "ctx:2"])
    r = json.loads((tmp_path / "r.json").read_text())
    assert rc == 3 and not r["ok"] and r["points"][0]["steps"][0]["equal"] is False
