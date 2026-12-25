# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tt/mmcfg (N32 M-dependence fix): a prefill matmul's fp32 K association (in0_block_w) does not
depend on its row count, for every prefill linear (K, N) at TP2 and the dense DSA attention's score / PV matmuls at
every key width. Pure Python (the specs); opens no device.

The automatic config's model (mmcfg.auto_kind / kind_w) is ttnn's matmul_program_config.cpp rule; the simulator
check (tools: /tmp/n32sim/opcheck.py, lab note 2026-12-20 - nc95 n32 fixed shapes) saw iwq 2D at 192-2048 rows and
1D at 8192, iwp 1D everywhere, as modelled here.
"""

import pytest

from models.demos.blackhole.nc95.config import NC95Dims
from models.demos.blackhole.nc95.tt import mmcfg as C

GRID = (11, 10)  # p150 compute-with-storage grid
TP = 2
ROWS = list(range(32, C.PIN_M + 1, 32))  # every prefill row form / tile-padded dynamic row count up to the chunk


def prefill_linears(d: NC95Dims = NC95Dims(), tp: int = TP) -> dict:
    """(K, N) per card of every matrix ops.linear multiplies prefill rows by (tt/weights.py layouts)."""
    H, Hq = d.gdp_heads // tp, d.att_heads // tp
    nh = d.householders
    return {
        "gdp.wqkvz": (d.dim, H * (d.gdp_dk + nh * d.gdp_dk + nh * d.gdp_dv + d.gdp_dv)),
        "gdp.wdb": (d.dim, 64),
        "gdp.wo": (H * d.gdp_dv, d.dim),
        "dsa.wqkv": (d.dim, Hq * d.att_head_dim + 2 * d.att_head_dim + d.idx_head_dim),
        "dsa.iwq": (d.dim, d.idx_heads * d.idx_head_dim),
        "dsa.iwp": (d.dim, 32),
        "dsa.wo": (Hq * d.att_head_dim, d.dim),
        "moe.gate": (d.dim, d.n_experts),
        "moe.down": (d.dim, d.latent),
        "moe.up": (d.latent, d.dim),
        "moe.sw1": (d.dim, d.shared_hidden // tp),
        "moe.sw2": (d.shared_hidden // tp, d.dim),
        "ffn.w1": (d.dim, d.dense_hidden // tp),
        "ffn.w2": (d.dense_hidden // tp, d.dim),
        "mtp.linear": (2 * d.dim, d.dim),
        "head": (d.dim, d.vocab // tp),
    }


def effective_w(spec: C.Spec) -> int:
    return spec.in0_block_w


def test_auto_model_matches_sim():
    # the sim's observed programs (iwq / iwp at 192, 256, 2048, 8192 rows)
    assert [C.auto_kind(m, 512) for m in (192, 256, 2048, 8192)] == ["2d", "2d", "2d", "1d_in1"]
    assert {C.auto_kind(m, 32) for m in (192, 256, 2048, 8192)} == {"1d_in1"}
    # the M-dependence the fix removes: the automatic in0_block_w flips with M
    kt = 3072 // 32
    assert C.kind_w(C.auto_kind(2048, 512), kt, 11) != C.kind_w(C.auto_kind(8192, 512), kt, 11)
    assert C.kind_w(C.auto_kind(160, 2048), kt, 11) != C.kind_w(C.auto_kind(256, 2048), kt, 11)


@pytest.mark.parametrize("name", sorted(prefill_linears()))
def test_linear_in0_block_w_m_invariant(name):
    k, n = prefill_linears()[name]
    specs = {m: C.linear_spec(m, k, n, GRID) for m in ROWS}
    ws = {effective_w(s) for s in specs.values()}
    assert len(ws) == 1, (name, k, n, {m: s.in0_block_w for m, s in specs.items()})
    w = ws.pop()
    assert (k // 32) % w == 0
    # the chunk keeps the automatic program (its bits and speed); the kind is always the automatic one at that M
    assert specs[C.PIN_M].auto
    for m, s in specs.items():
        assert s.kind == C.auto_kind(m, n), (name, m, s)
        if not s.auto:  # an explicit config of the automatic kind: blocks tile the per-core block, fp32 subblock <= 4
            assert s.per_core_M % s.out_block_h == 0 and s.per_core_N % s.out_block_w == 0, (name, m, s)
            assert s.out_block_h % s.out_subblock_h == 0 and s.out_block_w % s.out_subblock_w == 0
            assert s.out_subblock_h * s.out_subblock_w <= 4
            assert s.out_block_h * s.out_block_w <= C.MAX_OUT_TILES
            assert s.grid[0] <= GRID[0] and s.grid[1] <= GRID[1]
            if s.kind == "2d":  # every row / column tile has a core
                assert s.per_core_M * s.grid[1] >= -(-m // 32) and s.per_core_N * s.grid[0] >= -(-n // 32)


def test_linear_no_k_split_assumption():
    # no nc95 K tile count divides by the grid width: 2D never takes the Kt / grid_x block (which L1 could shrink
    # with M); every pinned w is 1 or 2
    for k, n in prefill_linears().values():
        assert (k // 32) % GRID[0] != 0
        assert C.linear_spec(C.PIN_M, k, n, GRID).in0_block_w in (1, 2)


@pytest.mark.parametrize("c", [32, 64, 96, 128])
def test_attention_in0_block_w_key_width_invariant(c):
    d = NC95Dims()
    Hq = d.att_heads // TP
    sps = list(range(32, 2048 + 1, 32)) + list(range(4096, 262144 + 1, 2048))
    sc = {C.score_spec(c, d.att_head_dim, sp, GRID) for sp in sps}
    isc = {C.score_spec(c, d.idx_head_dim, sp, GRID) for sp in sps}
    assert {s.in0_block_w for s in sc} == {2} and {s.kind for s in sc} == {"1d_in0"}
    assert {s.in0_block_w for s in isc} == {2} and {s.kind for s in isc} == {"1d_in0"}
    pv = {C.pv_spec(Hq, c, sp, d.att_head_dim, GRID) for sp in sps}
    assert len(pv) == 1  # PV's config does not even see the key width (K): w 1, masked keys add +0 last
    (s,) = pv
    assert s.kind == "2d" and s.in0_block_w == 1 and not s.auto


@pytest.mark.parametrize("tp", [1, 2])
def test_pv_spec_covers_rows(tp):
    d = NC95Dims()
    Hq = d.att_heads // tp
    for c in (32, 64, 96, 128):
        s = C.pv_spec(Hq, c, 2048, d.att_head_dim, GRID)
        assert s.grid[0] <= GRID[0] and s.grid[1] <= GRID[1]
        assert s.per_core_M * s.grid[1] >= Hq * (c // 32) and s.per_core_M % (c // 32) == 0  # whole batches per row
        assert s.per_core_M % s.out_block_h == 0 and s.out_block_h % s.out_subblock_h == 0


def test_attention_row_count_invariant():
    d = NC95Dims()
    Hq = d.att_heads // TP
    for sp in (160, 192, 256, 1024, 2048, 8192):
        assert {C.score_spec(c, d.att_head_dim, sp, GRID).in0_block_w for c in (32, 64, 96, 128)} == {2}
        assert {C.pv_spec(Hq, c, sp, d.att_head_dim, GRID).in0_block_w for c in (32, 64, 96, 128)} == {1}


def test_pin_off_is_auto(monkeypatch):
    monkeypatch.setattr(C, "PIN", False)
    assert C.linear_config(None, None) is None
