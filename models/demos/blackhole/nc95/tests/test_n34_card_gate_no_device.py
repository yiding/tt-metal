# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 card gate, fronts at a grid start: the only allowed difference vs the cold prefill is mtp_row's rewrite of
drafter row s-1 (and the drafter output g), each at most DRAFTER_ROW_TOL."""

import hashlib

import pytest
import torch

from models.demos.blackhole.nc95.tools.n34_card_gate import DRAFTER_ROW_TOL, grid_start_check

MTP = "dsa3_"
S = 8192  # grid start: row s-1 = 8191 = tile 255, row 31 of the tile
ROWS = S + 64


def tiles(x):
    return tuple(hashlib.sha1(x[i : i + 32].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
                 for i in range(0, x.shape[0], 32))


def states(dc=None, dg=0.0):
    """cold and continuation (hash, values) for one MTP cache k on 2 cards plus g; dc(x) perturbs the continuation"""
    g0 = torch.randn(1, 1, 32, 64, generator=torch.Generator().manual_seed(1))
    k0 = torch.randn(ROWS, 64, generator=torch.Generator().manual_seed(2))
    k1 = k0.clone()
    if dc is not None:
        dc(k1)
    g1 = g0.clone()
    g1[..., 0, 0] += dg
    t = (S - 1) // 32
    hcold = {"t0": 5, "g": "g0", "h_last": "h", f"{MTP}k": [tiles(k0)] * 2, "gdp0": ["x"]}
    hcont = {"t0": 5, "g": "g0" if dg == 0 else "g1", "h_last": "h", f"{MTP}k": [tiles(k1)] * 2, "gdp0": ["x"]}
    vcold = {"g": [g0, g0], f"{MTP}k": [k0[t * 32 : t * 32 + 32]] * 2}
    vcont = {"g": [g1, g1], f"{MTP}k": [k1[t * 32 : t * 32 + 32]] * 2}
    return hcold, hcont, vcold, vcont


def run(**kw):
    hcold, hcont, vcold, vcont = states(**kw)
    return grid_start_check(hcold, hcont, S, MTP, vcold, vcont)


def test_identical_passes():
    assert run() == ([], 0.0)


def test_small_drafter_row_and_g_difference_passes_and_reports_max():
    bad, mx = run(dc=lambda k: k.__setitem__((S - 1, 3), k[S - 1, 3] + 0.001), dg=0.002)
    assert bad == []
    assert 0 < mx <= DRAFTER_ROW_TOL


@pytest.mark.parametrize("where", ["cache", "g"])
def test_difference_above_limit_fails(where):
    if where == "cache":
        bad, mx = run(dc=lambda k: k.__setitem__((S - 1, 3), k[S - 1, 3] + 0.5))
        assert bad == [f"{MTP}k"]
    else:
        bad, mx = run(dg=0.5)
        assert bad == ["g"]
    assert mx > DRAFTER_ROW_TOL


def test_nan_fails():
    bad, _ = run(dc=lambda k: k.__setitem__((S - 1, 3), float("nan")))
    assert bad == [f"{MTP}k"]


@pytest.mark.parametrize("row", [S - 2, S - 32, S, S + 40, 0])
def test_neighbouring_row_fails(row):
    """same tile (S-2, S-32), next tiles (S, S+40) and far rows: never allowed, however small"""
    bad, _ = run(dc=lambda k: k.__setitem__((row, 3), k[row, 3] + 0.001))
    assert bad == [f"{MTP}k"]


def test_target_keys_stay_bitwise():
    hcold, hcont, vcold, vcont = states()
    for k, v in (("h_last", "h2"), ("t0", 6), ("gdp0", ["y"])):
        h2 = dict(hcont, **{k: v})
        assert grid_start_check(hcold, h2, S, MTP, vcold, vcont)[0] == [k]
    h2 = dict(hcont, dsa0_k=[("a",)])
    hc2 = dict(hcold, dsa0_k=[("b",)])
    assert grid_start_check(hc2, h2, S, MTP, vcold, vcont)[0] == ["dsa0_k"]
