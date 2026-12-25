# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 paired drafts check (tools/n52_draft_pairs.py): the host half (laws, overlaps, position bookkeeping, the
p-side / q-side split) on synthetic data."""

import torch

from models.demos.blackhole.nc95.tools import n52_draft_pairs as DP
from models.demos.blackhole.nc95.tt import sampling as SM


def test_law_is_exact_probs_at_the_recommended_params():
    g = torch.Generator().manual_seed(1)
    lg = torch.randn(4, 3000, generator=g) * 4
    params = SM.SamplingParams(temperature=1.0, top_p=1.0, min_p=DP.MIN_P)
    for i, sup in enumerate(DP.support(lg)):
        ref = SM.exact_probs(lg[i], params)
        lw = DP.law(sup)
        nz = ref.nonzero()[:, 0].tolist()
        assert sorted(lw) == nz
        assert max(abs(lw[k] - float(ref[k])) for k in nz) < 1e-6


def test_overlap():
    p = {1: 0.5, 2: 0.5}
    assert DP.overlap(p, p) == 1.0
    assert DP.overlap(p, {3: 1.0}) == 0.0
    assert abs(DP.overlap(p, {1: 0.8, 3: 0.2}) - 0.5) < 1e-12


def test_plan_and_tables_positions():
    starts = DP.plan([(80, 92)], 200)
    assert starts == [80, 83, 86]  # p + 3 < 92
    assert DP.plan([(80, 92)], 90) == [80, 83]  # the chain's target p + 5 must exist
    sup = lambda t: (torch.tensor([t], dtype=torch.int32), torch.tensor([0.0]))  # noqa: E731
    steps = [(80, [sup(81), sup(82), sup(83)], [sup(82), sup(83), sup(84)], sup(85))]
    t = DP.tables(steps)
    assert sorted(t["p"]) == [81, 82, 83] and sorted(t["q1"]) == [82, 83, 84] and sorted(t["q2"]) == [85]
    assert all(t[k][x] == {x: 1.0} for k in t for x in t[k])  # token x's law sits at x


def _arms(n, p_shift=False, q_shift=False):
    """synthetic arms over positions 1..n: p laws, q1 / q2 laws; 22's p (p_shift) or 22's q (q_shift) moved"""
    g = torch.Generator().manual_seed(0)
    runs = {}
    for a in DP.ARMS:
        runs[a] = {"p": {}, "q1": {}, "q2": {}}
    for x in range(3, n):
        base = torch.rand(3, generator=g).double()
        p = dict(enumerate((base / base.sum()).tolist()))
        q = dict(enumerate(((base + 0.2) / (base + 0.2).sum()).tolist()))
        moved = {0: 1.0}
        for a in DP.ARMS:
            pv = moved if (p_shift and a[0] == "2") else p
            qv = moved if (q_shift and a == "22") else q
            runs[a]["p"][x], runs[a]["q1"][x], runs[a]["q2"][x] = pv, qv, qv
    return {"s": runs}


def test_score_split():
    r = DP.score(_arms(700))
    for k in ("q1", "q2"):
        for name in DP.COMBOS:
            assert r["drafts"][k][name]["all"]["diff"] == 0.0
    assert r["bitwise_p"]["s"] == {"00=02": True, "22=20": True}
    r = DP.score(_arms(700, p_shift=True))
    d = r["drafts"]["q1"]
    assert d["p_side"]["all"]["diff"] != 0.0 and d["q_side"]["all"]["diff"] == 0.0
    assert d["q_target_hidden"]["all"]["diff"] == 0.0 and r["bitwise_p"]["s"]["22=20"]
    r = DP.score(_arms(700, q_shift=True))
    d = r["drafts"]["q1"]
    assert d["q_side"]["all"]["diff"] != 0.0 and d["p_side"]["all"]["diff"] == 0.0
    assert d["q_drafter_attn"]["all"]["diff"] == 0.0  # only 22's q moved here
    assert "1-256" in d["total"] and "257-512" in d["total"]
    lo, hi = d["q_side"]["all"]["ci95"]
    assert lo <= d["q_side"]["all"]["diff"] <= hi
