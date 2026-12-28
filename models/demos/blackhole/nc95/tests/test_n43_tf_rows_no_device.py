# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tools/n43_tf_rows: the step plan covers only assistant rows, and the scorer."""

import torch

from models.demos.blackhole.nc95.tools import n43_tf_rows as T


def test_plan_rows_and_tail():
    spans = [[2048, 2055], [2100, 2110]]
    assert T.plan(spans, 3) == [(2048, [2048, 2051]), (2100, [2100, 2103, 2106])]
    assert T.plan(spans, 1, 12) == [(2053, [2053, 2054]), (2100, list(range(2100, 2110)))]
    assert T.plan(spans, 3, 10) == [(2100, [2100, 2103, 2106])]
    for R in (1, 3):
        for a0, steps in T.plan(spans, R):
            assert steps[0] == a0 and all(any(a <= p and p + R <= b for a, b in spans) for p in steps)


def test_parse_pass():
    assert T.parse_pass("3:ifb93@3456") == (3, "ifb93", 3456) and T.parse_pass("1:long") == (1, "long", 0)


def test_score_oracle_and_noise(tmp_path):
    torch.manual_seed(0)
    n, D, V = 200, 16, 50
    h, head = torch.randn(n + 1, D), torch.randn(V, D)
    toks = torch.randint(0, V, (n + 1,)).tolist()
    torch.save(h, tmp_path / "s.pt")
    pos = list(range(n))
    exact = h[:n] @ head.t()
    near, far = exact + 0.05 * torch.randn(n, V), exact + 0.5 * torch.randn(n, V)
    runs = {(p, a): (pos, x) for p in ("1:s", "3:s") for a, x in (("chain", near), ("fused", far))}
    res, rows = T.score(runs, {"s": {"tokens": toks}}, str(tmp_path), head)
    k = res["rows1"]["kl"]
    assert k["ratio_ci95"][0] < k["ratio"] < k["ratio_ci95"][1] and k["ratio_ci95"][0] > 1
    ref = exact.log_softmax(-1)
    want = (ref.exp() * (ref - near.log_softmax(-1))).sum(-1)
    assert torch.allclose(torch.tensor(rows["1:s"]["chain"]["kl"]), want, atol=1e-5)
    nll = -ref.gather(1, torch.tensor(toks[1:])[:, None])[:, 0]
    assert abs(res["rows1"]["oracle_nll"] - float(nll.mean())) < 1e-5
    f = res["row_form"]["s"]["chain_rows3_over_rows1"]
    assert f["ratio"] == 1.0 and f["ratio_ci95"] == [1.0, 1.0]
    same = T.score({("1:s", a): (pos, near) for a in T.ARMS}, {"s": {"tokens": toks}}, str(tmp_path), head)[0]
    assert same["rows1"]["kl"]["ratio"] == 1.0 and same["rows1"]["kl_chain_fused"] == 0.0


def test_switch_checks_catch_a_dead_switch_and_a_leak():
    x, y = torch.randn(4, 8), torch.randn(4, 8)
    st = {"chain": {"fused_calls": 0, "new_programs": 9, "replays": 2},
          "fused": {"fused_calls": 2, "new_programs": 3, "replays": 2},
          "again": {"fused_calls": 0, "new_programs": 0, "replays": 2}}
    pos = [0, 1, 2, 3]
    runs = lambda f, g: {("1:s", "chain"): (pos, x), ("1:s", "fused"): (pos, f), ("1:s", "again"): (pos, g)}  # noqa: E731
    assert T.switch_checks(runs(y, x.clone()), st, ["1:s"])["ok"]
    dead = T.switch_checks(runs(x.clone(), x.clone()), st, ["1:s"])
    assert not dead["ok"] and not dead["fused_differs"]
    one = y.clone()
    one[2] = x[2]
    assert not T.switch_checks(runs(one, x.clone()), st, ["1:s"])["ok"]
    leak = x.clone()
    leak[3, 1] += 1e-6 + abs(float(x[3, 1])) * 1e-3
    assert not T.switch_checks(runs(y, leak), st, ["1:s"])["again_bitwise"]
    for arm, key, v in (("chain", "fused_calls", 1), ("again", "fused_calls", 1), ("fused", "fused_calls", 0), ("again", "new_programs", 1), ("fused", "replays", 0)):
        assert not T.switch_checks(runs(y, x.clone()), {**st, arm: {**st[arm], key: v}}, ["1:s"])["ok"]
