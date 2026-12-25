# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tools/n38_tf_rows (the N38 accuracy gate's host half and its arm bookkeeping)."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tools import n38_tf_rows as T


def test_rename_arms_maps_n43_names():
    assert T.rename_arms({"kl_chain_fused": 1, "kl": {"chain": 2, "fused": 3}}) == {"kl_off_on": 1,
                                                                                     "kl": {"off": 2, "on": 3}}


def test_cache_counts_and_delta():
    assert T._cache_counts(None) is None and T._delta(None, None) is None
    total = SimpleNamespace(hits=10, misses=2, admissions=1, evictions=1)
    cp = SimpleNamespace(cpu_calls=3, cpu_pairs=5, manager=SimpleNamespace(policy=SimpleNamespace(total=total),
                                                                            dropped_misses=0))
    a = T._cache_counts(cp)
    cp.cpu_calls, cp.cpu_pairs, total.hits, total.misses = 4, 9, 30, 6
    total.admissions = 3
    assert T._delta(a, T._cache_counts(cp)) == {"cpu_calls": 1, "cpu_pairs": 4, "hits": 20, "misses": 4,
                                                 "admissions": 2, "evictions": 0, "dropped": 0}


def test_score_on_over_off_with_the_missed_pairs(tmp_path, monkeypatch):
    """score: both arms' logits against the oracle (N43's scorer), arms renamed off / on, the on arm's missed pairs per
    pass and per R; refuses arms whose rows differ."""
    torch.manual_seed(0)
    n, D, V = 120, 8, 40
    h, head = torch.randn(n + 1, D), torch.randn(V, D)
    toks = torch.randint(0, V, (n + 1,)).tolist()
    torch.save(h, tmp_path / "s.pt")
    json.dump([{"id": "s", "tokens": toks, "rows": [[0, n]]}], open(tmp_path / "corpus.json", "w"))
    exact = h[:n] @ head.t()
    near, far = exact + 0.05 * torch.randn(n, V), exact + 0.5 * torch.randn(n, V)
    pos = list(range(n))
    arms = {}
    for arm, lg, pairs in (("off", near, None), ("on", far, 7)):
        torch.save({"1:s": (pos, lg), "3:s": (pos, lg)}, tmp_path / f"{arm}.pt")
        cache = None if pairs is None else {"cpu_calls": 2, "cpu_pairs": pairs, "hits": 5, "misses": pairs,
                                            "dropped": 0}
        arms[arm] = {"arm": arm, "args": {"logits": str(tmp_path / f"{arm}.pt")}, "env": {}, "card_s": 1.0,
                     "cache_path": None, "passes": {p: {"rows": n, "cache": cache} for p in ("1:s", "3:s")}}
        json.dump(arms[arm], open(tmp_path / f"{arm}.json", "w"))
    import models.demos.blackhole.nc95.reference.checkpoint as CK

    monkeypatch.setattr(CK, "Checkpoint", lambda: SimpleNamespace(f32=lambda name: head))
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "score", "--dir", str(tmp_path), "--off", str(tmp_path / "off.json"),
                                      "--on", str(tmp_path / "on.json"), "--out", str(tmp_path / "score.json")])
    assert T.main() == 0
    res = json.load(open(tmp_path / "score.json"))
    k = res["rows1"]["kl"]
    assert set(k) >= {"off", "on", "ratio", "ratio_ci95"} and k["ratio_ci95"][0] > 1
    assert res["rows1"]["missed_pairs"] == 7 == res["rows3"]["missed_pairs"] and res["passes"]["3:s"]["missed_pairs"] == 7
    assert "kl_off_on" in res["rows1"] and res["sequences"] == ["s"]
    torch.save({"1:s": (pos[1:] + [n], far), "3:s": (pos, far)}, tmp_path / "on.pt")
    with pytest.raises(AssertionError, match="rows differ"):
        T.main()
