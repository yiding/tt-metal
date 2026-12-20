# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N38 expert cache's host side (``tt/expert_cache.py``), ported from qwen38_flash_next
``tests/test_expert_cache_no_device.py`` (M5 C2-C5): the slot tables and the remap rule, the policy against q38fn's
step-0 simulator (``dynsim.run_global``), frozen and reset modes, an invalidated expert routed in the next pass, the
configuration (default off), the launch allowlist, per-layer counters, the repo warm set; plus nc95's own: the probe
table equals today's routing rule, the config / dims agreement and the warm-fit counting."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.nc95.tt import expert_cache as ec

Q38_TOOLS = Path(__file__).resolve().parents[2] / "qwen38_flash_next" / "tools" / "expert_cache_scoping"


def _dynsim():
    sys.path.insert(0, str(Q38_TOOLS))
    try:
        spec = importlib.util.spec_from_file_location("q38_dynsim", Q38_TOOLS / "dynsim.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(Q38_TOOLS))


def _today_route(card, ids, weights, tp=2):
    """Today's moe_route slot glue on card ``card``: local id = gid - card offset when on this card, else 0 / weight 0."""

    E = ec.experts_per_card(tp)
    loc = np.asarray(ids, np.int64) - card * E
    valid = (loc >= 0) & (loc < E)
    return np.where(valid, loc, 0).astype(np.uint16), np.where(valid, weights, 0.0).astype(np.float32)


@pytest.mark.parametrize("slots", [1, 85, 128, 255, 256])
def test_not_cached_is_never_a_slot(slots):
    """(q38fn: the sentinel is never local.) NOT_CACHED lies outside every slot range, even at K = 256; an expert of the
    other card or an uncached one is weight 0 / id 0 after the remap, a cached one its slot and weight."""

    tp = 2
    assert ec.NOT_CACHED >= ec.MAX_SLOTS
    rng = np.random.default_rng(slots)
    slot_of = {}
    for d in range(tp):
        for s, e in enumerate(rng.permutation(256)[:slots] + 256 * d):
            slot_of[int(e)] = s
    rows = ec.card_rows(slot_of, tp)
    assert rows.dtype == np.uint16 and rows.shape == (tp, 512)
    ids = rng.integers(0, 512, size=(6, 10))
    w = rng.random((6, 10)).astype(np.float32)
    for d in range(tp):
        got_ids, got_w = ec.remap_reference(rows, d, ids, w)
        for (t, j), e in np.ndenumerate(ids):
            here = int(e) in slot_of and ec.home_card(e, tp) == d
            assert got_w[t, j] == (w[t, j] if here else 0.0)
            assert got_ids[t, j] == (slot_of[int(e)] if here else 0)
            assert got_ids[t, j] < slots
    with pytest.raises(ValueError):
        ec.card_rows({0: 256}, tp)


def test_probe_table_is_todays_routing():
    """K = 256 identity contents: the remap gives exactly today's moe_route ids and weights on both cards (the S2
    probe's bitwise argument), and nothing is ever a miss."""

    tp = 2
    policy = ec.policy_from_config(ec.config_from_env({ec.CACHE_ENV: "on", ec.PROBE_ENV: "1"}), tp)
    assert policy.mode == "frozen" and policy.slots == 256
    table = policy.table()
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 512, size=(16, 10))
    w = rng.random((16, 10)).astype(np.float32)
    for i, layer in enumerate(policy.order):
        for d in range(tp):
            a, b = ec.remap_reference(table[:, i], d, ids, w), _today_route(d, ids, w, tp)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert not ec.miss_mask(table[:, i], ids).any()
        policy.observe(layer, ids)
    assert policy.end_pass() == []
    assert policy.close_pass_stats().misses == 0


def test_table_rows_roundtrip_and_misses():
    tp = 2
    slot_of = {0: 5, 255: 0, 256: 7, 511: 84}
    rows = ec.card_rows(slot_of, tp)
    assert rows[0, 0] == 5 and rows[0, 255] == 0 and rows[1, 256] == 7 and rows[1, 511] == 84
    # a card's row never maps the other card's experts
    assert (rows[0, 256:] == ec.NOT_CACHED).all()
    assert (rows[1, :256] == ec.NOT_CACHED).all()
    assert set(rows[0, [1, 2, 3, 254]].tolist()) == {ec.NOT_CACHED}
    assert ec.cached_from_rows(rows, tp) == slot_of
    assert ec.cached_from_rows(ec.uncached_rows(tp), tp) == {}
    ids = np.array([[0, 255, 256, 511], [1, 2, 257, 258]])
    miss = ec.miss_mask(rows, ids)
    assert not miss[0].any() and miss[1].all()
    bad = rows.copy()
    bad[0, 300] = 3  # an expert of card 1 on card 0's row
    with pytest.raises(ValueError):
        ec.cached_from_rows(bad, tp)
    bad = rows.copy()
    bad[0, 1] = 5  # slot 5 twice on card 0
    with pytest.raises(ValueError):
        ec.cached_from_rows(bad, tp)


def _traffic(passes, layers, rows, seed):
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, 257) ** 1.1
    weights /= weights.sum()
    perm = {l: [rng.permutation(256), rng.permutation(256) + 256] for l in layers}
    out = []
    for k in range(passes):
        arr = np.zeros((48, rows, 10), np.int16)  # dynsim's [48, rows, 10] passes; nc95 uses ordinals < 28
        for l in layers:
            for r in range(rows):
                drift = (k // 50) % 3  # the hot set moves every 50 passes
                card0 = perm[l][0][(rng.choice(256, 5, replace=False, p=weights) + drift * 17) % 256]
                card1 = perm[l][1][(rng.choice(256, 5, replace=False, p=weights) + drift * 29) % 256]
                arr[l, r] = np.concatenate([card0, card1])
        out.append(arr)
    return {"ids": out}


@pytest.mark.parametrize("window,warm", [(8, True), (8, False)])
def test_policy_matches_dynsim_global(window, warm):
    """Per pass and layer, the hits and the uploads equal q38fn dynsim.run_global's (TP2, two layers, a small cache that
    evicts), at nc95's expert size in the budget."""

    dynsim = _dynsim()
    layers, frac = (3, 7), 0.0625
    slots = int(round(frac * 256))
    data = _traffic(300, layers, 5, seed=1)
    warm_data = _traffic(100, layers, 5, seed=2) if warm else None
    budget = 2.5
    expected = dynsim.run_global(data, {str(l): frac for l in layers}, budget, f"w{window}", warm_data)
    policy = ec.ExpertCachePolicy(layers, slots, 2, budget=budget, window=window,
                                  warm={l: dynsim.static_rank(warm_data, l) for l in layers} if warm else None)
    for k, arr in enumerate(data["ids"]):
        for l in layers:
            ex = np.unique(arr[l]).astype(np.int64)
            hits = sum(int(e) in policy.layers[l].slot_of for e in ex)
            assert hits == int(expected[l][0][k]), f"pass {k} layer {l}: hits {hits} vs dynsim {expected[l][0][k]}"
            policy.observe(l, arr[l])
        admissions = policy.end_pass()
        for l in layers:
            mine = sum(a.layer == l for a in admissions)
            assert mine == int(expected[l][2][k]), f"pass {k} layer {l}: uploads {mine} vs dynsim {expected[l][2][k]}"
        policy.close_pass_stats()
        # the device table always mirrors the contents (one slot per expert, its home card only)
        table = policy.table()
        for i, l in enumerate(policy.order):
            assert ec.cached_from_rows(table[:, i], 2) == policy.layers[l].slot_of
    assert policy.total.admissions > 20 and policy.total.evictions > 0


def test_frozen_and_reset_modes():
    layers = (3,)
    warm = {3: [list(range(0, 256)), list(range(256, 512))]}
    data = _traffic(60, layers, 5, seed=3)
    frozen = ec.ExpertCachePolicy(layers, 8, 2, budget=4.0, window=0, mode="frozen", warm=warm)
    for arr in data["ids"]:
        frozen.observe(3, arr[3])
        assert frozen.end_pass() == []
        frozen.close_pass_stats()
    assert frozen.cached(3) == tuple(range(8)) + tuple(range(256, 264))
    assert frozen.total.hits + frozen.total.misses > 0

    lru = ec.ExpertCachePolicy(layers, 8, 2, budget=4.0, window=0, mode="reset", warm=warm)
    for arr in data["ids"][:20]:
        lru.observe(3, arr[3])
        lru.end_pass()
    assert lru.cached(3) != frozen.cached(3)
    changes = lru.reset_to_warm()
    assert lru.cached(3) == frozen.cached(3)
    assert changes and all(lru.layers[3].slot_of[a.expert] == a.slot for a in changes)
    assert np.array_equal(lru.table(), frozen.table())

    def replay():
        out = []
        for arr in data["ids"][20:40]:
            lru.observe(3, arr[3])
            out.append([(a.layer, a.expert, a.slot, a.victim) for a in lru.end_pass()])
        return out

    first = replay()
    lru.reset_to_warm()
    assert replay() == first and any(first)


def test_invalidated_expert_routed_next_pass():
    """An evicted expert is a miss in the very next pass's table, and the expert that took its slot maps to that
    slot."""

    policy = ec.ExpertCachePolicy((5,), 2, 2, budget=8.0, window=0, warm={5: [[0, 1, 2], [256, 257]]})
    assert policy.cached(5) == (0, 1, 256, 257)
    policy.observe(5, np.array([[1, 9, 256, 257, 300, 301, 302, 303, 304, 305]]))
    admissions = policy.end_pass()
    nine = [a for a in admissions if a.expert == 9]
    assert nine and nine[0].victim == 0
    rows = policy.table()[:, 0]
    assert rows[0, 0] == ec.NOT_CACHED and rows[1, 0] == ec.NOT_CACHED  # the evicted expert: a miss in pass 1
    assert rows[0, 9] == nine[0].slot
    assert rows[0, 1] == policy.layers[5].slot_of[1]
    ids, w = ec.remap_reference(rows, 0, np.array([0, 1, 9]), np.array([0.5, 0.25, 0.125]))
    assert ids.tolist() == [0, policy.layers[5].slot_of[1], nine[0].slot] and w.tolist() == [0.0, 0.25, 0.125]
    assert ec.miss_mask(rows, np.array([0, 1, 9])).tolist() == [True, False, False]


def test_config_default_off():
    assert ec.config_from_env({}) is None
    for off in ("", "0", "off", "none", "OFF"):
        assert ec.config_from_env({ec.CACHE_ENV: off}) is None
    config = ec.config_from_env({ec.CACHE_ENV: "on"})
    assert config.slots == 85 and config.mode == "lru" and config.window == 8 and config.budget_mb == 8.0
    assert config.resident == (0, 1, 2, 3, 4, 5, 8, 27) and config.cached == (6, 7) + tuple(range(9, 27))
    assert len(config.cached) == 20 and config.warm == ec.WARM_FILE and not config.probe and config.staged == 8
    assert abs(config.budget_experts - 8.0 / 3.538944) < 1e-9
    assert ec.config_from_env({ec.CACHE_ENV: "128"}).slots == 128
    config = ec.config_from_env({ec.CACHE_ENV: "on", ec.MODE_ENV: "frozen", ec.RESIDENT_ENV: "0-3,27"})
    assert config.mode == "frozen" and config.resident == (0, 1, 2, 3, 27) and len(config.cached) == 23
    assert ec.config_from_env({ec.CACHE_ENV: "on", ec.RESIDENT_ENV: "none"}).cached == tuple(range(28))
    probe = ec.config_from_env({ec.CACHE_ENV: "85", ec.PROBE_ENV: "1"})
    assert probe.slots == 256 and probe.mode == "frozen" and probe.probe and probe.warm is None
    for bad in ({ec.CACHE_ENV: "257"}, {ec.CACHE_ENV: "x"}, {ec.CACHE_ENV: "on", ec.MODE_ENV: "bogus"},
                {ec.CACHE_ENV: "on", ec.RESIDENT_ENV: "1,28"}, {ec.CACHE_ENV: "on", ec.RESIDENT_ENV: "5-3"},
                {ec.CACHE_ENV: "on", ec.STAGED_ENV: "0"}):
        with pytest.raises(ValueError):
            ec.config_from_env(bad)


def test_layer_grammar():
    assert ec.parse_layers(None) is None and ec.parse_layers(" ") is None
    assert ec.parse_layers("all") == tuple(range(28)) and ec.parse_layers("none") == ()
    assert ec.parse_layers("3") == (0, 1, 2) and ec.parse_layers("8,0-2, 27") == (0, 1, 2, 8, 27)
    with pytest.raises(ValueError):
        ec.parse_layers("29")


def test_launch_support_allowlist():
    for tp, lanes in ((2, 1), (2, 2), (2, None)):
        assert ec.launch_support(tp, lanes) is None
    for args, part in (((1,), "TP1"), ((1, 1), "TP1"), ((4, None), "TP4"), ((2, 3), "3 lanes"), ((2, 0), "0 lanes")):
        why = ec.launch_support(*args)
        assert why is not None and f"with {part} " in why and why.startswith("NC95_EXPERT_CACHE is not supported")


def test_per_layer_counters_add_up():
    layers = (3, 7)
    warm = {l: [list(range(0, 256)), list(range(256, 512))] for l in layers}
    data = _traffic(40, layers, 5, seed=5)
    for mode in ("lru", "frozen"):
        policy = ec.ExpertCachePolicy(layers, 8, 2, budget=4.0, window=0, mode=mode, warm=warm)
        twin = ec.ExpertCachePolicy(layers, 8, 2, budget=4.0, window=0, mode=mode, warm=warm)
        for arr in data["ids"]:
            for l in layers:
                policy.observe(l, arr[l])
                twin.observe(l, arr[l])
            assert policy.end_pass() == twin.end_pass()
            policy.close_pass_stats()
            twin.close_pass_stats()
        per = policy.layer_summary()
        assert set(per) == {"3", "7"}
        assert sum(v["hits"] for v in per.values()) == policy.total.hits
        assert sum(v["misses"] for v in per.values()) == policy.total.misses
        assert sum(v["admissions"] for v in per.values()) == policy.total.admissions
        assert (policy.total.admissions > 0) == (mode == "lru")


def test_warm_default_is_the_repo_file():
    """The repo warm set: 28 MoE ordinals, 512 ranked experts each; an explicit file wins; the warm contents fill the
    first slots of each card with its hottest home experts."""

    import json

    assert ec.config_from_env({ec.CACHE_ENV: "1"}).warm == ec.WARM_FILE
    assert ec.config_from_env({ec.CACHE_ENV: "1", ec.WARM_ENV: "/x.json"}).warm == "/x.json"
    ranks = json.load(open(ec.WARM_FILE))["rank"]
    assert sorted(map(int, ranks)) == list(range(28)) and all(sorted(v) == list(range(512)) for v in ranks.values())
    per_card = ec.warm_ranks(ec.WARM_FILE, 9, 2)
    assert [len(c) for c in per_card] == [256, 256] and per_card[1][0] >= 256
    policy = ec.policy_from_config(ec.config_from_env({ec.CACHE_ENV: "on"}), 2)
    assert policy.order == ec.config_from_env({ec.CACHE_ENV: "on"}).cached
    for l in policy.order:
        state = policy.layers[l]
        for d in range(2):
            assert state.expert_in[d] == ec.warm_ranks(ec.WARM_FILE, l, 2)[d][:85]


def test_dims_agree_with_the_config():
    """MOE_LAYERS and the expert bytes match the model config and the banked layouts; the default resident ordinals
    are blocks 3, 4, 5, 7, 8, 9, 13, 37 (N38 note)."""

    from models.demos.blackhole.nc95 import config as C
    from models.demos.blackhole.nc95.tt import banked_host as bh

    d = C.load_dims()
    assert d.n_moe == ec.MOE_LAYERS and d.n_experts == ec.ROUTED_EXPERTS and d.topk_experts == ec.TOP_K
    per_expert = sum(bh.matrix_layout(k, 1).U * bh.matrix_layout(k, 1).unit_bytes for k in ("w1", "w2"))
    assert per_expert == ec.EXPERT_BYTES == 2 * d.latent * d.expert_hidden * 9 // 16
    blocks = ec.moe_blocks(d.blocks)
    resident = ec.config_from_env({ec.CACHE_ENV: "on"}).resident
    assert [blocks[l] for l in resident] == [3, 4, 5, 7, 8, 9, 13, 37]


def test_warm_fit_counts_distinct_experts_per_pass():
    from models.demos.blackhole.nc95.tools import n38_warm_fit as W

    rows = np.array([[[1, 1, 2] + [3] * 7], [[2, 4, 4] + [5] * 7]], np.int64)  # 2 passes, 1 layer
    counts = W.pass_counts(rows)
    assert counts[0, [1, 2, 3, 4, 5]].tolist() == [1, 2, 1, 1, 1] and counts.sum() == 6
    ranks = W.ranks(counts)["0"]
    assert ranks[:5] == [2, 1, 3, 4, 5] and sorted(ranks) == list(range(512))  # ties: lower id first
    record = {"ver_ids": __import__("torch").tensor(np.arange(2 * 4 * 28 * 10).reshape(2, 4, 28, 10) % 512),
              "steps": [(0, 2), (0, 0)], "meta": {"loop_start": None}}
    got = W.committed_rows(record)
    assert got.shape == (4, 28, 10)  # 2 + 1 rows of step 0, 0 + 1 of step 1
    record["meta"]["loop_start"] = 3  # step 1 starts at committed row 4 >= 3: cut
    assert W.committed_rows(record).shape == (3, 28, 10)


@pytest.mark.parametrize("module", ["expert_cache", "banked_host"])
def test_host_modules_import_without_ttnn(module):
    code = (f"import sys; import models.demos.blackhole.nc95.tt.{module}; "
            "assert 'ttnn' not in sys.modules, 'ttnn imported'")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(Path(__file__).resolve().parents[5]))
