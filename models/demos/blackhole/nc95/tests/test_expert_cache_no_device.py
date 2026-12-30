# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N38 expert cache's host side (``tt/expert_cache.py``), ported from qwen38_flash_next
``tests/test_expert_cache_no_device.py`` (M5 C2-C5): the slot tables and the remap rule, the policy against q38fn's
step-0 simulator (``dynsim.run_global``), frozen and reset modes, an invalidated expert routed in the next pass, the
configuration (default off), the launch allowlist, per-layer counters, the repo warm set; plus nc95's own: the probe
table equals the routing without a cache, the config / dims agreement and the warm-fit counting."""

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


def test_probe_table_is_the_routing_without_a_cache():
    """K = 256: every expert is in the slot of its number, so the remap gives the router's own experts and weights (the probe's
    bitwise argument), and nothing is ever a miss."""

    policy = ec.policy_from_config(ec.config_from_env({ec.CACHE_ENV: "on", ec.PROBE_ENV: "1"}))
    assert policy.mode == "frozen" and policy.slots == 512 and policy.tp_size == 1
    table = policy.table()
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 512, size=(16, 10))
    w = rng.random((16, 10)).astype(np.float32)
    for i, layer in enumerate(policy.order):
        got_ids, got_w = ec.remap_reference(table[:, i], 0, ids, w)
        assert np.array_equal(got_ids, ids) and np.array_equal(got_w, w)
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
    # "on" = the 2026-12-25 target: K128, 14 full + 14 cached (N36's K128 order: the 14 flattest resident; N54 ledger)
    config = ec.config_from_env({ec.CACHE_ENV: "on"})
    assert config.slots == 128 and config.mode == "lru" and config.window == 8 and config.budget_mb == 8.0
    assert config.resident == (0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 16, 18, 19, 27)
    assert config.cached == (9, 10, 11, 12, 13, 15, 17, 20, 21, 22, 23, 24, 25, 26)
    assert config.warm == ec.WARM_FILE and not config.probe and config.staged == 8
    assert config == ec.ExpertCacheConfig(warm=ec.WARM_FILE)  # the dataclass default is the same configuration
    # the memory and the upload budget of a card in whole experts; it has halves, so twice as many
    assert config.half_slots == 256 and abs(config.budget_experts - 8.0 / (3.538944 / 2)) < 1e-9
    # K85 keeps N36's 8 + 20 (the approved stage-0 shape) as its default
    k85 = ec.config_from_env({ec.CACHE_ENV: "85"})
    assert k85.slots == 85 and k85.resident == (0, 1, 2, 3, 4, 5, 8, 27) and k85.cached == (6, 7) + tuple(range(9, 27))
    assert k85.resident == ec.parse_layers(ec.DEFAULT_RESIDENT)
    # K128 with 8 full + 20 cached (N36's K128 8 + 20 row) and the layer counts the re-price covers
    k128_20 = ec.config_from_env({ec.CACHE_ENV: "128", ec.LAYERS_ENV: "20"})
    assert k128_20.resident == (0, 1, 2, 3, 4, 5, 6, 8) and len(k128_20.cached) == 20 and 27 in k128_20.cached
    for n in (12, 13, 14, 16, 20):
        c = ec.config_from_env({ec.CACHE_ENV: "128", ec.LAYERS_ENV: str(n)})
        assert len(c.cached) == n and set(c.resident) == set(ec.FLAT_ORDER[128][: 28 - n])
    # an explicit resident list wins over the count
    assert ec.config_from_env({ec.CACHE_ENV: "128", ec.LAYERS_ENV: "20", ec.RESIDENT_ENV: "0-3"}).resident == (0, 1, 2, 3)
    config = ec.config_from_env({ec.CACHE_ENV: "on", ec.MODE_ENV: "frozen", ec.RESIDENT_ENV: "0-3,27"})
    assert config.mode == "frozen" and config.resident == (0, 1, 2, 3, 27) and len(config.cached) == 23
    assert ec.config_from_env({ec.CACHE_ENV: "on", ec.RESIDENT_ENV: "none"}).cached == tuple(range(28))
    probe = ec.config_from_env({ec.CACHE_ENV: "85", ec.PROBE_ENV: "1"})
    assert probe.slots == 256 and probe.mode == "frozen" and probe.probe and probe.warm is None
    for bad in ({ec.CACHE_ENV: "257"}, {ec.CACHE_ENV: "x"}, {ec.CACHE_ENV: "on", ec.MODE_ENV: "bogus"},
                {ec.CACHE_ENV: "on", ec.RESIDENT_ENV: "1,28"}, {ec.CACHE_ENV: "on", ec.RESIDENT_ENV: "5-3"},
                {ec.CACHE_ENV: "on", ec.STAGED_ENV: "0"}, {ec.CACHE_ENV: "on", ec.LAYERS_ENV: "29"},
                {ec.CACHE_ENV: "on", ec.LAYERS_ENV: "x"}):
        with pytest.raises(ValueError):
            ec.config_from_env(bad)


def test_layer_grammar():
    assert ec.parse_layers(None) is None and ec.parse_layers(" ") is None
    assert ec.parse_layers("all") == tuple(range(28)) and ec.parse_layers("none") == ()
    assert ec.parse_layers("3") == (0, 1, 2) and ec.parse_layers("8,0-2, 27") == (0, 1, 2, 8, 27)
    with pytest.raises(ValueError):
        ec.parse_layers("29")


def test_launch_support_allowlist():
    for tp, lanes in ((2, 1), (2, 2), (2, 3), (2, 4), (2, None)):  # 3-4 streams: rows form to 12 rows (N54 S3b)
        assert ec.launch_support(tp, lanes) is None
    for args, part in (((1,), "TP1"), ((1, 1), "TP1"), ((4, None), "TP4"), ((2, 5), "5 lanes"), ((2, 0), "0 lanes")):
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
    slots with the hottest experts, wherever the files have them."""

    import json

    assert ec.config_from_env({ec.CACHE_ENV: "1"}).warm == ec.WARM_FILE
    assert ec.config_from_env({ec.CACHE_ENV: "1", ec.WARM_ENV: "/x.json"}).warm == "/x.json"
    ranks = json.load(open(ec.WARM_FILE))["rank"]
    assert sorted(map(int, ranks)) == list(range(28)) and all(sorted(v) == list(range(512)) for v in ranks.values())
    per_card = ec.warm_ranks(ec.WARM_FILE, 9, 2)
    assert [len(c) for c in per_card] == [256, 256] and per_card[1][0] >= 256
    assert ec.warm_ranks(ec.WARM_FILE, 9, 1) == [ranks["9"]]
    policy = ec.policy_from_config(ec.config_from_env({ec.CACHE_ENV: "on"}))
    assert policy.order == ec.config_from_env({ec.CACHE_ENV: "on"}).cached
    for l in policy.order:
        assert policy.layers[l].expert_in == [ranks[str(l)][:256]]
    table = policy.table()
    assert table.shape == (1, 14, 512) and ((table != ec.NOT_CACHED).sum(-1) == 256).all()


def test_dims_agree_with_the_config():
    """MOE_LAYERS and the expert bytes match the model config and the banked layouts; the default resident ordinals
    are blocks 3, 4, 5, 7, 8, 9, 13, 37 (N38 note)."""

    from models.demos.blackhole.nc95 import config as C
    from models.demos.blackhole.nc95.tt import banked_host as bh

    d = C.load_dims()
    assert d.n_moe == ec.MOE_LAYERS and d.n_experts == ec.ROUTED_EXPERTS and d.topk_experts == ec.TOP_K
    for bits, sixteenths in ((4, 9), (8, 17)):
        per_expert = sum(bh.matrix_layout(k, 1, bits).U * bh.matrix_layout(k, 1, bits).unit_bytes for k in ("w1", "w2"))
        assert per_expert == round(ec.expert_mb(bits) * 1e6) == 2 * d.latent * d.expert_hidden * sixteenths // 16
    blocks = ec.moe_blocks(d.blocks)
    resident = ec.config_from_env({ec.CACHE_ENV: "85"}).resident
    assert [blocks[l] for l in resident] == [3, 4, 5, 7, 8, 9, 13, 37]
    # the K128 14 + 14 default: resident blocks 3-10, 12, 13, 20, 23, 25, 37; cached 14, 15, 17-19, 22, 24, 28-30, 32-34, 36
    on = ec.config_from_env({ec.CACHE_ENV: "on"})
    assert [blocks[l] for l in on.resident] == [3, 4, 5, 7, 8, 9, 10, 12, 13, 20, 23, 25, 27, 37]
    assert [blocks[l] for l in on.cached] == [14, 15, 17, 18, 19, 22, 24, 28, 29, 30, 32, 33, 34, 36]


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


def test_flat_orders_are_permutations_and_resident_lists_nest():
    for K, order in ec.FLAT_ORDER.items():
        assert sorted(order) == list(range(28)), K
        prev = None
        for n in range(28, -1, -1):  # fewer cached layers only add resident ones
            res = set(ec.resident_for(K, n))
            assert len(res) == 28 - n and (prev is None or prev <= res)
            prev = res
    assert ec.flat_order(100) == ec.FLAT_ORDER[85] and ec.flat_order(256) == ec.FLAT_ORDER[128]
    assert ec.default_cached_layers(128) == 14 and ec.default_cached_layers(85) == 20 and ec.default_cached_layers(64) == 20
    with pytest.raises(ValueError):
        ec.resident_for(128, 29)


def test_memory_ledger_k85_and_k128():
    """Per card, GB: N36 / stage-0 ledger figures (bf4 3.539 MB per expert, 0.906 GB per full layer)."""
    k85 = ec.ledger(85, 20)
    assert abs(k85["freed"] - 12.10) < 0.01 and abs(k85["stream"] - 1.812) < 0.001 and abs(k85["net"] - 10.23) < 0.01
    k128 = {n: ec.ledger(128, n) for n in (12, 14, 16, 20)}
    for n, freed, net in ((12, 5.436, 3.567), (14, 6.342, 4.473), (16, 7.248, 5.379), (20, 9.060, 7.191)):
        assert abs(k128[n]["freed"] - freed) < 0.002 and abs(k128[n]["net"] - net) < 0.002, n
    assert ec.ledger(128, 0)["net"] == 0.0 and ec.ledger(256, 20)["freed"] == 0.0
    # N52 probe (2026-12-25): 0.865 GB free at 1 x 262k (table resident); a 524,288-token pool adds 262,144 tokens of
    # KV (11,520 B / token / card) and 3 more lanes (104 MB each): K128 x 14 leaves ~2.0 GB, x 20 ~4.7 GB
    need = 262144 * 11520e-9 + 3 * 0.104
    assert abs(0.865 + k128[14]["net"] - need - 2.00) < 0.02 and abs(0.865 + k128[20]["net"] - need - 4.72) < 0.02
    assert ec.fit_cached_layers(128, need - 0.865) == 10 and ec.fit_cached_layers(128, 100.0) is None
    assert ec.ledger(128, 14, stream=False)["net"] - k128[14]["net"] == pytest.approx(2 * ec.layer_gb(4))


def test_the_format_of_the_experts():
    """NC95_EXPERT_FORMAT: bf4 unless it says bf8, anything else is refused by its name; the memory, the upload credit and the sizes follow it"""
    from models.demos.blackhole.nc95 import config as C

    for env in ({}, {C.EXPERT_FORMAT_ENV: ""}, {C.EXPERT_FORMAT_ENV: "bf4"}):
        assert ec.config_from_env({ec.CACHE_ENV: "on", **env}) == ec.config_from_env({ec.CACHE_ENV: "on"}) and C.expert_format(env) == "bf4"
    for bad in ("bf16", "BF8", "8", "bfp8"):
        with pytest.raises(ValueError, match="NC95_EXPERT_FORMAT"):
            ec.config_from_env({ec.CACHE_ENV: "on", C.EXPERT_FORMAT_ENV: bad})
    four, eight = (ec.config_from_env({ec.CACHE_ENV: "87", ec.LAYERS_ENV: "23", C.EXPERT_FORMAT_ENV: f}) for f in ("bf4", "bf8"))
    assert (four.bits, eight.bits) == (4, 8) and four.cached == eight.cached and eight.resident == (0, 1, 2, 3, 4)
    assert ec.expert_mb(4) == 3.538944 and ec.expert_mb(8) == 6.684672 and ec.layer_gb(8) == pytest.approx(1.711, abs=1e-3)
    assert four.budget_experts / eight.budget_experts == pytest.approx(17 / 9)
    parts = [ec.ledger(87, 23, bits=b) for b in (4, 8)]
    assert all(parts[1][k] == pytest.approx(parts[0][k] * 17 / 9) for k in ("freed", "stream", "staging")) and parts[0]["misc"] == parts[1]["misc"]


def test_the_drafters_experts_are_bf4_and_the_formats_are_apart():
    from models.demos.blackhole.nc95 import config as C
    from models.demos.blackhole.nc95.tt import weights as W

    d = C.load_dims()
    four, eight = W.Specs(d, 2).items, W.Specs(d, 2, "bf8").items
    changed = {n for n in four if four[n][0] != eight[n][0]}
    assert changed == {n for n in four if C.is_trunk_expert(n)} and len(changed) == 2 * d.n_moe
    assert {eight[n][0] for n in changed} == {"bf8"} and eight["mtp.moe.w1"][0] == eight["mtp.moe.w2"][0] == "bf4"
    assert C.expert_cache_dir(2, "bf4") == C.cache_dir(2) != C.expert_cache_dir(2, "bf8")
    assert C.weight_placement("layers.5.experts.3.w1.weight", "bf8") == ("bf8", "ep")
    assert C.weight_placement("mtp_layers.0.experts.3.w1.weight", "bf8") == C.weight_placement("layers.5.experts.3.w1.weight") == ("bf4", "ep")


def test_decode_rows_cover_four_lanes():
    from models.demos.blackhole.nc95.tt import cache_path as CP

    assert CP.decode_rows(1) == (1, 3) and CP.decode_rows(2) == (1, 2, 3, 6)
    assert CP.decode_rows(4) == (1, 2, 3, 4, 6, 9, 12)
    with pytest.raises(ValueError):
        CP.decode_rows(6)
