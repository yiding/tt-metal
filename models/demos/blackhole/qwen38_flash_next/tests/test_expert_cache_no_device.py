# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the M5 C2 dynamic expert cache's host side (``ttnn/expert_cache.py``): the virtual ids and the
never-local sentinel, the remap table, the policy against the step-0 simulator (``dynsim.run_global``), frozen and
reset modes, an invalidated expert routed in the next pass, the configuration switch (default off)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import expert_cache as ec
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    NOT_LOCAL_EXPERT,
    expert_cache_mapping,
    expert_cache_owner_rows,
)

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "expert_cache_scoping"


def _dynsim():
    sys.path.insert(0, str(TOOLS))
    try:
        spec = importlib.util.spec_from_file_location("q38_dynsim", TOOLS / "dynsim.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(TOOLS))


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("slots", [1, 128, 254, 255])
def test_sentinel_is_never_local(tp, slots):
    """The static cache mapping marks d*256 + [0, K) local to card d; every card's sentinel d*256+255 stays NOT_LOCAL
    on every mapping row, even at K = 255, and no owner row marks it."""

    if slots > ec.experts_per_card(tp):
        pytest.skip("more slots than home experts")
    virtual = ec.virtual_cached_ids(slots, tp)
    mapping = expert_cache_mapping(virtual, tp)
    owner = expert_cache_owner_rows(virtual, tp)
    for d in range(tp):
        sentinel = ec.sentinel_id(d)
        assert sentinel % 256 == 255
        assert (mapping[:, sentinel] == NOT_LOCAL_EXPERT).all()
        assert int(owner[:, sentinel].sum()) == 0
        for s in range(slots):
            assert (mapping[:, d * 256 + s] == d).all()
            assert int(owner[d, d * 256 + s]) == 1
    # moe_compute's local slot is the rank among the ids marked local: the rank of d*256+s is s
    for d in range(tp):
        local = [v for v in range(512) if int(mapping[d, v]) == d]
        assert local == [d * 256 + s for s in range(slots)]
    with pytest.raises(ValueError):
        ec.virtual_cached_ids(256, tp)


def test_table_rows_roundtrip_and_misses():
    tp = 2
    slot_of = {0: 5, 255: 0, 256: 7, 511: 127}
    row = ec.table_row(slot_of, tp)
    assert row.dtype == np.uint16 and row.shape == (512,)
    assert row[0] == 5 and row[255] == 0 and row[256] == 256 + 7 and row[511] == 256 + 127
    # several uncached experts of one card all on that card's sentinel
    assert set(row[[1, 2, 3, 254]].tolist()) == {255}
    assert set(row[[257, 300, 510]].tolist()) == {511}
    assert ec.cached_from_row(row, tp) == slot_of
    assert ec.cached_from_row(ec.uncached_row(tp), tp) == {}
    # all-hit / all-miss rows through the table
    ids = np.array([[0, 255, 256, 511], [1, 2, 257, 258]])
    remapped = row[ids]
    assert ((remapped[0] % 256) != 255).all() and ((remapped[1] % 256) == 255).all()


def _traffic(passes, layers, rows, seed):
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, 257) ** 1.1
    weights /= weights.sum()
    perm = {l: [rng.permutation(256), rng.permutation(256) + 256] for l in layers}
    out = []
    for k in range(passes):
        arr = np.zeros((48, rows, 10), np.int16)
        for l in layers:
            for r in range(rows):
                drift = (k // 50) % 3  # the hot set moves every 50 passes
                card0 = perm[l][0][(rng.choice(256, 5, replace=False, p=weights) + drift * 17) % 256]
                card1 = perm[l][1][(rng.choice(256, 5, replace=False, p=weights) + drift * 29) % 256]
                arr[l, r] = np.concatenate([card0, card1])
        out.append(arr)
    return {"ids": out}


@pytest.mark.parametrize("window,warm", [(8, True), (8, False), (0, True)])
def test_policy_matches_dynsim_global(window, warm):
    """Per pass and layer, the hits and the uploads equal dynsim.run_global's (TP2, two layers, a small cache that
    evicts)."""

    dynsim = _dynsim()
    layers, frac = (3, 7), 0.0625
    slots = int(round(frac * 256))
    data = _traffic(300, layers, 5, seed=1)
    warm_data = _traffic(100, layers, 5, seed=2) if warm else None
    rule = f"w{window}" if window else "first"
    budget = 2.5
    if rule == "first":
        pytest.skip("dynsim's 'first' orders by (row, k) slots; the policy's no-window form orders by frequency")
    expected = dynsim.run_global(data, {str(l): frac for l in layers}, budget, rule, warm_data)
    policy = ec.ExpertCachePolicy(
        layers,
        slots,
        2,
        budget=budget,
        window=window,
        warm={l: dynsim.static_rank(warm_data, l) for l in layers} if warm else None,
    )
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
    assert np.array_equal(lru.table()[3], frozen.table()[3])
    # the history is cleared too: the same traffic after a reset makes the same decisions (a replay is bitwise)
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
    """An evicted expert is a miss (its home sentinel) in the very next pass's table, and the expert that took its slot
    maps to that slot."""

    policy = ec.ExpertCachePolicy((5,), 2, 2, budget=8.0, window=0, warm={5: [[0, 1, 2], [256, 257]]})
    assert policy.cached(5) == (0, 1, 256, 257)
    # pass 0 routes 1 and 9 (9 misses); window 0 admits 9 at once, evicting the LRU expert of card 0 (expert 0? no:
    # 1 was just touched, so 0)
    policy.observe(5, np.array([[1, 9, 256, 257, 300, 301, 302, 303, 304, 305]]))
    admissions = policy.end_pass()
    nine = [a for a in admissions if a.expert == 9]
    assert nine and nine[0].victim == 0
    table = policy.table()
    assert table[5, 0] == ec.sentinel_id(0)  # the evicted expert: a miss in pass 1
    assert table[5, 9] == nine[0].slot  # card 0: virtual id = slot
    assert table[5, 1] == policy.layers[5].slot_of[1]
    # the remap of pass 1 for a row routing the evicted expert
    row = table[5][np.array([0, 1, 9])]
    assert row.tolist() == [255, policy.layers[5].slot_of[1], nine[0].slot]


def test_config_default_off(monkeypatch):
    for name in (ec.CACHE_ENV, ec.MODE_ENV, ec.LAYERS_ENV):
        monkeypatch.delenv(name, raising=False)
    assert ec.config_from_env() is None
    monkeypatch.setenv(ec.CACHE_ENV, "off")
    assert ec.config_from_env() is None
    monkeypatch.setenv(ec.CACHE_ENV, "on")
    config = ec.config_from_env()
    assert config.slots == 128 and config.mode == "lru" and config.window == 8 and config.budget_mb == 8.0
    assert abs(config.budget_experts - 8.0 / 2.7648) < 1e-9
    monkeypatch.setenv(ec.MODE_ENV, "frozen")
    monkeypatch.setenv(ec.LAYERS_ENV, "30-31,40")
    config = ec.config_from_env()
    assert config.mode == "frozen" and config.layers == (30, 31, 40)
    monkeypatch.setenv(ec.MODE_ENV, "bogus")
    with pytest.raises(ValueError):
        ec.config_from_env()


def test_reset_mode_applies_at_the_prompts_first_prefill_chunk():
    """Reset mode restores the warm contents before a prompt's first prefill chunk (so the prefill reads them), once
    per prompt: later chunks and decode passes do not reset; a streamed prompt (the prefill runner's note_prompt, no
    traced chunk) resets at its first decode pass; lru mode never resets (host side, uploads stubbed)."""

    class Trace:
        def __init__(self, label):
            self.label = label

    def make(mode):
        warm = {3: [list(range(0, 256)), list(range(256, 512))]}
        cache = ec.Qwen38ExpertCache.__new__(ec.Qwen38ExpertCache)
        cache.config = ec.ExpertCacheConfig(slots=8, mode=mode, window=0, budget_mb=4.0 * ec.EXPERT_MB)
        cache.policy = ec.ExpertCachePolicy((3,), 8, 2, budget=4.0, window=0, mode=mode, warm=warm)
        cache.closed, cache.passes, cache.prefill_chunks, cache.policy_ms = False, 0, 0, 0.0
        cache._pass_rows, cache._pending_reset, cache._prefilling = {}, False, False
        cache._observed, cache._plan = set(), None
        cache.applied = []
        cache._apply = lambda admissions, batches=None, future=None, *, full=False: cache.applied.append(full)
        cache._batches = lambda admissions: [[(a.layer, a.expert, a.slot) for a in admissions]] if admissions else []
        cache._log = lambda stats: None
        return cache

    data = _traffic(30, (3,), 5, seed=4)
    for mode in ("reset", "lru"):
        cache = make(mode)
        warm_contents = cache.policy.cached(3)
        for arr in data["ids"][:10]:  # a request's decode passes move the cache away from the warm contents
            cache.boundary(Trace("decode"))
            cache.policy.observe(3, arr[3])
        cache.boundary(Trace("decode"))
        assert cache.policy.cached(3) != warm_contents
        fulls = len([f for f in cache.applied if f])
        cache.boundary(Trace("prefill chunk 0"))  # the next prompt's first chunk
        after_first = cache.policy.cached(3)
        cache.policy.observe(3, data["ids"][10][3])
        cache.boundary(Trace("prefill chunk 1"))  # its second chunk: no reset, no decision
        if mode == "reset":
            assert after_first == warm_contents and cache.applied[-1] is True
            assert len([f for f in cache.applied if f]) == fulls + 1
        else:
            assert after_first != warm_contents and len([f for f in cache.applied if f]) == fulls == 0
        assert cache.policy.cached(3) == after_first
        cache.boundary(Trace("decode"))  # the first decode pass: an ordinary boundary
        assert len([f for f in cache.applied if f]) == (fulls + 1 if mode == "reset" else 0)
        # a streamed prompt (no traced chunk): the runner's note_prompt, the reset at its first decode pass
        for arr in data["ids"][11:21]:
            cache.policy.observe(3, arr[3])
            cache.boundary(Trace("decode"))
        moved = cache.policy.cached(3)
        cache.note_prompt()
        cache.note_prompt()  # the same prompt's next scheduler chunk
        assert cache.policy.cached(3) == moved
        cache.boundary(Trace("decode"))
        if mode == "reset":
            assert moved != warm_contents and cache.policy.cached(3) == warm_contents
            assert len([f for f in cache.applied if f]) == fulls + 2
        else:
            assert len([f for f in cache.applied if f]) == 0


def test_launch_support_allowlist():
    """M5 C4: the cache is validated on TP2, --max-model-len <= 32768, 1-2 sequences; FIT3: and above that at 2
    sequences (the long layout); anything else gets a reason (unknown context / seqs are not checked: the chain knows
    only its TP; a long context with unknown seqs is refused)."""

    for tp, context, seqs in ((2, 32704, 1), (2, 32768, 2), (2, None, None), (2, 65536, 2), (2, 262080, 2)):
        assert ec.launch_support(tp, context, seqs, unvalidated=False) is None
    for args, part in (((1,), "TP1"), ((1, 32704, 1), "TP1"), ((4, None, None), "TP4"),
                       ((2, 262080, 1), "--max-model-len 262080"), ((2, 65536, None), "--max-model-len 65536"),
                       ((2, 262080, 4), "--max-num-seqs 4"),
                       ((2, 32704, 3), "--max-num-seqs 3"), ((2, 32704, 0), "--max-num-seqs 0")):
        why = ec.launch_support(*args, unvalidated=False)
        assert why is not None and f"with {part} " in why and why.startswith("QWEN38_EXPERT_CACHE is not supported")


def test_per_layer_counters_add_up():
    """C5: per cached layer, distinct hits / misses per pass and admissions, summed over the serve; they add up to the
    pooled totals and do not change a decision; frozen counts hits and misses, no admissions."""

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
        assert all(0.0 <= v["hit"] <= 1.0 for v in per.values())
        assert (policy.total.admissions > 0) == (mode == "lru")


def test_warm_default_is_the_repo_file():
    """C5: with the cache on and no QWEN38_EXPERT_CACHE_SETS the chain starts from the repo warm set (48 layers, 512
    ranked experts each); an explicit file wins; the defaults' resident lists parse."""

    import json

    from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import parse_resident_override

    assert ec.config_from_env({"QWEN38_EXPERT_CACHE": "1"}).warm == ec.WARM_FILE
    assert ec.config_from_env({"QWEN38_EXPERT_CACHE": "1", "QWEN38_EXPERT_CACHE_SETS": "/x.json"}).warm == "/x.json"
    assert ec.config_from_env({}) is None and ec.config_from_env({"QWEN38_EXPERT_CACHE": "0"}) is None
    ranks = json.load(open(ec.WARM_FILE))["rank"]
    assert sorted(map(int, ranks)) == list(range(48)) and all(sorted(v) == list(range(512)) for v in ranks.values())
    assert ec.warm_ranks(ec.WARM_FILE, 5, 2)[1][0] >= 256
    for seqs, text in ec.DEFAULT_RESIDENT.items():
        assert parse_resident_override(text)


# ---------------------------------------------------------------- M5 C6: the decision and the staging write off the path


class _FakeStager:
    def __init__(self, log, tp, staged=8):
        self.log, self.tp, self.staged = log, tp, staged

    def stage(self, items):
        pairs = [[] for _ in range(self.tp)]
        for layer, expert, slot in items:
            d = ec.home_card(expert, self.tp)
            pairs[d].append((len(pairs[d]), int(layer), int(slot)))
        self.log.append(("stage", tuple(items)))
        return pairs

    def write(self, count, cq_id=0):
        self.log.append(("write", count, cq_id))

    def copy(self, slots, pairs):
        self.log.append(("copy", tuple(tuple(p) for p in pairs)))


class _FakeCpu:
    def __init__(self, log):
        self.log = log

    def set_layer_mask(self, layer, cached):
        self.log.append(("mask", layer, tuple(cached)))


class _InlineFuture:
    """The plan thread, deferred: the job runs when its result is asked for (so a test sees what happens before)."""

    def __init__(self, job, args, log):
        self.job, self.args, self.log, self.done = job, args, log, None

    def result(self):
        if self.done is None:
            self.log.append(("plan_thread",))
            self.done = self.job(*self.args)
        return self.done


class _InlineExecutor:
    def __init__(self, log):
        self.log = log

    def submit(self, job, *args):
        return _InlineFuture(job, args, self.log)


@pytest.fixture
def fake_events(monkeypatch):
    import ttnn

    log = []
    counter = iter(range(1, 10**6))

    def record_event(mesh, cq_id=0):
        token = ("event", cq_id, next(counter))
        log.append(("record", cq_id, token))
        return token

    def wait_for_event(cq_id, token):
        log.append(("wait", cq_id, token))

    monkeypatch.setattr(ttnn, "record_event", record_event)
    monkeypatch.setattr(ttnn, "wait_for_event", wait_for_event)
    return log


def _fake_cache(log, *, stage, tail_cq, mode="lru", layers=(3, 7), slots=8, staged=8, budget=6.0):
    tp = 2
    warm = {l: [list(range(0, 256)), list(range(256, 512))] for l in layers}
    cache = ec.Qwen38ExpertCache.__new__(ec.Qwen38ExpertCache)
    cache.config = ec.ExpertCacheConfig(slots=slots, mode=mode, window=0, budget_mb=budget * ec.EXPERT_MB, stage=stage)
    cache.policy = ec.ExpertCachePolicy(layers, slots, tp, budget=budget, window=0, mode=mode, warm=warm)
    cache.tp_size, cache.layers, cache.stage, cache.tail_cq = tp, tuple(layers), stage, tail_cq
    cache.mesh_device, cache._last_layer = None, max(layers)
    cache.closed, cache.passes, cache.prefill_chunks, cache.policy_ms = False, 0, 0, 0.0
    cache._pass_rows, cache._pending_reset, cache._prefilling = {}, False, False
    cache._observed, cache._plan, cache._stage_trace = set(), None, None
    cache._parts_ms = dict.fromkeys(("stage", "write", "copy", "table", "masks", "tail"), 0.0)
    cache._table_np = cache.policy.table()
    cache._masks = {l: frozenset(cache.policy.cached(l)) for l in layers}
    cache.stager = _FakeStager(log, tp, staged)
    cache.cpu = _FakeCpu(log)
    cache.slots = {l: type("Slot", (), {"w0_w1": None, "w2": None})() for l in layers}
    cache._background = _InlineExecutor(log)
    cache._write_table = lambda: log.append(("table", cache._table_np.tobytes()))
    cache._log = lambda stats: None
    return cache


def _drive(cache, data, layers, *, tail=True, prefill_at=()):
    """Decode passes: boundary, then each layer's cut (observe, routed_done), then the driver's pass tail. A prefill
    chunk (boundary with a prefill label, no tail) runs before the passes in ``prefill_at``."""

    class Trace:
        def __init__(self, label):
            self.label = label

    log = cache.stager.log
    for k, arr in enumerate(data["ids"]):
        if k in prefill_at:
            log.append(("boundary", "prefill"))
            cache.boundary(Trace("prefill chunk 0"))
        log.append(("boundary", "decode"))
        cache.boundary(Trace("decode"))
        for l in layers:
            cache.observe(l, arr[l])
            cache.routed_done(l)
        log.append(("tail",))
        if tail:
            cache.pass_tail()
    log.append(("boundary", "decode"))
    cache.boundary(Trace("decode"))


def _switches(log):
    """What the device and the CPU see, in order: the slot copies, the tables, the masks (the staging write's queue
    and its timing aside)."""

    return [e for e in log if e[0] in ("copy", "table", "mask", "boundary", "tail")]


@pytest.mark.parametrize("mode", ["lru", "reset"])
def test_tail_stages_switch_like_the_boundary(fake_events, mode):
    """M5 C6: every stage mode (early with the plan thread, tail on the pass thread, with or without the driver's pass
    tail, with or without a tail queue) makes the same decisions and the same switches (slot copies, tables, CPU masks)
    in the same order as the C2 boundary form; prefill chunks in between see no switch."""

    layers = (3, 7)
    data = _traffic(60, layers, 5, seed=11)
    runs = {}
    for stage, tail_cq, tail in [
        ("boundary", None, False),
        ("early", 1, True),
        ("early", None, True),
        ("early", 1, False),
        ("tail", 1, True),
        ("tail", 1, False),
    ]:
        log = []
        cache = _fake_cache(log, stage=stage, tail_cq=tail_cq, mode=mode)
        _drive(cache, data, layers, tail=tail, prefill_at=(20, 41))
        runs[(stage, tail_cq, tail)] = (_switches(log), cache.policy.layer_summary(), cache.policy.table().tobytes())
        assert np.array_equal(cache._table_np, cache.policy.table())
        assert all(cache._masks[l] == frozenset(cache.policy.cached(l)) for l in layers)
    reference = runs[("boundary", None, False)]
    assert sum(e[0] == "copy" for e in reference[0]) > 20
    for key, run in runs.items():
        assert run == reference, key


@pytest.mark.parametrize("stage", ["tail", "early"])
def test_tail_write_ordering(fake_events, stage):
    """The pass tail writes the first batch's staging on the tail queue after the last copy out of the positions
    (queue 0's event), then records an event; the boundary waits for it on queue 0 before the copy and does not write
    that batch again; with no tail queue the boundary writes on queue 0 as before (no events)."""

    layers = (3, 7)
    data = _traffic(12, layers, 5, seed=12)
    shared = fake_events  # the stager's, the CPU's and the events' calls in one order
    cache = _fake_cache(shared, stage=stage, tail_cq=1)
    _drive(cache, data, layers)
    writes = [e for e in shared if e[0] == "write"]
    assert writes and all(e[2] == 1 for e in writes), "every first-batch staging write is on the tail queue"
    copies = 0
    last_release = None
    for i, e in enumerate(shared):
        if e[0] == "write":
            # after the plan was resolved and the positions' release event (if any) waited for on the tail queue
            if last_release is not None:
                assert shared[i - 1] == ("wait", 1, last_release)
            assert shared[i + 1][:2] == ("record", 1)
            pending = shared[i + 1][2]
        if e[0] == "copy":
            copies += 1
            j = max(k for k in range(i) if shared[k][0] in ("wait", "write"))
            assert shared[j] == ("wait", 0, pending), "queue 0 waits for the tail's write, which it does not repeat"
            assert shared[i + 1][:2] == ("record", 0), "the positions' release event follows the copy"
            last_release = shared[i + 1][2]
    assert copies >= 5
    # the decision runs at the pass tail (early: the plan thread, deferred here), never inside the last cut
    assert (("plan_thread",) in shared) == (stage == "early")
    for i, e in enumerate(shared):
        if e[0] == "stage":
            assert max(k for k in range(i) if shared[k][0] in ("tail", "boundary")) == max(
                k for k in range(i) if shared[k][0] == "tail"
            ), "first-batch staging happens at the pass tail"
    # no tail queue: the boundary writes on queue 0, no events
    log = []
    before = len(fake_events)
    cache = _fake_cache(log, stage=stage, tail_cq=None)
    _drive(cache, data, layers)
    assert [e for e in log if e[0] == "write"] and all(e[2] == 0 for e in log if e[0] == "write")
    assert len(fake_events) == before


def test_observations_after_the_last_cut_are_the_next_pass(fake_events):
    """The pass's observations are taken at its last cached cut: observations recorded while its decision is still
    pending (e.g. a prefill chunk's rows) belong to the next pass, as with the C2 synchronous decision."""

    layers = (3, 7)
    data = _traffic(3, layers, 5, seed=13)
    results = []
    for stage in ("early", "tail"):
        log = []
        cache = _fake_cache(log, stage=stage, tail_cq=1)
        for l in layers:
            cache.observe(l, data["ids"][0][l])
            cache.routed_done(l)
        pending = cache._plan
        assert pending is not None and not isinstance(pending, ec._Plan)
        cache.observe(3, data["ids"][1][3])  # before the decision ran
        assert set(cache.policy._seen) == {3}
        cache.pass_tail()
        assert isinstance(cache._plan, ec._Plan) and set(cache.policy._seen) == {3}
        results.append((cache._plan.admissions, cache.policy.current.hits, cache.policy.current.misses))
    reference = ec.ExpertCachePolicy(layers, 8, 2, budget=6.0, window=0, warm={l: [list(range(256)), list(range(256, 512))] for l in layers})
    for l in layers:
        reference.observe(l, data["ids"][0][l])
    admissions = reference.end_pass()
    for got, hits, misses in results:
        assert [(a.layer, a.expert, a.slot, a.victim) for a in got] == [(a.layer, a.expert, a.slot, a.victim) for a in admissions]
        assert (hits, misses) == (reference.current.hits, reference.current.misses)


@pytest.mark.parametrize("stage", ["tail", "early"])
def test_reset_waits_for_the_tail_write(fake_events, stage):
    """A reset due at a prompt's first prefill chunk, after a pass tail wrote a staging batch: queue 0 waits for that
    write before it stages and writes the reset's batches (they reuse the positions), and the table is rebuilt."""

    layers = (3, 7)
    data = _traffic(8, layers, 5, seed=14)
    log = []
    cache = _fake_cache(log, stage=stage, tail_cq=1, mode="reset")
    _drive(cache, {"ids": data["ids"][:7]}, layers)
    for l in layers:
        cache.observe(l, data["ids"][7][l])
        cache.routed_done(l)
    cache.pass_tail()
    written = cache._plan.written
    assert written is not None
    cache.note_prompt()
    before = len(log), len(fake_events)

    class Trace:
        label = "prefill chunk 0"

    cache.boundary(Trace())
    waits = [e for e in fake_events[before[1]:] if e[0] == "wait"]
    assert waits[0] == ("wait", 0, written)
    assert [e[2] for e in log[before[0]:] if e[0] == "write"] and all(e[2] == 0 for e in log[before[0]:] if e[0] == "write")
    assert np.array_equal(cache._table_np, cache.policy.table())
    assert all(cache.policy.cached(l) == tuple(range(8)) + tuple(range(256, 264)) for l in layers)


def test_stage_default_is_tail(monkeypatch):
    """M5 C6: the default stage is ``tail`` (the decision on the pass thread at the pass tail); early and boundary stay
    selectable; anything else is refused."""

    monkeypatch.setenv(ec.CACHE_ENV, "on")
    monkeypatch.delenv(ec.STAGE_ENV, raising=False)
    assert ec.config_from_env().stage == "tail" and ec.ExpertCacheConfig(slots=8).stage == "tail"
    for stage in ("early", "boundary", "tail"):
        monkeypatch.setenv(ec.STAGE_ENV, stage)
        assert ec.config_from_env().stage == stage
    monkeypatch.setenv(ec.STAGE_ENV, "bogus")
    with pytest.raises(ValueError):
        ec.config_from_env()
