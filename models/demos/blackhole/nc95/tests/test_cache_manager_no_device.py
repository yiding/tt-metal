# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N38 S3 cache manager (tt/cache_manager.py) and its CachePath wiring.

Ported from q38fn ``tests/test_expert_cache_no_device.py`` (the M5 C6 tail / boundary tests and the reset test, with
the same fakes: stager, events, an inline plan thread): every stage mode switches like the boundary form; the tail's
staging write ordering against queue 0's copies; observations after the pass's last cut are the next pass's; a reset
waits for an in-flight tail write; reset mode applies once per prompt; the stage default.

nc95: the upload batches; the table rebuilt per changed layer equals the policy's; the host masks; the image set's
refusal names the build command; the stager's position assignment and the copy items (both matrices per expert, one
program); the SlotCopier work-list layout; CachePath's pass hooks (an eager pass's boundary once, at its first cached
layer; observation, the pass close and the deferred tail at the last cached layer; suspend)."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")
torch = pytest.importorskip("torch")

from models.demos.blackhole.nc95.tt import banked_host as BH  # noqa: E402
from models.demos.blackhole.nc95.tt import cache_manager as CM  # noqa: E402
from models.demos.blackhole.nc95.tt import expert_cache as EC  # noqa: E402


def _traffic(passes, layers, rows, seed):
    """q38fn's traffic: per pass per layer ``rows`` x 10 global ids (5 of each file, Zipf-like, a drifting hot set)."""
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, 257) ** 1.1
    weights /= weights.sum()
    perm = {l: [rng.permutation(256), rng.permutation(256) + 256] for l in layers}
    out = []
    for k in range(passes):
        arr = {}
        for l in layers:
            a = np.zeros((rows, 10), np.int64)
            for r in range(rows):
                drift = (k // 50) % 3
                card0 = perm[l][0][(rng.choice(256, 5, replace=False, p=weights) + drift * 17) % 256]
                card1 = perm[l][1][(rng.choice(256, 5, replace=False, p=weights) + drift * 29) % 256]
                a[r] = np.concatenate([card0, card1])
            arr[l] = a
        out.append(arr)
    return {"ids": out}


class _FakeStager:
    def __init__(self, log, tp, staged=8):
        self.log, self.tp, self.staged, self.room = log, tp, staged, 2 * staged

    def stage(self, items):
        self.log.append(("stage", tuple(items)))
        return [(j, int(layer), int(slot)) for j, (layer, _, slot) in enumerate(items)]

    def write(self, count, cq_id=0):
        self.log.append(("write", count, cq_id))

    def copy(self, slots, pairs):
        self.log.append(("copy", tuple(pairs)))


class _FakeCpu:
    def __init__(self, log):
        self.log = log

    def set_layer_mask(self, layer, cached):
        self.log.append(("mask", layer, tuple(cached)))


class _InlineFuture:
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


def _warm(layers):
    """The first of one file, then the first of the other, and so on"""
    return {l: [[e for pair in zip(range(256), range(256, 512)) for e in pair]] for l in layers}


def _fake_cache(log, *, stage, tail_cq, mode="lru", layers=(3, 7), slots=8, staged=8, budget=6.0):
    tp = 2
    cache = CM.CacheManager.__new__(CM.CacheManager)
    cache.config = EC.ExpertCacheConfig(slots=slots, mode=mode, window=0, budget_mb=budget * EC.expert_mb(4), stage=stage)
    cache.policy = EC.ExpertCachePolicy(layers, cache.config.half_slots, 1, budget=2 * budget, window=0, mode=mode,
                                        warm=_warm(layers))
    cache.tp, cache.layers, cache.stage, cache.tail_cq = tp, tuple(layers), stage, tail_cq
    cache.row = {o: i for i, o in enumerate(cache.policy.order)}
    cache.mesh, cache._last_layer = None, max(layers)
    cache.closed, cache.passes, cache.policy_ms = False, 0, 0.0
    cache._pass_rows, cache._pending_reset, cache._prefilling = {}, False, False
    cache._observed, cache._plan = set(), None
    cache._parts_ms = dict.fromkeys(("stage", "write", "copy", "table", "masks", "tail"), 0.0)
    cache._table_np = cache.policy.table()
    cache._masks = {l: frozenset(cache.policy.cached(l)) for l in layers}
    cache._miss = {l: CM._miss_array(cache._masks[l]) for l in layers}
    cache.stager = _FakeStager(log, tp, staged)
    cache.cpu = _FakeCpu(log)
    cache.slots = {l: {"w1": None, "w2": None} for l in layers}
    cache._background = _InlineExecutor(log)
    cache._write_table = lambda: log.append(("table", cache._table_np.tobytes()))
    cache._log = lambda stats: None
    cache.dropped_misses = 0
    cache.used = {o: np.zeros(EC.ROUTED_EXPERTS, dtype=np.int64) for o in cache.policy.order}
    return cache


def _drive(cache, data, layers, *, tail=True, prompt_at=()):
    """Decode passes: boundary, then each layer's cut (observe, routed_done), then the pass tail (CachePath's deferred
    call). A prompt (``note_prompt``: the model's prefill, which reads no slot) starts before the passes in
    ``prompt_at``."""
    log = cache.stager.log
    for k, arr in enumerate(data["ids"]):
        if k in prompt_at:
            log.append(("prompt",))
            cache.note_prompt()
        log.append(("boundary", "decode"))
        cache.boundary()
        for l in layers:
            cache.observe(l, arr[l])
            cache.routed_done(l)
        log.append(("tail",))
        if tail:
            cache.pass_tail()
    log.append(("boundary", "decode"))
    cache.boundary()


def _switches(log):
    return [e for e in log if e[0] in ("copy", "table", "mask", "boundary", "tail", "prompt")]


# ---------------------------------------------------------------- ported (q38fn M5 C6)


@pytest.mark.parametrize("mode", ["lru", "reset"])
def test_tail_stages_switch_like_the_boundary(fake_events, mode):
    """Every stage mode (early with the plan thread, tail on the pass thread, with or without the pass tail, with or
    without a tail queue) makes the same decisions and the same switches (slot copies, tables, masks) in the same order
    as the boundary form; prompts in between see the reset (reset mode) at the next pass's boundary."""
    layers = (3, 7)
    data = _traffic(60, layers, 5, seed=11)
    runs = {}
    for stage, tail_cq, tail in [("boundary", None, False), ("early", 1, True), ("early", None, True),
                                 ("early", 1, False), ("tail", 1, True), ("tail", 1, False)]:
        log = []
        cache = _fake_cache(log, stage=stage, tail_cq=tail_cq, mode=mode)
        _drive(cache, data, layers, tail=tail, prompt_at=(20, 41))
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
    that batch again; with no tail queue the boundary writes on queue 0 (no events)."""
    layers = (3, 7)
    data = _traffic(12, layers, 5, seed=12)
    shared = fake_events
    cache = _fake_cache(shared, stage=stage, tail_cq=1)
    _drive(cache, data, layers)
    writes = [e for e in shared if e[0] == "write"]
    assert writes and all(e[2] == 1 for e in writes), "every first-batch staging write is on the tail queue"
    copies, last_release, pending = 0, None, None
    for i, e in enumerate(shared):
        if e[0] == "write":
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
    assert (("plan_thread",) in shared) == (stage == "early")
    for i, e in enumerate(shared):
        if e[0] == "stage":
            assert max(k for k in range(i) if shared[k][0] in ("tail", "boundary")) == max(
                k for k in range(i) if shared[k][0] == "tail"), "first-batch staging happens at the pass tail"
    log = []
    before = len(fake_events)
    cache = _fake_cache(log, stage=stage, tail_cq=None)
    _drive(cache, data, layers)
    assert [e for e in log if e[0] == "write"] and all(e[2] == 0 for e in log if e[0] == "write")
    assert len(fake_events) == before


def test_observations_after_the_last_cut_are_the_next_pass(fake_events):
    layers = (3, 7)
    data = _traffic(3, layers, 5, seed=13)
    results = []
    for stage in ("early", "tail"):
        cache = _fake_cache([], stage=stage, tail_cq=1)
        for l in layers:
            cache.observe(l, data["ids"][0][l])
            cache.routed_done(l)
        pending = cache._plan
        assert pending is not None and not isinstance(pending, CM._Plan)
        cache.observe(3, data["ids"][1][3])  # before the decision ran
        assert set(cache.policy._seen) == {3}
        cache.pass_tail()
        assert isinstance(cache._plan, CM._Plan) and set(cache.policy._seen) == {3}
        results.append((cache._plan.admissions, cache.policy.current.hits, cache.policy.current.misses))
    reference = EC.ExpertCachePolicy(layers, 16, 1, budget=12.0, window=0, warm=_warm(layers))
    for l in layers:
        reference.observe(l, data["ids"][0][l])
    admissions = reference.end_pass()
    for got, hits, misses in results:
        assert [(a.layer, a.expert, a.slot, a.victim) for a in got] == [(a.layer, a.expert, a.slot, a.victim) for a in admissions]
        assert (hits, misses) == (reference.current.hits, reference.current.misses)


@pytest.mark.parametrize("stage", ["tail", "early"])
def test_reset_waits_for_the_tail_write(fake_events, stage):
    """A reset due (a new prompt) after a pass tail wrote a staging batch: queue 0 waits for that write before it
    stages and writes the reset's batches (they reuse the positions), and the table is rebuilt."""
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
    cache.pass_tail()  # a reset is due: the tail does nothing more
    cache.boundary()
    waits = [e for e in fake_events[before[1]:] if e[0] == "wait"]
    assert waits[0] == ("wait", 0, written)
    assert [e[2] for e in log[before[0]:] if e[0] == "write"] and all(e[2] == 0 for e in log[before[0]:] if e[0] == "write")
    assert np.array_equal(cache._table_np, cache.policy.table())
    assert all(cache.policy.cached(l) == tuple(range(8)) + tuple(range(256, 264)) for l in layers)


def test_reset_mode_applies_once_per_prompt_at_its_first_decode_pass(fake_events):
    """Reset mode restores the warm contents at the first decode pass after a prompt starts (nc95: the prefill reads no
    slot, so no prefill boundary), once per prompt (repeated note_prompt calls are the same prompt); lru never resets."""
    data = _traffic(30, (3,), 5, seed=4)
    for mode in ("reset", "lru"):
        log = []
        cache = _fake_cache(log, stage="boundary", tail_cq=None, mode=mode, layers=(3,), budget=4.0)
        fulls = []
        apply = cache._apply
        cache._apply = lambda adm, batches=None, prepared=None, *, full=False: (fulls.append(full),
                                                                               apply(adm, batches, prepared, full=full))
        warm_contents = cache.policy.cached(3)
        for arr in data["ids"][:10]:
            cache.boundary()
            cache.observe(3, arr[3])
        cache.boundary()
        moved = cache.policy.cached(3)
        assert moved != warm_contents
        cache.note_prompt()
        cache.note_prompt()  # the same prompt's next chunk
        assert cache.policy.cached(3) == moved
        cache.boundary()
        if mode == "reset":
            assert cache.policy.cached(3) == warm_contents and fulls[-1] is True and fulls.count(True) == 1
        else:
            assert fulls.count(True) == 0 and cache.policy.cached(3) != warm_contents
        cache.boundary()  # the next pass: an ordinary boundary
        assert fulls.count(True) == (1 if mode == "reset" else 0)


def test_stage_default_is_tail():
    assert EC.config_from_env({EC.CACHE_ENV: "on"}).stage == "tail" and EC.ExpertCacheConfig().stage == "tail"
    for stage in ("early", "boundary", "tail"):
        assert EC.config_from_env({EC.CACHE_ENV: "on", EC.STAGE_ENV: stage}).stage == stage
    with pytest.raises(ValueError):
        EC.config_from_env({EC.CACHE_ENV: "on", EC.STAGE_ENV: "bogus"})
    assert not EC.config_from_env({EC.CACHE_ENV: "on"}).no_cpu
    assert EC.config_from_env({EC.CACHE_ENV: "on", EC.NO_CPU_ENV: "1"}).no_cpu


# ---------------------------------------------------------------- nc95


def test_batches_fill_the_staging_room_and_skip_superseded_admissions():
    cache = _fake_cache([], stage="boundary", tail_cq=None, staged=2)
    A = EC.Admission
    p = cache.policy
    # make the policy hold what the admissions say (slot_of is the truth the batches check against)
    for l, e, s in ((3, 300, 1), (3, 301, 2), (3, 302, 3), (7, 5, 0)):
        p.layers[l].slot_of[e] = s
    adm = [A(3, 300, 1, None), A(3, 301, 2, None), A(3, 302, 3, None), A(7, 5, 0, None), A(7, 6, 1, None)]
    batches = cache._batches(adm)  # (7, 6) is not in the policy's contents (admitted then evicted): skipped
    assert batches == [[(3, 300, 1), (3, 301, 2), (3, 302, 3), (7, 5, 0)]]
    cache.stager.room = 3
    assert cache._batches(adm) == [[(3, 300, 1), (3, 301, 2), (3, 302, 3)], [(7, 5, 0)]]


def test_table_rebuild_equals_the_policy_table_and_masks_follow():
    log = []
    cache = _fake_cache(log, stage="boundary", tail_cq=None)
    data = _traffic(40, (3, 7), 5, seed=21)
    for arr in data["ids"]:
        cache.boundary()
        for l in (3, 7):
            cache.observe(l, arr[l])
            cache.routed_done(l)
        assert np.array_equal(cache._table_np, cache.policy.table())
        for l in (3, 7):
            rows = cache._table_np[:, cache.row[l]]
            cached = {e for e in range(512) if rows[0, e] != EC.NOT_CACHED}
            assert cached == set(cache._masks[l]) == set(cache.policy.cached(l))
            ids = arr[l]
            want = np.array([[e not in cached for e in r] for r in ids])
            assert np.array_equal(cache.misses(l, ids), want)
    assert any(e[0] == "copy" for e in log)


def test_images_refuse_missing_files_with_the_build_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="banked_host --layers L18"):
        CM.Images(tmp_path, {6: "L18.moe"}, 2)
    lay = BH.matrix_layout("w1")
    assert CM.Images.__new__(CM.Images) is not None and lay.image_bytes == 8 * lay.bank_bytes


@pytest.fixture(params=[4, 8], ids=["bf4", "bf8"])
def small_images(tmp_path, monkeypatch, request):
    """Images of one layer with 4 experts per file, and what each card must have of every expert: {kind: [card][expert] uint8 [8, run]}"""
    monkeypatch.setattr(BH, "matrix_layout", lambda kind, E=4, bits=4, real=BH.matrix_layout: real(kind, E, bits))
    bits = request.param
    rng, want = np.random.default_rng(1), {}
    for k in CM.KINDS:
        lay = BH.matrix_layout(k, bits=bits)
        tiles = [rng.integers(0, 256, size=lay.E * lay.KT * lay.NT * lay.tile_bytes, dtype=np.uint8) for _ in range(2)]
        for d, t in enumerate(tiles):
            BH.banked_image(t, lay).tofile(BH.image_path(tmp_path, f"L18.moe.{k}", d))
        halves = np.split(np.concatenate(tiles).reshape(8, lay.KT, lay.NT, lay.tile_bytes), 2, axis=2 if k == "w1" else 1)
        images = [BH.banked_image(h.reshape(-1), BH.half_layout(k, 8, bits)) for h in halves]
        want[k] = [[BH.expert_bytes(i, BH.half_layout(k, 8, bits), e) for e in range(8)] for i in images]
    with pytest.raises(FileNotFoundError, match=f"--format bf{12 - bits}"):  # files of the other format
        CM.Images(tmp_path, {6: "L18.moe"}, 2, 12 - bits)
    im = CM.Images(tmp_path, {6: "L18.moe"}, 2, bits)
    yield im, want
    im.close()


def test_images_give_each_card_its_half_of_an_expert(small_images):
    im, want = small_images
    for k in CM.KINDS:
        for e in range(8):
            assert all(np.array_equal(a, b[e]) for a, b in zip(im.expert_bytes(6, k, e), want[k]))


def test_warm_fill_and_staging_put_the_halves_in_their_places(small_images, monkeypatch):
    """fill_slots: slot j of both cards has the halves of the j-th expert, an empty slot zeros, also where the layer before had an expert and
    in host memory that wasn't zero; layers share the host tensors. ExpertStager.stage: the j-th expert of a batch is at place j % 2 of
    position j // 2."""
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    im, want = small_images
    twins = []

    def twin(mesh, tp, lay):
        t = SimpleNamespace(layout=lay, views=[np.zeros(8 * lay.bank_units * lay.unit_tiles * lay.tile_bytes, np.uint8) for _ in range(tp)],
                            write=lambda cq_id=0: None)
        t.banked = t
        twins.append(t)
        return t

    made, size = [], lambda lay: 8 * lay.bank_units * lay.unit_tiles * lay.tile_bytes

    def host(tp, lay, zeros=None):
        made.append([np.full(size(lay), 255, np.uint8) for _ in range(tp)])
        return made[-1], made[-1]

    def copy(views, device, cq_id=0):
        device.views = [v.copy() for v in views]

    monkeypatch.setattr(XC, "host_image", host)
    monkeypatch.setattr(XL, "bank_buffer", lambda lay, mesh: SimpleNamespace())
    monkeypatch.setattr(XC.ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(XC, "banked_twin", twin)
    monkeypatch.setattr(XC, "SlotCopier", lambda mesh, tp, run, capacity: SimpleNamespace(run=run, capacity=capacity))

    def at(t, card, place):
        return getattr(t, "t", t).views[card].reshape(8, t.layout.E, -1)[:, place]

    hosts, layers = {}, ([5, -1, 0], [-1, 3, 1], [2, -1, -1])
    for experts, got in [(experts, CM.fill_slots(None, 2, im, 6, experts, hosts=hosts)) for experts in layers]:
        for k in CM.KINDS:
            assert got[k].layout.E == 3
            for card in range(2):
                for j, e in enumerate(experts):
                    assert np.array_equal(at(got[k], card, j), want[k][card][e]) if e >= 0 else not at(got[k], card, j).any()
    assert len(made) == len(CM.KINDS)
    st = CM.ExpertStager(None, 2, im, staged=2)
    assert (st.room, st.copier.capacity, st.run) == (4, 8, {4: 110592, 8: 208896}[im.bits])
    assert st.stage([(6, 7, 9), (6, 2, 1), (6, 4, 3)]) == [(0, 6, 9), (1, 6, 1), (2, 6, 3)]
    for j, e in enumerate((7, 2, 4)):
        for k in CM.KINDS:
            assert all(np.array_equal(at(st.positions[j // 2][k], card, j % 2), want[k][card][e]) for card in range(2))
    st._pool.shutdown()


def test_host_images_are_zero_and_have_memory_of_their_own():
    """What is written into one image shows neither in the other card's nor in the next image made from the same zeros."""
    from models.demos.blackhole.nc95.tt.fused import xcache as XC

    zeros, kept = {}, []
    for bits in (4, 8):
        lay = CM.device_layout("w1", 2, bits)
        for _ in range(2):
            host, views = XC.host_image(2, lay, zeros)
            assert [v.size for v in views] == [2 * 8 * XC.expert_run(lay)] * 2 and not any(v.any() for v in views)
            views[0][:] = 255
            assert not views[1].any() and XC._writable(host, 0).all()
            views[1][:] = 255
            kept.append(host)
    assert len(zeros) == 1 and not any(z.any() for z in zeros.values())


def test_streamer_reads_every_byte_of_its_host_images(small_images, monkeypatch):
    """The images of all layers hold the files' bytes, with host memory that wasn't zero before; a file that can't be read stops the opening."""
    from models.demos.blackhole.nc95.tt import stream as ST
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    im, want = small_images
    monkeypatch.setattr(BH, "ALL_EXPERTS", 8), monkeypatch.setattr(BH, "CARD_EXPERTS", 4)

    def host(tp, lay, zeros):
        views = [np.full(8 * lay.bank_units * lay.unit_tiles * lay.tile_bytes, 255, np.uint8) for _ in range(tp)]
        return views, views

    monkeypatch.setattr(XC, "host_image", host)
    monkeypatch.setattr(XL, "bank_buffer", lambda lay, mesh: SimpleNamespace())
    s = ST.Streamer(None, 2, im, [6], 0, prepin=False)
    for k in CM.KINDS:
        for card in range(2):
            assert np.array_equal(s.host[6][k][card].reshape(8, 8, -1), np.stack([want[k][card][e] for e in range(8)], 1))
    monkeypatch.setattr(ST.Streamer, "_read", lambda self, job: 1 // 0)
    with pytest.raises(ZeroDivisionError):
        ST.Streamer(None, 2, im, [6], 0, prepin=False)


def test_stager_positions_and_copy_items():
    """The copy moves both matrices of each staged expert from its place into the layer's slot pair, in one copier call; a write covers
    the positions that the batch has filled; more experts than there is room for are refused."""
    calls = []
    st = CM.ExpertStager.__new__(CM.ExpertStager)
    st.tp, st.staged, st.room, st._pool = 2, 2, 4, None
    st._read = lambda j, layer, expert: calls.append(("read", j, layer, expert))
    st.positions = [{k: SimpleNamespace(banked=f"pos{j}.{k}", write=lambda cq, n=f"pos{j}.{k}": calls.append(("write", n, cq)))
                     for k in CM.KINDS} for j in range(2)]
    st.copier = SimpleNamespace(copy=lambda items: calls.append(("copy", items)))
    pairs = st.stage([(6, 10, 4), (6, 300, 0), (9, 11, 7)])
    assert pairs == [(0, 6, 4), (1, 6, 0), (2, 9, 7)]
    assert calls == [("read", 0, 6, 10), ("read", 1, 6, 300), ("read", 2, 9, 11)]
    slots = {6: {"w1": "s6.w1", "w2": "s6.w2"}, 9: {"w1": "s9.w1", "w2": "s9.w2"}}
    st.copy(slots, pairs)
    assert calls[-1] == ("copy", [("pos0.w1", 0, "s6.w1", 4), ("pos0.w2", 0, "s6.w2", 4), ("pos0.w1", 1, "s6.w1", 0),
                                  ("pos0.w2", 1, "s6.w2", 0), ("pos1.w1", 0, "s9.w1", 7), ("pos1.w2", 0, "s9.w2", 7)])
    for count, written in ((0, 0), (1, 1), (2, 1), (3, 2), (4, 2)):
        calls.clear()
        st.write(count, 1)
        assert calls == [("write", f"pos{j}.{k}", 1) for j in range(written) for k in CM.KINDS]
    with pytest.raises(ValueError, match="more than 4"):
        st.stage([(6, e, e) for e in range(5)])


def test_slot_copier_work_list_layout(monkeypatch):
    """Items are (bank, source, target) for the 8 banks, each a tensor's number and the expert, spread over the cores' rows (count first);
    a run size of another layout, an expert outside its tensor or a doubly written slot is refused; no items: no
    program. Every card has the same list."""
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    runs = []
    monkeypatch.setattr(XC.ttnn, "copy_host_to_device_tensor", lambda h, d, cq_id=0: runs.append(("list", cq_id)))
    monkeypatch.setattr(XC.F, "run", lambda io, desc: runs.append(("run",)))
    cp = XC.SlotCopier.__new__(XC.SlotCopier)
    cp.tp, cp.cores, cp.capacity, cp.copies = 2, 4, 4, 0
    lay_s, lay_k = CM.device_layout("w1", 2), CM.device_layout("w1", 5)
    cp.run = XC.expert_run(lay_s)
    assert cp.run == 110592 and XC.expert_run(CM.device_layout("w2", 5)) == cp.run
    per = -(-cp.capacity * 8 // cp.cores)
    cp.row_words = 1 + 3 * per + (-(1 + 3 * per)) % 16
    cp.views = [np.zeros((cp.cores, cp.row_words), np.uint32) for _ in range(2)]
    cp.list = cp.list_host = None

    def banked(addr, lay):
        return SimpleNamespace(buffer_address=lambda: addr, layout=lay)

    src, dst = banked(1000, lay_s), banked(5000000, lay_k)
    assert cp.copy([]) == 0 and runs == []
    with pytest.raises(ValueError, match="know"):
        cp.copy([(src, 0, dst, 3)])
    cp.rust = SimpleNamespace(place=lambda t, e: {1000: 0, 5000000: 1}[t.buffer_address()] << 16 | e, descriptor="d")
    assert cp.copy([(src, 1, dst, 3)]) == 1
    assert runs == [("list", 0), ("run",)]
    v = cp.views[0]
    assert list(v[:, 0]) == [2, 2, 2, 2]
    got = [tuple(int(x) for x in v[i, 1 + 3 * j : 4 + 3 * j]) for i in range(4) for j in range(2)]
    assert got == [(b, 1, 1 << 16 | 3) for b in range(8)]
    assert np.array_equal(cp.views[0], cp.views[1])
    with pytest.raises(ValueError, match="outside"):
        cp.copy([(src, 0, dst, 5)])
    with pytest.raises(ValueError, match="twice"):
        cp.copy([(src, 0, dst, 1), (src, 1, dst, 1)])
    with pytest.raises(ValueError, match="exceed"):
        cp.copy([(src, 0, dst, s) for s in range(5)])
    with pytest.raises(ValueError, match="run"):
        cp.copy([(banked(0, XL.Layout(1, 24, 128, 1, 1, 0)), 0, dst, 0)])


def _path_with_manager(monkeypatch, log, last=9):
    from models.demos.blackhole.nc95.tt import cache_path as CP
    from models.demos.blackhole.nc95.tt import segments as SG

    path = CP.CachePath.__new__(CP.CachePath)
    path.recorder = SG.SegmentRecorder(object())
    path.replayer = SG.SegmentReplayer(object())
    path.eager_cuts, path._last, path._eager_open, path.observing = 0, last, False, True
    path._expect = lambda layers: None  # the places in the host's memory: test_route_to_host_no_device.py
    path.k, path.latent, path.config = 10, 768, EC.ExpertCacheConfig(no_cpu=True)
    mgr = SimpleNamespace(
        boundary=lambda trace=None: log.append(("boundary",)),
        observe=lambda l, ids: log.append(("observe", l, ids.shape)),
        misses=lambda l, ids: np.zeros(ids.shape, bool),
        routed_done=lambda l: log.append(("routed_done", l)),
        pass_tail=lambda: log.append(("pass_tail",)),
        note_prompt=lambda: log.append(("note_prompt",)),
        weights=lambda o: ("w1", "w2"),
        dropped_misses=0,
    )
    path.manager = mgr
    path.cpu, path.cpu_calls, path.cpu_pairs, path.cpu_ns = None, 0, 0, 0
    path.rows = {}
    path.cut_host, path.part_cuts = frozenset(), 0  # the S4 order unless a test sets parts
    path.part_ns = dict.fromkeys(("pre", "kernel", "post", "image", "write"), 0)
    monkeypatch.setattr(path, "buffers", lambda T: SimpleNamespace(record="rec"), raising=False)
    return path, mgr


def test_eager_pass_boundary_once_at_its_first_cached_layer(monkeypatch):
    """An eager pass runs the manager's boundary at its first cached layer's route (before it reads the table), not at
    the others; the last cached layer's eager cut ends the pass; inside a capture or suspend(): no boundary."""
    from models.demos.blackhole.nc95.tt.fused import moe_route

    log = []
    path, _ = _path_with_manager(monkeypatch, log)
    monkeypatch.setattr(path, "read", lambda cut, cq: torch.zeros(moe_route.record_words(1, 10, 768), dtype=torch.int32), raising=False)
    monkeypatch.setattr(path, "write", lambda cut, routed, cq: log.append(("write", cut.layer)), raising=False)
    path.table = "table"
    for o in (6, 7, 9):
        moe = SimpleNamespace(cache_layer=o, cache_row=o - 6)
        path.remap(moe, 1, "lat")
        path.cut(moe, 1)
    assert [e[0] for e in log].count("boundary") == 1 and log[0] == ("boundary",)
    assert ("routed_done", 9) in log and log.index(("pass_tail",)) > log.index(("routed_done", 9))
    assert not path._eager_open
    log.clear()
    with path.suspend():
        path.remap(SimpleNamespace(cache_layer=6, cache_row=0), 1, "lat")
        path.cut(SimpleNamespace(cache_layer=6, cache_row=0), 1)
    assert not any(e[0] in ("boundary", "observe", "routed_done") for e in log) and ("write", 6) in log
    log.clear()
    path.recorder = SimpleNamespace(capturing=True)  # inside a capture: the replay's pass hook is the boundary
    path.remap(SimpleNamespace(cache_layer=6, cache_row=0), 1, "lat")
    assert log == []


def test_compute_observes_closes_and_defers_the_tail_at_the_last_layer(monkeypatch):
    """compute: observe the record's global ids, count the misses (S3: dropped), routed_done; at the last cached layer
    the manager's pass_tail is deferred behind the next segment (D43 defer), not run inside the cut."""
    from models.demos.blackhole.nc95.tt import segments as SG
    from models.demos.blackhole.nc95.tt.fused import moe_route

    log = []
    path, mgr = _path_with_manager(monkeypatch, log)
    mgr.misses = lambda l, ids: np.ones(ids.shape, bool)
    words = torch.zeros(moe_route.record_words(3, 10, 768), dtype=torch.int32)
    words[:30] = torch.arange(30)
    rp = SG.SegmentReplayer(object())
    assert path.compute(SimpleNamespace(layer=7, rows=3), words, rp) is None
    assert log == [("observe", 7, (3, 10)), ("routed_done", 7)] and rp._deferred == [] and mgr.dropped_misses == 30
    path.compute(SimpleNamespace(layer=9, rows=3), words, rp)
    assert log[-1] == ("routed_done", 9) and ("pass_tail",) not in log and len(rp._deferred) == 1
    rp.flush_deferred()
    assert log[-1] == ("pass_tail",)


def test_compute_sums_the_misses_on_the_cpu_in_one_call(monkeypatch):
    """S4: a cut with misses makes one CPU call with the record's global ids, slot weights and lat and the host's miss
    mask (both cards), and returns its sum for host_lat; no misses: no call, None (host_lat zeros)."""
    from models.demos.blackhole.nc95.tt import segments as SG
    from models.demos.blackhole.nc95.tt.fused import moe_route

    log, calls = [], []
    path, mgr = _path_with_manager(monkeypatch, log)
    T = 3
    ids = torch.arange(T * 10, dtype=torch.int32) * 17 % 512
    ws = torch.linspace(0.1, 0.4, T * 10)
    lat = torch.randn(T, 768).to(torch.bfloat16)
    words = torch.zeros(moe_route.record_words(T, 10, 768), dtype=torch.int32)
    words[: T * 10] = ids
    words[T * 10 : 2 * T * 10] = ws.view(torch.int32)
    words[2 * T * 10 : 2 * T * 10 + T * 384] = lat.reshape(-1).view(torch.int32)
    missing = {17, 34, 340}
    mgr.misses = lambda l, x: np.isin(np.asarray(x), list(missing))

    class Cpu:
        def routed(self, layer, lat_, ids_, ws_, miss=None):
            calls.append((layer, lat_.clone(), ids_.clone(), ws_.clone(), miss.clone()))
            return torch.full((lat_.shape[0], 768), 2.0)

    path.cpu = Cpu()
    rp = SG.SegmentReplayer(object())
    out = path.compute(SimpleNamespace(layer=7, rows=T), words, rp)
    assert len(calls) == 1 and torch.equal(out, torch.full((T, 768), 2.0))
    layer, lat_, ids_, ws_, miss = calls[0]
    assert layer == 7 and torch.equal(lat_, lat) and torch.equal(ids_, ids.reshape(T, 10).long())
    assert torch.equal(ws_, ws.reshape(T, 10))
    assert torch.equal(miss, torch.from_numpy(np.isin(ids.reshape(T, 10).numpy(), list(missing))))
    assert path.cpu_calls == 1 and path.cpu_pairs == int(miss.sum()) == 3 and mgr.dropped_misses == 0
    missing.clear()
    assert path.compute(SimpleNamespace(layer=7, rows=T), words, rp) is None and len(calls) == 1


def test_replayer_wakes_the_cpu_before_each_expert_cut():
    """S4 (q38fn wake): the replayer calls ``wake`` as it enqueues a segment that ends at an expert cut, before the
    cut's read; none for a trace without cuts."""
    from models.demos.blackhole.nc95.tt import segments as SG

    log = []
    rp = SG.SegmentReplayer(object())
    rp.wake = lambda: log.append("wake")
    rp._enqueue = lambda tid: log.append(("enq", tid))
    rp.service = lambda cut, read_cq_id=None: log.append(("svc", cut.layer))
    cuts = [SG.SegmentCut(SG.EXPERT, "a", layer=3, rows=1, port=None),
            SG.SegmentCut(SG.EXPERT, "b", layer=5, rows=1, port=None)]
    trace = SimpleNamespace(trace_ids=[10, 11, 12], cuts=cuts, label="t")
    assert rp._run(trace, 0) == 3
    assert log == [("enq", 10), "wake", ("svc", 3), ("enq", 11), "wake", ("svc", 5), ("enq", 12)]


def test_cache_path_hands_the_slot_weights_and_the_prompt():
    log = []
    from models.demos.blackhole.nc95.tt import cache_path as CP

    path = CP.CachePath.__new__(CP.CachePath)
    path.manager, path.observing = None, True
    assert path.weights(SimpleNamespace(cache_layer=6)) is None
    path.note_prompt()
    path.manager = SimpleNamespace(weights=lambda o: ("w1", o), note_prompt=lambda: log.append("prompt"))
    assert path.weights(SimpleNamespace(cache_layer=6)) == ("w1", 6)
    path.note_prompt()
    with path.suspend():
        path.note_prompt()
    assert log == ["prompt"]


def test_s3_files_import_without_a_device():
    assert os.path.basename(CM.__file__) == "cache_manager.py" and CM.KINDS == ("w1", "w2")


def test_forced_ranks_put_every_routed_expert_first():
    """--dump-warm: the routed experts (by count, then id) lead each cached layer's rank, the rest keep the warm order;
    a frozen policy warmed from it holds every routed expert when they fit the slots (no misses)."""
    cache = _fake_cache([], stage="tail", tail_cq=None, layers=(3, 7), slots=2)
    cache.observe(3, np.array([[5, 300, 5], [1, 300, 300]]))
    cache.observe(7, np.array([2]))
    ranks = cache.forced_ranks()
    assert ranks[3][:3] == [300, 5, 1] and ranks[7][0] == 2
    assert all(sorted(r) == list(range(512)) for r in ranks.values())
    assert cache.forced_fit() == {3: 3, 7: 1}
    frozen = EC.ExpertCachePolicy((3, 7), 4, 1, budget=1.0, mode="frozen", warm={l: [r] for l, r in ranks.items()})
    for l, used in ((3, (5, 300, 1)), (7, (2,))):
        assert all(e in frozen.layers[l].slot_of for e in used)


def test_probe_counts_routed_experts_for_the_forced_dump():
    """S3 job 1: a probe run with count_routed() counts each serviced cut's routed experts (not inside suspend()) and
    dumps the manager's forced rank form: routed first (count desc, id), then the warm order; forced_fit: how many."""
    from models.demos.blackhole.nc95.tt import cache_path as CP
    from models.demos.blackhole.nc95.tt import segments as SG
    from models.demos.blackhole.nc95.tt.fused import moe_route

    cfg = EC.config_from_env({"NC95_EXPERT_CACHE": "on", "NC95_EXPERT_CACHE_PROBE": "1"})
    path = CP.CachePath.__new__(CP.CachePath)
    path.config, path.manager, path.observing, path.k, path.latent, path.tp = cfg, None, True, 10, 768, 2
    path.policy = EC.policy_from_config(cfg)
    path.order = path.policy.order
    path.count_routed()
    o = path.order[0]
    ids = torch.tensor([[5, 300, 5, 7, 8, 9, 10, 11, 12, 13]], dtype=torch.int32)
    words = torch.zeros(moe_route.record_words(1, 10, 768), dtype=torch.int32)
    words[:10] = ids.reshape(-1)
    rp = SG.SegmentReplayer(object())
    assert path.compute(SimpleNamespace(layer=o, rows=1), words, rp) is None
    with path.suspend():
        path.compute(SimpleNamespace(layer=o, rows=1), words, rp)
    assert int(path.used[o][5]) == 2 and int(path.used[o][300]) == 1 and int(path.used[o].sum()) == 10
    rank = path.forced_ranks()[o]
    assert rank[:3] == [5, 7, 8] and set(rank[:9]) == set(ids.reshape(-1).tolist()) and sorted(rank) == list(range(512))
    assert path.forced_fit()[o] == 9


# ---------------------------------------------------------------- cut host work (q38fn D43 / D13 / W32 ports)


def _host_build(layout):
    """host_lat's image builder for tp = 1 (no mapper): ttnn.from_torch on the host, as _Rows._build."""
    return lambda img: ttnn.from_torch(img, dtype=ttnn.float32, layout=layout)


@pytest.mark.parametrize("T", [1, 3, 8, 9, 12, 16])
def test_staged_lat_rewrites_the_image_bitwise_like_from_torch(T):
    """StagedLat (rows form T <= 12: row-major; else fp32 TILE): the in-place image of a sum equals ttnn.from_torch's
    image of [routed] byte for byte, cut after cut (the padding stays zero); checked at construction (ok)."""
    from models.demos.blackhole.nc95.tt import cache_path as CP

    rows = T <= 12  # rows_form: experts_idx.MAX_ROWS (N54 S3b)
    build = _host_build(ttnn.ROW_MAJOR_LAYOUT if rows else ttnn.TILE_LAYOUT)
    st = CP.StagedLat(build, 1, T, 768, rows)
    assert st.ok
    g = torch.Generator().manual_seed(T)
    for _ in range(3):
        r = torch.randn(T, 768, generator=g) * 3
        st.write(r)
        ref = build(r.reshape(1, 1, T, 768))
        assert all(torch.equal(a, b) for (_, a), (_, b) in zip(CP._shards(st.image), CP._shards(ref)))


class _FakeHost:
    """A two-card host tensor: shards = numpy float32 arrays (dlpack), coordinate (0, c)."""

    def __init__(self, shards):
        self.shards = shards

    def host_buffer(self):
        host = self

        class HB:
            def shape(self):
                return _Shape([1, len(host.shards)])

            def get_shard(self, coord):
                return host.shards[coord[1]]

        return HB()


class _Shape(list):
    def dims(self):
        return len(self)


@pytest.mark.parametrize("gathered", [False, True])
def test_staged_lat_finds_part_zero_on_every_card_that_holds_it(gathered):
    """Two cards: sharded (card 0 holds part 0, card 1 zeros) or gathered-replicated (every card holds [tp, 1, T, L]
    with the sum in part 0): the in-place writes go to exactly those shards' part 0."""
    from models.demos.blackhole.nc95.tt import cache_path as CP

    T = 3

    def build(img):
        a = img.numpy().astype(np.float32)
        return _FakeHost([a.copy() for _ in range(2)] if gathered else [a[d : d + 1].copy() for d in range(2)])

    st = CP.StagedLat(build, 2, T, 768, True)
    assert st.ok and len(st._dst) == (2 if gathered else 1)
    r = torch.randn(T, 768)
    st.write(r)
    img = torch.zeros(2, 1, T, 768)
    img[0, 0] = r
    ref = build(img)
    assert all(np.array_equal(a, b) for a, b in zip(st.image.shards, ref.shards))


def test_staged_lat_refuses_a_layout_it_does_not_model():
    """A builder whose bytes the views do not reproduce (here: part 0 stored transposed): ok False (the cut keeps the
    per-cut image)."""
    from models.demos.blackhole.nc95.tt import cache_path as CP

    def build(img):
        return _FakeHost([img[0].transpose(-1, -2).contiguous().numpy().astype(np.float32)])

    assert not CP.StagedLat(build, 1, 3, 768, True).ok


def test_cut_host_parts_from_env():
    from models.demos.blackhole.nc95.tt import cache_path as CP

    assert CP.cut_host_from_env({}) == frozenset(CP.CUT_HOST_PARTS) == CP.cut_host_from_env({CP.CUT_HOST_ENV: "new"})
    assert CP.cut_host_from_env({CP.CUT_HOST_ENV: "old"}) == frozenset() == CP.cut_host_from_env({CP.CUT_HOST_ENV: "0"})
    assert CP.cut_host_from_env({CP.CUT_HOST_ENV: "defer, image"}) == {"defer", "image"}
    with pytest.raises(ValueError, match="unknown"):
        CP.cut_host_from_env({CP.CUT_HOST_ENV: "defer,fast"})


def test_mask_arrays_give_the_set_lookups_misses_as_the_masks_change(fake_events):
    """mask_arrays: misses from the per-layer bool array equal the set lookup's on every pass while the LRU switches
    the masks (``_set_mask`` keeps the array equal to the mask)."""
    layers = (3, 7)
    data = _traffic(40, layers, 5, seed=5)
    log = []
    cache = _fake_cache(log, stage="tail", tail_cq=1)
    checked = 0
    for arr in data["ids"]:
        cache.boundary()
        for l in layers:
            cache.mask_arrays = False
            old = cache.misses(l, arr[l])
            cache.mask_arrays = True
            new = cache.misses(l, arr[l])
            assert new.dtype == bool and np.array_equal(old, new)
            checked += int(old.sum())
            cache.observe(l, arr[l])
            cache.routed_done(l)
        cache.pass_tail()
    assert checked > 100 and any(e[0] == "copy" for e in log)


def test_used_counts_only_when_asked():
    """count_used False (the default since the cut host work): observe feeds the policy but not the dump counts;
    CachePath.count_routed turns them on (the manager's forced dump)."""
    from models.demos.blackhole.nc95.tt import cache_path as CP

    cache = _fake_cache([], stage="tail", tail_cq=None)
    cache.count_used = False
    cache.observe(3, np.array([[5, 300]]))
    assert int(cache.used[3].sum()) == 0 and 3 in cache._observed
    path = CP.CachePath.__new__(CP.CachePath)
    path.manager, path._counting = cache, False
    path.set_cut_host(CP.CUT_HOST_PARTS)
    assert not cache.count_used and cache.mask_arrays
    path.count_routed()
    cache.observe(3, np.array([[5, 300]]))
    assert int(cache.used[3].sum()) == 2
    path.set_cut_host(CP.CUT_HOST_PARTS)  # an arm switch keeps a dump's counts on
    assert cache.count_used
    path._counting = False
    path.set_cut_host(())  # the old order counts always
    assert cache.count_used and not cache.mask_arrays


class _SumCpu:
    """A deterministic stand-in for the CPU MoE: sum_j miss * w * (lat + id) per row, into ``out`` when given; runs
    ``during`` (the warm write) like the idle caller."""

    def __init__(self, log):
        self.log = log

    def routed(self, layer, lat, ids, ws, miss=None, out=None, during=None):
        self.log.append(("cpu", layer, ids.numpy().tobytes(), miss.numpy().tobytes()))
        w = (ws * miss.float()).double()
        r = (lat.double()[:, :, None] * w[:, None, :]).sum(-1) + (w * ids.double()).sum(-1, keepdim=True)
        r = r.float()
        if during is not None:
            during()
        if out is None:
            return r
        out.copy_(r)
        return out


def _record(ids, ws, lat):
    from models.demos.blackhole.nc95.tt.fused import moe_route

    T = ids.shape[0]
    w = torch.zeros(moe_route.record_words(T, 10, 768), dtype=torch.int32)
    w[: T * 10] = torch.as_tensor(ids, dtype=torch.int32).reshape(-1)
    w[T * 10 : 2 * T * 10] = ws.reshape(-1).view(torch.int32)
    w[2 * T * 10 : 2 * T * 10 + T * 384] = lat.reshape(-1).view(torch.int32)
    return w


def _cut_host_run(parts, stage, data, layers, T, monkeypatch):
    """Replays ``data``'s passes (one segmented trace: a segment, then an expert cut per cached layer) through a
    CachePath with the manager (_fake_cache), the CPU stand-in and real StagedLat images, cut-host ``parts``. Returns
    the manager's log without the enqueues, the CPU calls, each write's image bytes, the policy's summary."""
    from models.demos.blackhole.nc95.tt import cache_path as CP
    from models.demos.blackhole.nc95.tt import segments as SG

    log, writes, cpu_log, order = [], [], [], []
    cache = _fake_cache(log, stage=stage, tail_cq=1, layers=layers)
    path = CP.CachePath.__new__(CP.CachePath)
    path.recorder = SG.SegmentRecorder(object())
    rp = path.replayer = SG.SegmentReplayer(object())
    rp._enqueue = lambda tid: (log.append(("enq", tid)), order.append(("enq", tid)))
    path.eager_cuts, path._last, path._eager_open, path.observing = 0, max(layers), False, True
    path.k, path.latent, path.config = 10, 768, EC.ExpertCacheConfig()
    path.manager, path.cpu, path._counting = cache, _SumCpu(cpu_log), False
    path.cpu_calls = path.cpu_pairs = path.cpu_ns = path.part_cuts = 0
    path.part_ns = dict.fromkeys(("pre", "kernel", "post", "image", "write"), 0)
    rows = T <= 12  # rows_form: experts_idx.MAX_ROWS (N54 S3b)
    build = _host_build(ttnn.ROW_MAJOR_LAYOUT if rows else ttnn.TILE_LAYOUT)

    def image(r):
        img = torch.zeros(1, 1, T, 768)
        if r is not None:
            img[0, 0] = r
        return build(img)

    b = SimpleNamespace(out=torch.empty(T, 768), staged=CP.StagedLat(build, 1, T, 768, rows), zero_image=image(None),
                        image=image, host_lat="host_lat")
    assert b.staged.ok
    path.rows = {T: b}
    path.set_cut_host(parts)
    rp.pass_hooks.append(path._replay_boundary)
    obs = cache.observe
    cache.observe = lambda l, ids: (order.append(("observe", l)), obs(l, ids))

    def copy(img, target, cq_id=None, blocking=True):
        assert target == "host_lat"
        writes.append(b"".join(bytes(a.numpy()) for _, a in CP._shards(img)))

    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    g = torch.Generator().manual_seed(1)
    records = []
    for arr in data["ids"]:
        records.append({l: _record(arr[l], torch.rand(T, 10, generator=g),
                                   torch.randn(T, 768, generator=g).to(torch.bfloat16)) for l in layers})
    current = {}
    path.read = lambda cut, cq: current[cut.layer]
    cuts = [SG.SegmentCut(SG.EXPERT, f"l{l}", layer=l, rows=T, port=path) for l in layers]
    trace = SimpleNamespace(trace_ids=list(range(len(layers) + 1)), cuts=cuts, label="t", released=False, cq_id=0,
                            expert_cuts=cuts)
    for rec in records:
        current.update(rec)
        assert rp.run(trace) == len(layers) + 1 and not rp._deferred
    return [e for e in log if e[0] != "enq"], cpu_log, writes, cache.policy.layer_summary(), order, path


@pytest.mark.parametrize("stage", ["tail", "early"])
@pytest.mark.parametrize("T", [3, 9, 12, 16])
def test_cut_host_new_order_is_bitwise_the_old(fake_events, monkeypatch, stage, T):
    """Every cut-host part on vs none (the S4 order): the same CPU calls (ids, miss masks), the same host_lat image
    bytes per cut (warm writes aside: the new order also writes the stale image while the CPU computes), the same
    manager decisions (stages, writes, copies, tables, masks) in the same order, the same policy totals. The deferred
    observation of a cut runs after the next segment's enqueue and before the next cut's read."""
    layers = (3, 7)
    data = _traffic(30, layers, T, seed=7)
    old = _cut_host_run((), stage, data, layers, T, monkeypatch)
    new = _cut_host_run(("defer", "used", "mask", "image", "nbwrite"), stage, data, layers, T, monkeypatch)
    assert old[0] == new[0] and old[1] == new[1] and old[2] == new[2] and old[3] == new[3]
    assert len(old[1]) > 10 and any(e[0] == "copy" for e in old[0])
    # order: old observes before the cut's CPU sum (no enqueue in between); new after the next segment's enqueue
    o, n = old[4], new[4]
    assert o[:3] == [("enq", 0), ("observe", 3), ("enq", 1)] and n[:3] == [("enq", 0), ("enq", 1), ("observe", 3)]
    from models.demos.blackhole.nc95.tt import cache_path as CP

    warm = _cut_host_run(CP.CUT_HOST_PARTS, stage, data, layers, T, monkeypatch)
    assert warm[0] == old[0] and warm[1] == old[1] and warm[3] == old[3]
    # one extra (warm) write per CPU-summed cut; the old writes are the warm run's writes with those taken out
    assert len(warm[2]) == len(old[2]) + len(old[1]) and _without_warm(warm[2], old[2]) == old[2]
    parts = warm[5].cut_parts()
    assert parts["cuts"] == 30 * len(layers) and parts["deferred"] >= 0 and all(v >= 0 for v in parts.values())


def _without_warm(writes, old):
    """the warm run's writes matched in order against the old run's (a warm write in between is skipped)"""
    out, i = [], 0
    for want in old:
        while writes[i] != want:
            i += 1  # a warm write (the stale image)
        out.append(writes[i])
        i += 1
    return out


# ---------------------------------------------------------------- the switch behind the pass's last segment


class _Card:
    """Two command queues and what they change: queued ops run in any order that the queues and the events allow. The
    staging positions (``places``), the slots and the table are what a pass or a prompt on queue 0 finds when its op runs."""

    def __init__(self, seed, log):
        self.rng, self.log = np.random.default_rng(seed), log
        self.queues, self.done, self.n = ([], []), set(), 0
        self.host, self.places, self.slots, self.table = {}, {}, {}, None

    def put(self, cq, op):
        self.queues[cq].append(op)

    def record(self, mesh, cq_id=0):
        self.n += 1
        n = self.n
        self.put(cq_id, lambda: self.done.add(n) or True)
        self.log.append(("record", cq_id, n))
        return n

    def wait(self, cq_id, n):
        self.put(cq_id, lambda: n in self.done)
        self.log.append(("wait", cq_id, n))

    def run(self, until=None):
        """ops until both queues are empty, or until ``until`` is done"""
        while any(self.queues) and (until is None or until not in self.done):
            ready = [q for q in self.queues if q]
            q = ready[self.rng.integers(len(ready))] if self.rng.random() < 0.7 else ready[0]
            if q[0]() is False:  # a wait whose event is not there yet
                other = [r for r in ready if r is not q]
                assert other, "deadlock"
                q = other[0]
                if q[0]() is False:
                    raise AssertionError("deadlock")
            q.pop(0)


class _CardStager:
    """The stager's queue work on a _Card: host twins copied at the enqueue (tt-metal's copy path)"""

    def __init__(self, card, room):
        self.card, self.room, self.log = card, room, card.log

    def stage(self, items):
        self.log.append(("stage", tuple(items)))
        self.card.host = {j: (l, e) for j, (l, e, _) in enumerate(items)}
        return [(j, l, s) for j, (l, _, s) in enumerate(items)]

    def write(self, count, cq_id=0):
        c, now = self.card, {j: self.card.host[j] for j in range(count)}
        self.log.append(("write", count, cq_id))
        c.put(cq_id, lambda: c.places.update(now))

    def copy(self, slots, pairs):
        c = self.card
        self.log.append(("copy", tuple(pairs)))
        c.put(0, lambda: c.slots.update({(l, s): c.places[j] for j, l, s in pairs}))


def _card_run(monkeypatch, *, switch, mode="lru", room=24, seed=0, passes=60, prompt_at=(), eager_at=(), layers=(3, 7)):
    """Passes as the replayer drives them, on a _Card that lags behind the host. Every pass and every prompt between two
    steps finds, in its place in queue 0, a table whose slots hold the experts that the table names, and the table that the
    host's masks of that pass stand for. ``eager_at``: passes whose tail may not switch. Returns the log, the contents per
    pass and the manager."""
    log = []
    card = _Card(seed, log)
    monkeypatch.setattr(ttnn, "record_event", card.record)
    monkeypatch.setattr(ttnn, "wait_for_event", card.wait)
    cache = _fake_cache(log, stage="tail", tail_cq=1, mode=mode, layers=layers, budget=5.25)  # 10 or 11 admissions
    cache.stager = _CardStager(card, room)
    card.table = cache._table_np.copy()
    card.slots = {(l, s): (l, e) for l in layers for e, s in cache.policy.layers[l].slot_of.items()}

    def write_table():
        t = cache._table_np.copy()
        log.append(("table", t.tobytes()))
        card.put(0, lambda: setattr(card, "table", t))

    cache._write_table = write_table
    cache.before_switch = lambda: log.append(("mark", card.record(None)))
    seen, cache.stats_batches = [], []

    def reads(what):
        """an op of queue 0 that reads the table and the slots; the host's masks are those of its enqueue"""
        masks = {l: set(cache._masks[l]) for l in layers}

        def op():
            for l in layers:
                row = card.table[0, cache.row[l]]
                assert {int(e) for e in np.flatnonzero(row != EC.NOT_CACHED)} == masks[l], (what, l)
                for e in masks[l]:
                    assert card.slots[(l, int(row[e]))] == (l, e), (what, l, e)
            seen.append((what, card.table.tobytes()))

        card.put(0, op)

    data = _traffic(passes, layers, 5, seed=11)
    for k, arr in enumerate(data["ids"]):
        if k in prompt_at:
            log.append(("prompt",))
            cache.note_prompt()
            reads("prompt")
        log.append(("boundary", k))
        cache.boundary()
        log.append(("pass", k))
        reads(k)
        for l in layers:
            want = np.array([[e not in cache._masks[l] for e in r] for r in arr[l]])
            assert np.array_equal(cache.misses(l, arr[l]), want)
            cache.observe(l, arr[l])
            cache.routed_done(l)
        log.append(("tail", k))
        cache.pass_tail(switch=switch and k not in eager_at)
        cache.stats_batches.append(len(cache._plan.batches))
        assert np.array_equal(cache._table_np, cache.policy.table()) or not cache._plan.switched
        marks = [e[1] for e in log if e[0] == "mark"]
        if cache._plan.switched:
            card.run(until=marks[-1])  # the result is read: the copies may still be queued
        else:
            card.run()
    cache.boundary()
    card.run()
    return log, seen, cache


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("mode", ["lru", "reset"])
@pytest.mark.parametrize("room", [24, 10])
def test_the_tail_switches_to_the_same_contents_as_the_boundary(monkeypatch, mode, room, seed):
    """Copies, tables and masks are the same in the same order, and every pass runs with the same contents, whether the tail
    or the next boundary makes the switch: with prompts in between (which find the slots, the table and the masks
    of one version), resets, eager passes and passes with more than one batch (some with room 10), which the boundary keeps."""
    kw = dict(mode=mode, room=room, seed=seed, prompt_at=(20, 21, 41), eager_at=(10, 11, 30))
    old, old_seen, a = _card_run(monkeypatch, switch=False, **kw)
    new, new_seen, b = _card_run(monkeypatch, switch=True, **kw)
    ops = lambda log: [e for e in log if e[0] in ("stage", "copy", "table", "mask")]  # noqa: E731
    if mode == "lru":  # (a reset overtakes the switch of the pass before it, which the tail has made already)
        assert ops(new) == ops(old)
    assert [x for x in new_seen if x[0] != "prompt"] == [x for x in old_seen if x[0] != "prompt"]
    several = sum(a.stats_batches[k] > 1 for k in range(60))
    assert a.tail_switches == 0 and b.tail_switches > (30 if room == 24 else 15) and (several == 0 if room == 24 else several > 5)
    assert a.policy.layer_summary() == b.policy.layer_summary() and a.policy.table().tobytes() == b.policy.table().tobytes()
    assert mode == "reset" or a.policy.passes_with_uploads == b.policy.passes_with_uploads


def test_a_switched_pass_leaves_the_boundary_nothing_on_the_queues(monkeypatch):
    """Order of a tail that switches: staging written and marked on queue 1; the end of the pass marked on queue 0 before
    everything else there; queue 0 waits for the staging, copies, marks the places free, writes the table; the masks.
    The next boundary enqueues nothing. A tail that leaves the switch marks no end of the pass."""
    log, _, cache = _card_run(monkeypatch, switch=True, eager_at=(12, 13, 14, 15), passes=40)
    parts, name = {}, None
    for e in log:
        if e[0] in ("boundary", "pass", "tail"):
            name = e
            parts[name] = []
        else:
            parts[name].append(e)
    tails = [k for k in range(40) if any(e[0] == "mark" for e in parts[("tail", k)])]
    assert len(tails) == cache.tail_switches > 15 and not set(tails) & {12, 13, 14, 15}
    for k in tails:
        kinds = [e[:2] if e[0] in ("record", "wait") else e[:1] for e in parts[("tail", k)]]
        assert [x for x in kinds if x != ("mask",)] == [("stage",)] + ([("wait", 1)] if ("wait", 1) in kinds else []) + [
            ("write",), ("record", 1), ("record", 0), ("mark",), ("wait", 0), ("copy",), ("record", 0), ("table",)]
        assert kinds[-1] == ("mask",)
        if k + 1 < 40:
            assert parts[("boundary", k + 1)] == []
    assert any(e[0] == "copy" for k in (13, 14, 15, 16) for e in parts[("boundary", k)])


@pytest.mark.parametrize("stage,tail_cq", [("early", 1), ("boundary", None), ("tail", None)])
def test_other_stages_and_one_queue_switch_at_the_boundary(fake_events, stage, tail_cq):
    layers, log = (3, 7), []
    cache = _fake_cache(log, stage=stage, tail_cq=tail_cq)
    for arr in _traffic(20, layers, 5, seed=3)["ids"]:
        log.append(("boundary",))
        cache.boundary()
        for l in layers:
            cache.observe(l, arr[l])
            cache.routed_done(l)
        log.append(("tail",))
        cache.pass_tail(switch=True)
    where = None
    for e in log:
        where = e[0] if e[0] in ("boundary", "tail") else where
        assert e[0] not in ("copy", "table", "mask") or where == "boundary"
    assert cache.tail_switches == 0 and any(e[0] == "copy" for e in log)


def test_a_switch_that_fails_is_made_again_at_the_boundary(monkeypatch):
    """A table write that raises in the tail (the step fails): the boundary repeats the copies from the same places, then the
    table and the masks."""
    layers, log = (3, 7), []
    card = _Card(0, log)
    monkeypatch.setattr(ttnn, "record_event", card.record)
    monkeypatch.setattr(ttnn, "wait_for_event", card.wait)
    cache = _fake_cache(log, stage="tail", tail_cq=1)
    write = cache._write_table

    def fail():
        raise RuntimeError("write")

    for arr in _traffic(20, layers, 5, seed=3)["ids"]:
        cache.boundary()
        for l in layers:
            cache.observe(l, arr[l])
            cache.routed_done(l)
        cache._write_table = fail
        try:
            cache.pass_tail(switch=True)
        except RuntimeError:
            break
        finally:
            cache._write_table = write
    copies = [e for e in log if e[0] == "copy"]
    assert not cache._plan.switched and copies and cache.tail_switches == 0
    cache.boundary()
    assert [e for e in log if e[0] == "copy"][len(copies):] == copies[-1:] and log[-1][0] == "mask"
    assert np.array_equal(cache._table_np, cache.policy.table())
    assert all(cache._masks[l] == frozenset(cache.policy.cached(l)) for l in layers)


def test_assert_mode_checks_the_pass_before_the_switch_and_the_new_contents_after_it(monkeypatch, fake_events):
    """The device's table is compared twice per switched pass: in the tail before the switch, for the layers of the pass and
    against the masks that it ran with, and at the next boundary for the layers that changed. A table that differs fails."""
    layers, log = (3, 7), []
    cache = _fake_cache(log, stage="tail", tail_cq=1)
    cache.config = EC.ExpertCacheConfig(slots=8, window=0, budget_mb=6 * EC.expert_mb(4), assert_mode=True)
    cache.assert_checks = cache.upload_checks = 0
    cache._check_uploads = lambda chunk: log.append(("uploads",))
    cache.path = SimpleNamespace(table=[cache._table_np.copy() for _ in range(2)])
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda t: t)
    monkeypatch.setattr(ttnn, "to_torch", lambda t: log.append(("read table",)) or torch.from_numpy(t.astype(np.int32)))

    def write():
        log.append(("table",))
        cache.path.table[:] = [cache._table_np.copy() for _ in range(2)]

    cache._write_table = write
    data = _traffic(20, layers, 5, seed=3)["ids"]
    for arr in data:
        cache.boundary()
        assert not cache._pass_rows
        for l in layers:
            cache.observe(l, arr[l])
            cache.routed_done(l)
        del log[:]
        checks = cache.assert_checks
        cache.pass_tail(switch=True)
        kinds = [e[0] for e in log]
        if "copy" in kinds:
            assert cache.assert_checks == checks + 2 and kinds.count("read table") == 2 and "uploads" in kinds
            assert max(i for i, k in enumerate(kinds) if k == "read table") < kinds.index("copy")
            before = cache.assert_checks
            changed = len(cache._plan.cached)
            cache.boundary()
            assert cache.assert_checks == before + changed
    assert cache.tail_switches > 5
    cache.path.table[1][0, 0, 5] ^= 1
    cache.observe(3, data[0][3])
    with pytest.raises(RuntimeError, match="card 1's device table differs"):
        cache.boundary()


@pytest.mark.parametrize("overlap", [False, True])
def test_the_replayers_last_segment_is_what_lets_the_tail_switch(monkeypatch, overlap):
    """CachePath.compute at the last cached layer: in a replay the tail runs behind the last segment's enqueue, with
    ``switch``; behind a segment that is not the last (a pause follows) or in an eager pass without."""
    from models.demos.blackhole.nc95.tt import segments as SG
    from models.demos.blackhole.nc95.tt.fused import moe_route

    log = []
    path, mgr = _path_with_manager(monkeypatch, log)
    mgr.pass_tail = lambda switch=False: log.append(("pass_tail", switch))
    words = torch.zeros(moe_route.record_words(1, 10, 768), dtype=torch.int32)
    monkeypatch.setattr(path, "read", lambda cut, cq: words, raising=False)
    monkeypatch.setattr(path, "write", lambda cut, routed, cq: None, raising=False)
    monkeypatch.setattr(ttnn, "record_event", lambda mesh, cq_id=0: "event")
    monkeypatch.setattr(ttnn, "wait_for_event", lambda cq, e: None)
    rp = path.replayer
    rp.read_cq_id = int(overlap)
    rp._enqueue = lambda tid: log.append(("enq", tid))
    cuts = []
    for l in (7, 9):
        cuts.append(SG.SegmentCut(SG.EXPERT, f"moe {l}", layer=l, rows=1, port=path))
        if overlap:
            cuts.append(SG.SegmentCut(SG.RESUME, f"moe {l} add", layer=l, rows=1))
    trace = SG.SegmentedTrace("t", trace_ids=list(range(len(cuts) + 1)), cuts=cuts)
    assert rp.run(trace) == trace.segments
    assert log[-2:] == [("routed_done", 9), ("pass_tail", True)] or log[-2:] == [("enq", len(cuts)), ("pass_tail", True)]
    assert log.index(("pass_tail", True)) > log.index(("enq", len(cuts))) and not rp.at_end
    del log[:]
    trace = SG.SegmentedTrace("t", trace_ids=list(range(len(cuts) + 2)), cuts=cuts + [SG.SegmentCut(SG.PAUSE, "p")])
    assert rp.run(trace) == len(cuts) + 1
    assert log[-1] == ("pass_tail", False)
    del log[:]
    path.cut(SimpleNamespace(cache_layer=9, cache_row=0), 1)
    assert log[-1] == ("pass_tail", False)


def test_table_write_does_not_block_and_keeps_to_the_copy_path(monkeypatch):
    """The table write passes blocking=False and refuses a table above tt-metal's copy-path bound (a pinned write would
    read the reused twin later)."""
    calls = []
    cache = CM.CacheManager.__new__(CM.CacheManager)
    cache.tp = 2
    cache._table_np = np.arange(14 * 512).reshape(1, 14, 512)
    cache._table_views = [np.zeros(14 * 512, np.uint16) for _ in range(2)]
    cache._table_host = "host"
    cache.path = SimpleNamespace(table="dev")
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor",
                        lambda h, d, cq_id=0, blocking=True: calls.append((h, d, cq_id, blocking)))
    cache._write_table()
    assert calls == [("host", "dev", 0, False)]
    assert all(np.array_equal(v, np.arange(14 * 512)) for v in cache._table_views)  # every card has the table
    monkeypatch.setattr(CM, "PIN_WRITE_THRESHOLD", 1024)
    with pytest.raises(AssertionError):
        cache._write_table()
    assert CM.PIN_WRITE_THRESHOLD == 1024 and 32 * 1024 * 1024 >= 2 * 28 * 512 * 2


@pytest.mark.parametrize("resident", [True, False])
def test_serving_open_warm_and_record_at_open_are_not_traffic(monkeypatch, resident):
    """N38 + N52 join: open_serving's decode warm and N52's record at open (record_resident, real start + step calls)
    run inside the cache's suspend(): an eager cached pass there must run no boundary (no slot upload) and observe
    nothing. The fakes drive a real CachePath eager pass (remap + cut at cached layers 6, 7, 9) from inside the warm
    and the record; any boundary / observation logged during them fails the test. Outside them the same pass does
    run the boundary (the check is live)."""
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt import runtime as RT
    from models.demos.blackhole.nc95.tt.fused import moe_route

    log = []
    path, _ = _path_with_manager(monkeypatch, log)
    monkeypatch.setattr(path, "read", lambda cut, cq: torch.zeros(moe_route.record_words(1, 10, 768), dtype=torch.int32),
                        raising=False)
    monkeypatch.setattr(path, "write", lambda cut, routed, cq: None, raising=False)
    path.table = "table"

    def eager_pass(tag):
        log.append(("pass", tag))
        for o in (6, 7, 9):
            moe = SimpleNamespace(cache_layer=o, cache_row=o - 6)
            path.remap(moe, 1, "lat")
            path.cut(moe, 1)

    calls = []
    mesh = SimpleNamespace(set_program_cache_misses_allowed=lambda v: calls.append(("misses", v)))
    m = SimpleNamespace(cache_path=path, mesh=mesh, max_ctx=4096, lanes=1, serve_seg=None, serving=None,
                        release_traces=lambda force=False: None, row_mask=lambda F, x: None, samp_host=lambda: None,
                        make_constants=lambda: {}, reset_state=lambda st: None, masks=SimpleNamespace(clear=lambda: None),
                        prefill_seg=lambda: 64)
    monkeypatch.setattr(SV, "serve_forms", lambda m, seg: [64])
    monkeypatch.setattr(SV, "snap", lambda mesh: {"entries": 0, "dram_bytes": 0, "l1_small_bytes": 0})
    monkeypatch.setattr(SV, "warm_prefill", lambda m, st, seg, info: None)
    monkeypatch.setattr(SV, "warm_decoder", lambda m, d, sampled: eager_pass("warm"))
    monkeypatch.setattr(SV, "warm_masks", lambda m, flat: 0)
    monkeypatch.setattr(SV, "record_resident", lambda m, decs: eager_pass("record") or {})
    monkeypatch.setattr(SV, "prefill_margin", lambda m, seg, info, rel: None)
    monkeypatch.setattr(SV, "ring_record", lambda mesh: {})
    monkeypatch.setattr(RT, "dram_view", lambda mesh: {"free_gb": 1.0, "largest_free_gb": 1.0, "allocated_gb": 0.0})
    monkeypatch.setattr(RS, "RESIDENT", resident)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (0.0, 192.0))
    monkeypatch.setattr(RS, "table_offset", lambda mesh: 0)
    monkeypatch.setattr(RS, "snapshot", lambda mesh: {})
    monkeypatch.setattr(RS, "state", lambda m: SimpleNamespace(ref=None))
    SV.open_serving(m, [{}], [SimpleNamespace()], seg=64, forbid=True)
    passes = [e for e in log if e[0] == "pass"]
    assert passes == [("pass", "warm")] + ([("pass", "record")] if resident else [])
    assert not any(e[0] in ("boundary", "observe", "routed_done") for e in log), log
    assert path.observing  # suspend ended
    log.clear()
    eager_pass("traffic")
    assert ("boundary",) in log  # outside the open the same pass is traffic


# N52's freed-block rule (residency.section): an entry block gone at a section's exit releases every trace unless the
# backend named it freeable (NC95DeviceBackend._freeable: h_last, the embedding table). The N38 persistent buffers,
# all made at the open and freed only at close, so none is ever freed or made again in a section (prefill, release):
#   CachePath.table (slot table), CachePath.rows[T] (_Rows: record + host_lat per decode row count),
#   CacheManager.slots (the K slots per cached layer, fill_slots), CacheManager.stager.positions (ExpertStager staging
#   twins) + its SlotCopier, Streamer.buffers (the two full-layer bank buffers of the streamed prefill).
_N38_DEVICE_ALLOC = ("deallocate", "allocate_tensor_on_device", "bank_buffer", "banked_twin", "to_device", "SlotCopier",
                     "fill_slots", "ExpertStager", "Streamer", "_upload_table", "_Rows", "CacheManager", "StagedLat")
_N38_OPEN_CLOSE = {  # (module, qualified function): the only places allowed to make / free those buffers
    ("tt/stream.py", "Streamer.__init__"), ("tt/stream.py", "Streamer.close"),
    ("tt/cache_manager.py", "ExpertStager.__init__"), ("tt/cache_manager.py", "ExpertStager.close"),
    ("tt/cache_manager.py", "fill_slots"), ("tt/cache_manager.py", "CacheManager.__init__"),
    ("tt/cache_manager.py", "CacheManager.close"),
    ("tt/cache_path.py", "CachePath.__init__"), ("tt/cache_path.py", "CachePath.close"),
    ("tt/cache_path.py", "CachePath._upload_table"), ("tt/cache_path.py", "_Rows.__init__"),  # called from __init__ only
    ("tt/fused/xcache/__init__.py", "banked_twin"), ("tt/fused/xcache/__init__.py", "BankedTwin.deallocate"),
    ("tt/fused/xcache/__init__.py", "SlotCopier.__init__"), ("tt/fused/xcache/__init__.py", "SlotCopier.close"),
}


def _calls_by_function(rel):
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / rel).read_text()
    out = {}

    def visit(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                visit(ch, f"{ch.name}.")
            elif isinstance(ch, ast.FunctionDef):
                names = set()
                for n in ast.walk(ch):
                    if isinstance(n, ast.Call):
                        f = n.func
                        nm = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
                        if nm == "from_torch" and any(k.arg == "device" for k in n.keywords):
                            nm = "to_device"  # a device tensor made from host data
                        if nm:
                            names.add(nm)
                out[prefix + ch.name] = names
            else:
                visit(ch, prefix)

    visit(ast.parse(src), "")
    return out


def test_n38_persistent_buffers_are_made_and_freed_only_at_open_and_close():
    """The freed-block rule's precondition for N38 (list above): every function of the cache / stream modules that
    makes or frees a device buffer is an open or close function, and the helpers that make them are called only from
    those (so no streamed prefill pass, boundary, slot copy, staging write or cut makes or frees one in a section)."""
    bad = []
    for rel in ("tt/stream.py", "tt/cache_manager.py", "tt/cache_path.py", "tt/fused/xcache/__init__.py"):
        for fn, names in _calls_by_function(rel).items():
            hit = names & set(_N38_DEVICE_ALLOC)
            if hit and (rel, fn) not in _N38_OPEN_CLOSE:
                bad.append((rel, fn, sorted(hit)))
    assert bad == [], bad


@pytest.mark.parametrize("lanes", [5, 8])
def test_more_than_four_streams_are_refused_at_open_with_the_reason(lanes):
    """The cache supports 1-4 lanes (4 x 3 verify rows = 12 = experts_idx.MAX_ROWS): a wider launch fails at the
    cache path's construction (the open) naming the lane count, never later inside a reply."""
    from models.demos.blackhole.nc95.tt import cache_path as CP

    m = SimpleNamespace(mesh=None, tp=2, lanes=lanes, d=SimpleNamespace(blocks=()), layers={})
    with pytest.raises(ValueError, match=f"not supported with {lanes} lanes"):
        CP.CachePath.__init__(CP.CachePath.__new__(CP.CachePath), m, EC.ExpertCacheConfig(slots=128))
