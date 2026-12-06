# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The layer-major streamed prefill (``ttnn/streamed_prefill.py``) and its double-buffered expert streamer
(``bf4.Qwen38BF4PrefillStreamer``) without a device: the plan, the layer-major order against a pass-major run of the
same fake layers, one upload per offloaded layer per group, the command-queue events that fence the two slot sets, and
the hand-off.  The fake layer's output depends on its input and on how many passes its own state has taken, so any
reordering that a layer could observe changes the result."""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from enum import Enum
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_prefill_driver as driver_module
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4 as bf4_module
from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as streamed_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, LONG_CHUNK_ROWS
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

LAYERS = 48
QSA_LAYERS = frozenset(range(3, LAYERS, 4))


class _Namespace(str, Enum):
    BACKBONE = "backbone"


class FakeTTNN:
    """The ttnn calls of the streamer and the streamed prefill, logged in order."""

    DRAM_MEMORY_CONFIG = "dram"
    ROW_MAJOR_LAYOUT = "rm"
    TILE_LAYOUT = "tile"
    uint32 = "u32"
    float32 = "f32"
    TILE_SIZE = 32
    BufferType = SimpleNamespace(DRAM="dram")

    def __init__(self, free_bytes: int = 1 << 40) -> None:
        self.log: list[tuple] = []
        self.events = itertools.count()
        self.tensors = itertools.count()
        self.free_bytes = free_bytes

    def record_event(self, mesh, cq_id):
        event = ("event", next(self.events), cq_id)
        self.log.append(("record", event))
        return event

    def wait_for_event(self, cq_id, event):
        self.log.append(("wait", cq_id, event))

    def copy_host_to_device_tensor(self, host, device, cq_id=0):
        self.log.append(("copy", host, device, cq_id))

    def synchronize_device(self, mesh):
        self.log.append(("sync",))

    def deallocate(self, tensor):
        self.log.append(("free", tensor))

    def from_torch(self, *args, **kwargs):
        return ("tensor", next(self.tensors))

    def to_device(self, host, mesh, memory_config=None):
        return ("device", host)

    def get_memory_view(self, mesh, kind):
        return SimpleNamespace(num_banks=8, total_bytes_free_per_bank=self.free_bytes // 8)


class FakeResident:
    def __init__(self, keys) -> None:
        self.resident_layers = tuple(keys)
        self.entered: list[tuple[str, int]] = []

    @contextmanager
    def layer(self, layer_index, *, namespace="backbone"):
        self.entered.append((namespace, layer_index))
        yield (("resident", layer_index), ("resident-w2", layer_index))


def make_streamer(monkeypatch, fake, resident_layers):
    sets = iter(range(10))

    def allocate(mesh, contract, *, experts=128):
        index = next(sets)
        return ((f"w01-set{index}",), (f"w2-set{index}",))

    def upload(cache, namespace, layer_index, slots, *, cq_id=None):
        fake.log.append(("upload", layer_index, slots[0][0], cq_id))

    monkeypatch.setattr(bf4_module, "ttnn", fake)
    monkeypatch.setattr(bf4_module, "allocate_expert_slots", allocate)
    monkeypatch.setattr(bf4_module, "upload_layer_into_slots", upload)
    monkeypatch.setattr(bf4_module, "live_ring_size", lambda mesh: 8)
    mesh = SimpleNamespace(shape=(1, 2))
    resident = FakeResident(("backbone", index) for index in resident_layers)
    return bf4_module.Qwen38BF4PrefillStreamer("cache", mesh, "contract", resident=resident), resident


class FakeLayer:
    """``forward_chunk_generic``: enters the streamer at the MoE (as layer.py does), and maps the input to
    ``(layer, input, passes this layer's state has taken)``; the state grows by one per pass."""

    def __init__(self, index: int, world) -> None:
        self.layer_index = index
        self.namespace = _Namespace.BACKBONE
        self.layer_type = Qwen38TTNNLayerType.QSA if index in QSA_LAYERS else Qwen38TTNNLayerType.GDN
        self.expert_streamer = world.default_streamer
        self.world = world

    def forward_chunk_generic(
        self, residual, generic_state, chunk_state, *, prepared_ple_rows, rope_rows, qsa_chunk, qsa_chunk_constants,
        selectors, gdn_step_anchor=False, padding=None,
    ):
        world = self.world
        assert (selectors is None) == (chunk_state.rows != CHUNK_ROWS)
        assert padding is None or (chunk_state.rows != CHUNK_ROWS and padding.real < chunk_state.rows)
        if padding is not None:  # the padded pass's real rows are part of what the layer's state took
            residual = (residual, ("real", padding.real))
        assert (prepared_ple_rows is not None) == (self.layer_index == 1)
        assert (qsa_chunk is not None) == (self.layer_index in QSA_LAYERS) or world.pass_major
        taken = len(world.states[self.layer_index])
        world.states[self.layer_index].append(residual)
        with self.expert_streamer.layer(self.layer_index, namespace="backbone") as packed:
            world.calls.append(("moe", self.layer_index, residual[-1] if isinstance(residual, tuple) else residual, packed))
        return (self.layer_index, residual, taken)


class FakeModel:
    def __init__(self, world) -> None:
        self.layers = [FakeLayer(index, world) for index in range(LAYERS)]
        self.allocated_context = 1 << 16
        self.qsa_position_constants = "qsa-constants"
        self.world = world

    def prepare_chunk_inputs(self, chunk_state, tokens, *, ple_context, positions=None):
        contexts = [ple_context]
        for token in tokens:
            contexts.append((contexts[-1][1] if contexts[-1] else 2, token))
        return SimpleNamespace(
            token_rows=("tokens", tuple(tokens)),
            embedding_rows=("ple", tuple(tokens)),
            rope_rows=(("cos", tuple(tokens)), "sin", "bcos", "bsin"),
            contexts=tuple(contexts),
        )

    def reset_chunk_state_inplace(self, state, chunk_state):
        self.world.calls.append(("reset", chunk_state.rows))

    def write_chunk_feature_rows(self, features, host):
        assert host is None

    def _embed_residual_rows_from_device_token(self, token_row, feature_rows=None):
        return ("embedded", self.world.last_token_copy())

    def finish_prefill(self, state, chunk_state, prefilled, *, rope_shift=0):
        self.world.calls.append(("finish", chunk_state.rows, prefilled))

    def _mark_poisoned(self, operation, processed, error):
        raise RuntimeError(f"poisoned in {operation}") from error


class World:
    def __init__(self, fake) -> None:
        self.fake = fake
        self.states = [[] for _ in range(LAYERS)]
        self.calls: list[tuple] = []
        self.default_streamer = FakeResident(("backbone", index) for index in range(LAYERS))
        self.pass_major = False

    def last_token_copy(self):
        copies = [entry for entry in self.fake.log if entry[0] == "copy" and entry[1][0] == "tokens"]
        return copies[-1][1][1]


def chunk_states():
    def form(rows, accepted=None):
        return SimpleNamespace(
            rows=rows,
            token_row=f"token-row-{rows}",
            feature_rows=SimpleNamespace(tensor=f"features-{rows}"),
            ple_rows=SimpleNamespace(embedding_rows=f"ple-rows-{rows}"),
            accepted=accepted,
            rows_constants=f"rows-constants-{rows}",
            qsa_chunk_constants=f"qsa-chunk-constants-{rows}",
            rope_rows=None,
            layers=tuple(SimpleNamespace(rows=rows, layer_index=index) for index in range(LAYERS)),
        )

    short = form(CHUNK_ROWS, accepted="accepted-31")
    rope_type = lambda position, *tensors: tuple(tensors)  # noqa: E731
    short.rope_rows = rope_type
    long = form(LONG_CHUNK_ROWS)
    long.rope_rows = rope_type
    slab = form(256)
    slab.rope_rows = rope_type
    return short, long, slab


@pytest.fixture
def setup(monkeypatch):
    fake = FakeTTNN()
    monkeypatch.setattr(streamed_module, "ttnn", fake)
    monkeypatch.setattr(streamed_module, "replicate_tensor_2d_mesh_mapper", lambda mesh: "replicate")
    monkeypatch.setattr(
        streamed_module.qsa_module,
        "derive_qsa_chunk_inputs",
        lambda scalar, constants, chunk, score_blocks=None, kv_valid_rows=None: SimpleNamespace(
            scalar=scalar, score_blocks=score_blocks, kv_valid_rows=kv_valid_rows, deallocate=lambda: None
        ),
    )
    selectors = itertools.count()
    monkeypatch.setattr(
        streamed_module.gdn_module,
        "build_rows_selectors",
        lambda accepted, constants: SimpleNamespace(id=next(selectors), accepted=accepted, deallocate=lambda: None),
    )
    paddings: list = []

    def build_rows_padding(mesh, real, tile_rows):
        padding = SimpleNamespace(real=real, tile_rows=tile_rows, freed=False)
        padding.deallocate = lambda: setattr(padding, "freed", True)
        paddings.append(padding)
        return padding

    monkeypatch.setattr(streamed_module.gdn_module, "build_rows_padding", build_rows_padding)
    fake.paddings = paddings
    world = World(fake)
    model = FakeModel(world)
    return fake, world, model


# --------------------------------------------------------------------------- plan


@pytest.mark.parametrize("count", (0, 31, 32, 127, 128, 160, 255, 256, 300, 600, 1000))
@pytest.mark.parametrize("forms", ("short", "long", "slab"))
@pytest.mark.parametrize("position", (0, 64))
def test_plan_is_the_chunk_drivers(count: int, forms: str, position: int) -> None:
    short, long, slab = chunk_states()
    long_state = long if forms in ("long", "slab") else None
    slab_state = slab if forms == "slab" else None
    passes = streamed_module.plan_passes(
        list(range(count)), position, chunk_state=short, long_chunk_state=long_state, slab_state=slab_state
    )
    # full 32-row chunks up to P % 128 == 0 ahead of the slabs and 128-row chunks (their compressed QSA rows are
    # written as whole cache tiles from P / 128)
    lead = driver_module.lead_in_rows(position, count) if count and long_state is not None else 0
    slabs = driver_module.slab_count(count - lead, slab_rows=256 if slab_state else None)
    after = count - lead - 256 * slabs
    longs = driver_module.long_chunk_count(after, long_chunks=long_state is not None)
    accepts = [31] * (lead // 32) + driver_module.chunk_accepts(after - LONG_CHUNK_ROWS * longs)
    lead_chunks = lead // 32
    expected = ["short"] * lead_chunks + ["slab"] * slabs + ["long"] * longs + ["short"] * (len(accepts) - lead_chunks)
    assert [p.kind for p in passes] == expected
    assert [p.accepted for p in passes if p.kind == "short"] == accepts
    assert sum(p.real_rows for p in passes) == count
    assert all(len(p.tokens) == p.rows for p in passes)
    # every pass starts where the previous one's rows end (the padded tail's rows are past the prompt)
    assert [p.position for p in passes] == [position + p.start for p in passes]
    assert all(p.position % LONG_CHUNK_ROWS == 0 for p in passes if p.kind != "short")
    tokens = [t for p in passes for t in p.tokens[: p.real_rows]]
    assert tokens == list(range(count))


def test_groups_cap_the_held_rows() -> None:
    short, long, slab = chunk_states()
    passes = streamed_module.plan_passes(list(range(1000)), 0, chunk_state=short, long_chunk_state=long, slab_state=slab)
    groups = streamed_module.group_passes(passes, 512)
    assert [p for group in groups for p in group] == passes
    assert all(sum(p.rows for p in group) <= 512 for group in groups)
    assert streamed_module.group_passes(passes, None) == [passes]


# --------------------------------------------------------------------------- streamer


def test_streamer_uploads_each_offloaded_layer_once_and_fences_the_two_sets(monkeypatch) -> None:
    fake = FakeTTNN()
    resident_layers = (0, 1, 2, 10, 11)
    streamer, resident = make_streamer(monkeypatch, fake, resident_layers)
    keys = [("backbone", index) for index in range(LAYERS)]
    offloaded = streamer.begin(keys)
    assert offloaded == tuple(key for key in keys if key[1] not in resident_layers)
    for index in range(LAYERS):
        for _pass in range(3):
            with streamer.layer(index) as packed:
                if index in resident_layers:
                    assert packed[0] == ("resident", index)
                else:
                    assert packed[0][0].startswith("w01-set")
        streamer.layer_done(index)
    uploads = [entry for entry in fake.log if entry[0] == "upload"]
    assert [entry[1] for entry in uploads] == [key[1] for key in offloaded]  # once each, in order
    assert all(entry[3] == 1 for entry in uploads)  # on cq1
    assert [entry[2] for entry in uploads] == [f"w01-set{rank % 2}" for rank in range(len(offloaded))]
    assert len(streamer.end()) == len(offloaded)
    # The upload into a set waits on cq1 for the event cq0 recorded after that set's previous layer, and cq0 waits for
    # the upload's own event before the layer's MoE runs.
    log = fake.log
    done_of = {}
    current = None
    for position, entry in enumerate(log):
        if entry[0] == "upload":
            current = entry
        if entry[0] == "record" and entry[1][2] == 0:
            done_of[current[1] if current else None] = entry[1]
    for rank, entry in enumerate(uploads[2:], start=2):
        at = log.index(entry)
        previous_layer = offloaded[rank - 2][1]
        waits = [e for e in log[:at] if e[0] == "wait" and e[1] == 1]
        assert waits and waits[-1][2] in done_of.values(), (rank, previous_layer)
    for entry in uploads:
        at = log.index(entry)
        assert log[at + 1][0] == "record" and log[at + 1][1][2] == 1
        assert log[at + 2] == ("wait", 0, log[at + 1][1])
    assert resident.entered.count(("backbone", 0)) == 3


def test_streamer_outside_a_group_uploads_synchronously_on_cq0(monkeypatch) -> None:
    fake = FakeTTNN()
    streamer, _resident = make_streamer(monkeypatch, fake, (0,))
    for index in (1, 2, 1, 1):
        with streamer.layer(index):
            pass
    uploads = [entry for entry in fake.log if entry[0] == "upload"]
    # 1 -> set 0, 2 -> set 1, 1 again: still held by set 0 (no upload), then reused
    assert [(e[1], e[2], e[3]) for e in uploads] == [(1, "w01-set0", 0), (2, "w01-set1", 0)]
    # a group after synchronous use fences the sets cq0 still reads from cq1
    streamer.begin([("backbone", 1), ("backbone", 3)])
    with streamer.layer(1):
        pass
    upload_at = max(i for i, e in enumerate(fake.log) if e[0] == "upload")
    waits = [e for e in fake.log[:upload_at] if e[0] == "wait" and e[1] == 1]
    assert waits, "the first grouped upload waits for the cq0 event over the synchronously filled set"


# --------------------------------------------------------------------------- the layer-major body


def run_pass_major(world, model, passes):
    """The reference order: every pass through all layers before the next pass."""

    world.pass_major = True
    finals = []
    for item in passes:
        residual = ("embedded", item.tokens)
        for layer in model.layers:
            residual = layer.forward_chunk_generic(
                residual, None, item.chunk_state, prepared_ple_rows="ple" if layer.layer_index == 1 else None,
                rope_rows=None, qsa_chunk="q", qsa_chunk_constants=None,
                selectors="s" if item.chunk_state.rows == CHUNK_ROWS else None,
                padding=SimpleNamespace(real=item.real_rows) if item.padded else None,
            )
        finals.append(residual)
    world.pass_major = False
    return finals


# A cost table under which the fake forms (32, 128, 256 rows) pad remainders: 1000 rows = 3 x 256 + a padded 256
# (224 real) + an 8-row tail; 95 = a padded 128 (64 real) + 31; 300 = 256 + 32 + 12 (a padded 128 would tie).
FAKE_COSTS = {CHUNK_ROWS: 1.0, LONG_CHUNK_ROWS: 1.0, 256: 1.5}


@pytest.mark.parametrize("costs", (None, FAKE_COSTS))
@pytest.mark.parametrize("count,group_rows", ((300, None), (1000, None), (1000, 300), (95, None)))
def test_layer_major_matches_pass_major_and_uploads_once(monkeypatch, setup, count: int, group_rows, costs) -> None:
    fake, world, model = setup
    resident_layers = tuple(range(0, LAYERS, 3))
    streamer, _resident = make_streamer(monkeypatch, fake, resident_layers)
    short, long, slab = chunk_states()
    tokens = list(range(1000, 1000 + count))

    # the pass-major reference over identical fake layers, from fresh states
    passes = streamed_module.plan_passes(
        tokens, 0, chunk_state=short, long_chunk_state=long, slab_state=slab, pass_costs=costs,
        context_end=model.allocated_context,
    )
    assert any(item.padded for item in passes) == (costs is not None and count != 300)
    reference_world = World(fake)
    reference = run_pass_major(reference_world, FakeModel(reference_world), passes)

    captured = {}
    original_run_group = streamed_module.Qwen38StreamedPrefill._run_group

    def run_group(self, group, prepared):
        result = original_run_group(self, group, prepared)
        captured.setdefault("groups", []).append(len(group))
        return result

    finals = []
    original_free = fake.deallocate

    def free(tensor):
        if isinstance(tensor, tuple) and len(tensor) == 3 and isinstance(tensor[0], int) and tensor[0] == LAYERS - 1:
            finals.append(tensor)
        original_free(tensor)

    monkeypatch.setattr(fake, "deallocate", free)
    monkeypatch.setattr(streamed_module.Qwen38StreamedPrefill, "_run_group", run_group)
    original_streamers = [layer.expert_streamer for layer in model.layers]
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, group_rows=group_rows,
        pass_costs=costs,
    )
    result = prefill.run(tokens, start_position=0, ple_context=None)
    assert result.position == count
    # one padding per padded pass, every one released
    assert [p.real for p in fake.paddings] == [item.real_rows for item in passes if item.padded]
    assert all(p.freed for p in fake.paddings)
    assert [layer.expert_streamer for layer in model.layers] == original_streamers  # restored
    # Every layer's state took the same passes in the same order, and every pass leaves the last layer with the
    # pass-major residual.
    assert world.states == reference_world.states
    assert sorted(finals, key=repr) == sorted(reference, key=repr)
    groups = captured["groups"]
    assert sum(groups) == len(passes)
    offloaded = [index for index in range(LAYERS) if index not in resident_layers]
    uploads = [entry[1] for entry in fake.log if entry[0] == "upload"]
    assert uploads == offloaded * len(groups)  # once per group, in layer order
    assert ("finish", CHUNK_ROWS, count) in world.calls
    stats = result.streamed
    assert stats.passes == len(passes) and stats.uploads == len(offloaded) * len(groups)
    assert stats.resident_layers == len(resident_layers)
    # the PLE rows of each pass are copied in before its layer-1 call, in pass order
    ple_copies = [entry[1][1] for entry in fake.log if entry[0] == "copy" and entry[1][0] == "ple"]
    assert ple_copies == [item.tokens for item in passes]


def test_stop_and_refusals(monkeypatch, setup) -> None:
    fake, world, model = setup
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, _slab = chunk_states()
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long,
    )
    stopped = prefill.run(list(range(64)), start_position=0, ple_context=None, should_stop=lambda: "client")
    assert stopped.stopped == "client" and stopped.position == 0  # asked before any device work: nothing runs
    assert not [entry for entry in fake.log if entry[0] == "upload"]
    with pytest.raises(ValueError, match="lanes"):
        prefill.run([1], start_position=0, ple_context=None, between_chunks=lambda done, total: None)
    with pytest.raises(ValueError, match="text prompts"):
        prefill.run([1], start_position=0, ple_context=None, features=object())
    # alignment steps go through forced_step
    forced = []
    prefill.forced_step = lambda token, context: forced.append(token) or context
    result = prefill.run(list(range(40)), start_position=30, ple_context=None)
    assert forced == [0, 1] and result.position == 70 and result.timing.alignment_steps == 2


def test_prefetch_uploads_ahead_only_behind_queued_work(monkeypatch) -> None:
    """``prefetch(L)`` uploads the next offloaded layer once its slot set's holder finished enqueueing before L (cq0
    then has L's passes queued behind the event the upload waits for), one upload per call."""

    fake = FakeTTNN()
    streamer, _ = make_streamer(monkeypatch, fake, range(0, 36))
    streamer.begin([("backbone", index) for index in range(LAYERS)])
    uploaded = []
    for index in range(LAYERS):
        with streamer.layer(index):
            pass
        streamer.layer_done(index)
        got = streamer.prefetch(index)
        if got is not None:
            uploaded.append((index, got[1]))
    # 36 and 37 go up behind the resident layers 0 and 1; 38 waits for 36's set until layer 37 is enqueued, ...
    assert uploaded[:2] == [(0, 36), (1, 37)]
    assert uploaded[2:] == [(layer, layer + 1) for layer in range(37, 47)]
    assert [entry[1] for entry in fake.log if entry[0] == "upload"] == list(range(36, 48))


@pytest.mark.parametrize("count", (0, 300, 511, 512, 1000, 2047, 2048, 2600, 5000))
def test_plan_with_two_slab_forms_runs_the_largest_first(count: int) -> None:
    short, long, slab = chunk_states()
    big = chunk_states()[2]
    big.rows = 1024
    passes = streamed_module.plan_passes(
        list(range(count)), 0, chunk_state=short, long_chunk_state=long, slab_state=[slab, big]
    )
    kinds = [(p.kind, p.rows) for p in passes]
    big_count, rest = divmod(count, 1024)
    small_count, rest = divmod(rest, 256)
    long_count, rest = divmod(rest, 128)
    assert kinds[: big_count + small_count + long_count] == (
        [("slab", 1024)] * big_count + [("slab", 256)] * small_count + [("long", 128)] * long_count
    )
    assert [t for p in passes for t in p.tokens[: p.real_rows]] == list(range(count))
    with pytest.raises(ValueError, match="distinct slab row counts"):
        streamed_module.plan_passes([1], 0, chunk_state=short, long_chunk_state=long, slab_state=[slab, slab])


def test_runner_hands_short_prompts_to_the_pass_major_driver(monkeypatch, setup) -> None:
    fake, world, model = setup
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, _slab = chunk_states()
    calls = []

    class Driver:
        _chunk_positions = staticmethod(driver_module.Qwen38ChunkPrefill._chunk_positions)

        def __init__(self, *args, **kwargs):
            calls.append(("driver", kwargs.get("long_chunk_state") is long))

        def run(self, token_ids, **kwargs):
            calls.append(("driver-run", len(token_ids)))
            return "pass-major"

    monkeypatch.setattr(streamed_module, "Qwen38ChunkPrefill", Driver)
    chain = SimpleNamespace(
        built_target=SimpleNamespace(model=model), mesh="mesh", state=SimpleNamespace(layers=[None] * LAYERS),
        chunk_state=short, long_chunk_state=long, slab_state=None,
    )
    runner = streamed_module.streamed_prefill_runner(streamer, min_rows=256)
    assert runner(chain, list(range(255)), start_position=0, ple_context=None, forced_step=None) == "pass-major"
    assert calls == [("driver", True), ("driver-run", 255)]
    result = runner(chain, list(range(256)), start_position=0, ple_context=None, forced_step=lambda t, c: c)
    assert result.position == 256 and result.streamed is not None and runner.last_stats is result.streamed


def test_runner_hands_image_prompts_to_the_pass_major_driver(monkeypatch, setup) -> None:
    """VS4 (``QWEN38_STREAMED_IMAGES=0`` since T15): feature rows (image pads) take the chunk driver whatever the
    length (the streamed body refuses them); an extension without pads (empty features) streams with its rotary
    positions. T15's default (image prompts stream from the cutoff) is ``test_t14_streamed_images_no_device``'s."""

    fake, world, model = setup
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, _slab = chunk_states()
    calls = []

    class Driver:
        _chunk_positions = staticmethod(driver_module.Qwen38ChunkPrefill._chunk_positions)

        def __init__(self, *args, **kwargs):
            pass

        def run(self, token_ids, **kwargs):
            calls.append((len(token_ids), kwargs.get("features"), kwargs.get("positions")))
            return "pass-major"

    monkeypatch.setattr(streamed_module, "Qwen38ChunkPrefill", Driver)
    chain = SimpleNamespace(
        built_target=SimpleNamespace(model=model), mesh="mesh", state=SimpleNamespace(layers=[None] * LAYERS),
        chunk_state=short, long_chunk_state=long, slab_state=None,
    )
    monkeypatch.setenv(streamed_module.STREAMED_IMAGES_ENV, "0")
    runner = streamed_module.streamed_prefill_runner(streamer, min_rows=256)
    assert runner.stream_images is False
    features = torch.zeros((4, 2560), dtype=torch.bfloat16)
    out = runner(chain, list(range(300)), start_position=0, ple_context=None, forced_step=None, features=features)
    assert out == "pass-major" and calls[0][0] == 300 and calls[0][1] is features and runner.last_stats is None
    empty = torch.zeros((0, 2560), dtype=torch.bfloat16)
    result = runner(chain, list(range(256)), start_position=0, ple_context=None, forced_step=lambda t, c: c,
                    features=empty)
    assert len(calls) == 1 and result.position == 256 and result.streamed is not None


def test_slab_linears_split_rows_only_where_one_call_overflows_l1() -> None:
    """``Qwen38TTNNPrefillDense.block_rows`` on the Blackhole 11 x 10 grid: the TP1 gated-residual up projection
    ([2048] x [384, 10240], BF16) runs in 512-row blocks; TP2's [384, 5120] and every TP4 slab linear stay one call."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import prefill_dense
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    import ttnn

    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    dense = prefill_dense.Qwen38TTNNPrefillDense(mesh)
    flat = 4 * 2560 // TP_SIZE
    up = dense.block_rows(2048, 384, flat, weight_dtype=ttnn.bfloat16)
    down = dense.block_rows(2048, flat, 384, weight_dtype=ttnn.bfloat16, out_dtype=ttnn.float32)
    assert (up, down) == ({1: 512, 2: 2048, 4: 2048}[TP_SIZE], 2048)


# --------------------------------------------------------------------------- MTP rows (U6): the 49th layer


class _MTPNamespace(str, Enum):
    MTP = "mtp"


class FakeMTPExtension:
    """A chunk extension of the MTP-drafting chain: records the tokens it was given and the roots its rows ran on,
    entering the MTP layer's MoE through the layer's streamer as the MTP layer's chunk body does."""

    def __init__(self, rows: int, layer, log: list, *, slab_rows: int = 0, whole_rows: tuple[int, ...] = ()) -> None:
        self.rows, self.slab_rows, self.layer, self.log = rows, slab_rows, layer, log
        self.alignment = SimpleNamespace(layer=layer)
        self.pending = None
        self.whole_rows = whole_rows  # the whole-slab form's slab row counts (U10)

    def has_slab_layer_state(self, rows):
        return rows in self.whole_rows

    def write_whole_slab_tokens(self, model, slab_state, tokens):
        assert len(tokens) == slab_state.rows and slab_state.rows in self.whole_rows
        self.pending = tuple(tokens)

    def forward_slab(
        self, model, residual, *, slab_state, rope_rows, position_scalar, padding=None, score_blocks=None,
        kv_valid_rows=None,
    ):
        packed = self._enter()
        self.log.append(("mtp-whole", slab_state.rows, self.pending, residual, packed, padding, kv_valid_rows))

    def reset_chunk(self):
        self.log.append(("mtp-reset", self.rows))

    def write_tokens(self, model, tokens):
        assert len(tokens) == self.rows
        self.pending = tuple(tokens)

    def write_slab_tokens(self, model, tokens):
        assert len(tokens) % LONG_CHUNK_ROWS == 0 and len(tokens) <= self.slab_rows
        self.pending = tuple(tokens)

    def _enter(self):
        with self.layer.expert_streamer.layer(0, namespace="mtp") as packed:
            return packed

    def forward_chunk_rows(self, model, residual, *, rope_rows, qsa_chunk, qsa_chunk_constants, selectors):
        assert qsa_chunk is not None and (selectors is None) == (self.rows != CHUNK_ROWS)
        packed = self._enter()
        self.log.append(("mtp-rows", self.rows, self.pending, residual, packed, qsa_chunk.kv_valid_rows))

    def forward_slab_rows(self, model, residual, *, rope_rows, position_scalar, real_rows=None):
        packed = self._enter()
        assert real_rows is None or len(self.pending) == -(-real_rows // LONG_CHUNK_ROWS) * LONG_CHUNK_ROWS
        self.log.append(("mtp-slab", len(self.pending), self.pending, residual, packed))

    def finish_chunk(self, model, *, prefilled):
        assert self.rows == CHUNK_ROWS
        self.log.append(("mtp-finish", prefilled))


@pytest.mark.parametrize("whole", (False, True))
@pytest.mark.parametrize("costs", (None, FAKE_COSTS))
@pytest.mark.parametrize("mtp_resident", (True, False))
@pytest.mark.parametrize("count", (95, 300, 1000))
def test_mtp_rows_run_after_layer_47_per_pass_with_the_tokens_one_ahead(
    monkeypatch, setup, count, mtp_resident, costs, whole
):
    """The MTP layer is the 49th layer: per pass, after layer 47 has run every pass, its rows on that pass's layer-47
    output with the pass's tokens one position ahead (the last real row takes the following token, the padded tail
    pads); a slab through the 128-row twin's slab form (128-row slices of the real rows), or with the whole-slab form
    (``whole``, U10) in one pass on the slab state with every row's token (pads included) and the pass's padding;
    its MoE resident or streamed as the 49th upload; the MTP layer's hand-off after the model's."""

    fake, world, model = setup
    resident_layers = tuple(range(0, LAYERS, 3))
    streamer, resident = make_streamer(monkeypatch, fake, resident_layers)
    if mtp_resident:
        resident.resident_layers = (*resident.resident_layers, ("mtp", 0))
    short, long, slab = chunk_states()
    log: list = []
    mtp_layer = SimpleNamespace(namespace=_MTPNamespace.MTP, layer_index=0, expert_streamer="the hybrid owner")
    mtp = FakeMTPExtension(CHUNK_ROWS, mtp_layer, log)
    long_mtp = FakeMTPExtension(LONG_CHUNK_ROWS, mtp_layer, log, slab_rows=256, whole_rows=(256,) if whole else ())
    finals = []
    original_free = fake.deallocate

    def free(tensor):
        if isinstance(tensor, tuple) and len(tensor) == 3 and tensor[0] == LAYERS - 1:
            finals.append(tensor)
        original_free(tensor)

    monkeypatch.setattr(fake, "deallocate", free)
    tokens = list(range(1000, 1000 + count))
    following = 77
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, mtp=mtp, long_mtp=long_mtp,
        pass_costs=costs,
    )
    with pytest.raises(ValueError, match="following"):
        prefill.run(tokens, start_position=0, ple_context=None)
    result = prefill.run(tokens, start_position=0, ple_context=None, following_token=following)
    assert result.position == count and mtp_layer.expert_streamer == "the hybrid owner"  # restored
    passes = streamed_module.plan_passes(
        tokens, 0, chunk_state=short, long_chunk_state=long, slab_state=slab, pass_costs=costs,
        context_end=model.allocated_context,
    )
    rows_calls = [entry for entry in log if entry[0] in ("mtp-rows", "mtp-slab", "mtp-whole")]
    assert len(rows_calls) == len(passes)
    ahead = tokens[1:] + [following]
    for item, call, final in zip(passes, rows_calls, finals):
        # the real rows' tokens one ahead (a padded pass's last real row takes the next pass's first token), then pads
        expected = ahead[item.start : item.start + item.real_rows]
        expected = tuple(expected + [streamed_module.CHUNK_PAD_TOKEN_ID] * (item.rows - len(expected)))
        if item.kind == "slab" and not whole:  # only the 128-row slices holding real rows
            expected = expected[: -(-item.real_rows // LONG_CHUNK_ROWS) * LONG_CHUNK_ROWS]
        assert call[2] == expected, item
        assert call[3] == final  # the pass's layer-47 output
        # D2: the whole-slab and chunk rows take the pass's sparse_sdpa staging hint P + rows, as the backbone's QSA
        # layers do (the same program as the backbone's on that pass at any depth)
        if item.kind == "slab" and whole:  # one pass on the slab state, the pass's padding with it
            assert call[0] == "mtp-whole" and call[1] == item.rows and (call[5] is not None) == item.padded
            assert call[6] == item.position + item.rows
        elif item.kind == "slab":
            assert call[0] == "mtp-slab" and call[1] == len(expected)
        else:
            assert call[0] == "mtp-rows" and call[1] == item.rows
            assert call[5] == item.position + item.rows
        packed = call[4]
        assert (packed == (("resident", 0), ("resident-w2", 0))) == mtp_resident
    # the MTP layer's MoE: resident, or streamed once per group as the last (49th) upload
    uploads = [entry[1] for entry in fake.log if entry[0] == "upload"]
    offloaded = [index for index in range(LAYERS) if index not in resident_layers]
    assert uploads == offloaded + ([] if mtp_resident else [0])
    assert result.streamed.uploads == len(offloaded) + (0 if mtp_resident else 1)
    # resets before any pass, the hand-off after the model's
    assert log[0] == ("mtp-reset", CHUNK_ROWS) and log[-1] == ("mtp-finish", count)
    assert world.calls.index(("finish", CHUNK_ROWS, count)) >= 0


def test_the_runner_passes_the_mtp_extensions_to_both_forms(monkeypatch, setup) -> None:
    fake, world, model = setup
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, _slab = chunk_states()
    calls = []

    class Driver:
        _chunk_positions = staticmethod(driver_module.Qwen38ChunkPrefill._chunk_positions)

        def __init__(self, *args, **kwargs):
            calls.append(("driver", kwargs.get("mtp"), kwargs.get("long_mtp")))

        def run(self, token_ids, **kwargs):
            calls.append(("driver-run", kwargs.get("following_token")))
            return "pass-major"

    monkeypatch.setattr(streamed_module, "Qwen38ChunkPrefill", Driver)
    mtp_layer = SimpleNamespace(namespace=_MTPNamespace.MTP, layer_index=0, expert_streamer=None)
    log: list = []
    mtp, long_mtp = FakeMTPExtension(CHUNK_ROWS, mtp_layer, log), FakeMTPExtension(LONG_CHUNK_ROWS, mtp_layer, log)
    chain = SimpleNamespace(
        built_target=SimpleNamespace(model=model), mesh="mesh", state=SimpleNamespace(layers=[None] * LAYERS),
        chunk_state=short, long_chunk_state=long, slab_state=None,
        mtp=SimpleNamespace(chunk_extension=mtp, long_chunk_extension=long_mtp),
    )
    runner = streamed_module.streamed_prefill_runner(streamer, min_rows=256)
    runner(chain, list(range(100)), start_position=0, ple_context=None, forced_step=None, following_token=5)
    assert calls == [("driver", mtp, long_mtp), ("driver-run", 5)]
    result = runner(chain, list(range(256)), start_position=0, ple_context=None, forced_step=lambda t, c: c,
                    following_token=5)
    assert result.position == 256 and [entry[0] for entry in log].count("mtp-rows") == 2


def test_runner_slab_score_widths_follow_the_position_and_the_open_override(monkeypatch, setup) -> None:
    """W24: a slab pass derives its QSA inputs at ``qsa.slab_score_blocks`` of its position (None: the allocated row);
    the runner's ``score_blocks_override`` (the chain open's width warm) reaches every slab pass of the next call."""

    fake, world, model = setup
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, slab = chunk_states()
    widths = []
    monkeypatch.setattr(
        streamed_module.qsa_module,
        "derive_qsa_chunk_inputs",
        lambda scalar, constants, chunk, score_blocks=None, kv_valid_rows=None: (
            widths.append((chunk, score_blocks)) or SimpleNamespace(deallocate=lambda: None)
        ),
    )
    monkeypatch.setattr(streamed_module.qsa_module, "SLAB_SCORE_BOUND", True)
    monkeypatch.setattr(streamed_module.qsa_module, "TOPK_BOUND", True)
    chain = SimpleNamespace(
        built_target=SimpleNamespace(model=model), mesh="mesh", state=SimpleNamespace(layers=[None] * LAYERS),
        chunk_state=short, long_chunk_state=long, slab_state=slab,
    )
    runner = streamed_module.streamed_prefill_runner(streamer, min_rows=256)
    blocks = model.allocated_context // streamed_module.qsa_module.COMPRESS_RATIO
    expected = streamed_module.qsa_module.slab_score_blocks(0, 256, blocks)
    assert expected < blocks
    runner(chain, list(range(600)), start_position=0, ple_context=None, forced_step=lambda t, c: c)
    slab_widths = {width for chunk, width in widths if chunk == slab.qsa_chunk_constants}
    assert slab_widths == {expected}
    assert {width for chunk, width in widths if chunk != slab.qsa_chunk_constants} == {None}
    widths.clear()
    runner.score_blocks_override = 2 * expected
    runner(chain, list(range(600)), start_position=0, ple_context=None, forced_step=lambda t, c: c)
    assert {width for chunk, width in widths if chunk == slab.qsa_chunk_constants} == {2 * expected}
    widths.clear()
    runner.score_blocks_override = blocks  # the allocated width: no narrowing
    runner(chain, list(range(600)), start_position=0, ple_context=None, forced_step=lambda t, c: c)
    assert {width for chunk, width in widths if chunk == slab.qsa_chunk_constants} == {None}


def test_width_warm_runs_the_width_dependent_selection_per_form_width_and_state_form(monkeypatch) -> None:
    """W25: the open's targeted width warm derives each slab form's QSA inputs at every given width and runs the slab
    selection on one backbone QSA layer and the MTP layer (whole-slab form only for the rows it holds), with a zero
    index query of the form's rows; it releases everything it allocates and writes no state."""

    fake = FakeTTNN()
    monkeypatch.setattr(streamed_module, "ttnn", fake)
    monkeypatch.setattr(streamed_module, "replicate_tensor_2d_mesh_mapper", lambda mesh: "replicate")
    derived: list = []

    def derive(scalar, constants, chunk, score_blocks=None, kv_valid_rows=None):
        inputs = SimpleNamespace(chunk=chunk, score_blocks=score_blocks, freed=False)
        inputs.deallocate = lambda: setattr(inputs, "freed", True)
        derived.append(inputs)
        return inputs

    monkeypatch.setattr(streamed_module.qsa_module, "derive_qsa_chunk_inputs", derive)
    selections: list = []

    class FakeQSA:
        def __init__(self, name) -> None:
            self.name = name

        def _allocate_replicated_tile_zeros(self, shape):
            return ("query", self.name, shape)

        def _sparse_indices_slab(self, query, state, chunk, constants):
            assert chunk is derived[-1] and not chunk.freed and constants == chunk.chunk
            selections.append((self.name, query[2][2], state, chunk.score_blocks))
            return ("ids", self.name)

    def layer(index):
        qsa = index in QSA_LAYERS
        return SimpleNamespace(
            layer_type=Qwen38TTNNLayerType.QSA if qsa else Qwen38TTNNLayerType.GDN,
            attention=FakeQSA(f"L{index}") if qsa else None,
        )

    model = SimpleNamespace(layers=[layer(index) for index in range(LAYERS)], qsa_position_constants="positions")
    state = SimpleNamespace(layers=[SimpleNamespace(attention=f"state-L{index}") for index in range(LAYERS)])
    mtp = SimpleNamespace(
        has_slab_layer_state=lambda rows: rows == 2048,
        alignment=SimpleNamespace(
            layer=SimpleNamespace(attention=FakeQSA("mtp")), generic_state=SimpleNamespace(attention="state-mtp")
        ),
    )
    slabs = [SimpleNamespace(rows=rows, qsa_chunk_constants=f"constants-{rows}") for rows in (512, 2048)]
    summary = streamed_module.warm_slab_score_widths(model, "mesh", state, slabs, [8192, 12288], mtp=mtp)
    first = min(QSA_LAYERS)
    assert selections == [
        (f"L{first}", 2048, f"state-L{first}", 8192),
        (f"L{first}", 2048, f"state-L{first}", 12288),
        ("mtp", 2048, "state-mtp", 8192),
        ("mtp", 2048, "state-mtp", 12288),
        (f"L{first}", 512, f"state-L{first}", 8192),
        (f"L{first}", 512, f"state-L{first}", 12288),
    ]
    assert summary == {"widths": [8192, 12288], "forms": [2048, 512], "selections": 6}
    assert all(inputs.freed for inputs in derived)
    freed = [entry[1] for entry in fake.log if entry[0] == "free"]
    assert freed.count(("ids", f"L{first}")) == 4 and freed.count(("ids", "mtp")) == 2
    assert sum(1 for tensor in freed if isinstance(tensor, tuple) and tensor[0] == "query") == 3
    assert sum(1 for tensor in freed if isinstance(tensor, tuple) and tensor[0] == "tensor") == 1  # the scalar
    assert not [entry for entry in fake.log if entry[0] in ("copy", "upload")]  # no state written
    # no MTP drafting: the backbone layer only
    selections.clear()
    streamed_module.warm_slab_score_widths(model, "mesh", state, slabs[1], [8192])
    assert selections == [(f"L{first}", 2048, f"state-L{first}", 8192)]


class FakeSlabTraces:
    """``slab_traces.Qwen38SlabTraces`` over the fake layers: a body per (non-QSA layer, slab form); a replay runs the
    fake layer's eager body (so the layer's state takes the pass as an eager run would) and logs it."""

    def __init__(self, model, slab, streamer, resident_layers) -> None:
        self.model = model
        self.slab = slab
        offloaded = [index for index in range(LAYERS) if index not in resident_layers]
        self.slot_sets = {index: rank % 2 for rank, index in enumerate(offloaded)}
        self.bodies = {
            (index, slab.rows): SimpleNamespace(
                layer_index=index, rows=slab.rows, slot_set=self.slot_sets.get(index)
            )
            for index in range(LAYERS)
            if index not in QSA_LAYERS
        }
        self.padded_bodies = {}  # Q4c: no padded bodies here (the padded pass stays eager)
        self.replayed: list[tuple[int, int]] = []
        self.streamer = streamer

    def body(self, layer_index, item):
        if item.kind != "slab" or item.padded or item.chunk_state is not self.slab:
            return None
        return self.bodies.get((layer_index, item.rows))

    def covers(self, item):
        return item.kind == "slab" and not item.padded and item.chunk_state is self.slab

    def padding_for(self, item):
        return None

    def rope_for(self, item, host_rope_rows):
        return None  # no start bodies here (the QSA layers stay eager)

    def rope_for_view(self, item):
        return None

    def replay(self, body, residual):
        index = body.layer_index
        # the offloaded layer was staged before the replay: its slots hold it in the pinned set
        if body.slot_set is not None:
            assert self.streamer._set_of[("backbone", index)] == body.slot_set
        self.replayed.append((index, body.rows))
        return self.model.layers[index].forward_chunk_generic(
            residual, None, self.slab.layers[index], prepared_ple_rows=self.slab.ple_rows if index == 1 else None,
            rope_rows=None, qsa_chunk=None, qsa_chunk_constants=None, selectors=None, padding=None,
        )


@pytest.mark.parametrize("count,group_rows", ((1000, None), (1000, 300)))
def test_traced_slab_bodies_replay_the_full_slab_passes_of_the_traced_layers(
    monkeypatch, setup, count: int, group_rows
) -> None:
    """W25: with slab traces, every full (unpadded) slab pass of a traced (non-QSA) layer is a replay and everything
    else stays eager; the layers' states take the same passes in the same order as the pass-major run, each group pins
    the streamer's first slot set to 0 (the bodies' binding) and each offloaded layer is staged before its first
    replay (uploaded once per group, in layer order)."""

    fake, world, model = setup
    resident_layers = tuple(range(0, LAYERS, 3))
    streamer, _resident = make_streamer(monkeypatch, fake, resident_layers)
    short, long, slab = chunk_states()
    tokens = list(range(1000, 1000 + count))
    passes = streamed_module.plan_passes(
        tokens, 0, chunk_state=short, long_chunk_state=long, slab_state=slab, pass_costs=FAKE_COSTS,
        context_end=model.allocated_context,
    )
    assert any(item.padded and item.kind == "slab" for item in passes)  # a padded slab pass: eager
    reference_world = World(fake)
    reference = run_pass_major(reference_world, FakeModel(reference_world), passes)
    finals = []
    original_free = fake.deallocate

    def free(tensor):
        if isinstance(tensor, tuple) and len(tensor) == 3 and isinstance(tensor[0], int) and tensor[0] == LAYERS - 1:
            finals.append(tensor)
        original_free(tensor)

    monkeypatch.setattr(fake, "deallocate", free)
    first_sets = []
    original_begin = streamer.begin

    def begin(keys, **kwargs):
        first_sets.append(kwargs.get("first_set"))
        return original_begin(keys, **kwargs)

    monkeypatch.setattr(streamer, "begin", begin)
    traces = FakeSlabTraces(model, slab, streamer, resident_layers)
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, group_rows=group_rows,
        pass_costs=FAKE_COSTS, slab_traces=traces,
    )
    result = prefill.run(tokens, start_position=0, ple_context=None)
    assert world.states == reference_world.states
    assert sorted(finals, key=repr) == sorted(reference, key=repr)
    full_slabs = sum(1 for item in passes if item.kind == "slab" and not item.padded)
    slab_passes = sum(1 for item in passes if item.kind == "slab")
    traced_layers = [index for index in range(LAYERS) if index not in QSA_LAYERS]
    assert len(traces.replayed) == full_slabs * len(traced_layers)
    assert sorted({index for index, _rows in traces.replayed}) == traced_layers
    stats = result.streamed
    assert stats.traced_bodies == len(traces.replayed)
    assert stats.eager_slab_bodies == slab_passes * LAYERS - len(traces.replayed)
    # Q4c: a group pins the first set only when one of its lone passes has bodies (here: a full slab); a group of
    # the padded pass and the 32-row passes keeps the streamer's own choice
    assert first_sets and first_sets[0] == 0 and set(first_sets) <= {0, None}
    offloaded = [index for index in range(LAYERS) if index not in resident_layers]
    uploads = [entry for entry in fake.log if entry[0] == "upload"]
    assert [entry[1] for entry in uploads] == offloaded * len(first_sets)
    # with the first set pinned the k-th offloaded layer of the group lands in set k % 2 (the bodies' binding)
    for group, first_set in enumerate(first_sets):
        sets = [entry[2] for entry in uploads[group * len(offloaded) : (group + 1) * len(offloaded)]]
        if first_set == 0:
            assert sets == [f"w01-set{rank % 2}" for rank in range(len(offloaded))]


class PendingPLEModel(FakeModel):
    """A model with ``prepare_ple_rows`` (W39): the passes' n-gram contexts now, their rows from a pending read
    that the layer-1 copies take (``host_ple_embedding_rows``)."""

    def prepare_ple_rows(self, streams, ple_context):
        world = self.world
        contexts = []
        for tokens, committed in streams:
            chain = [ple_context]
            for token in tokens:
                chain.append((chain[-1][1] if chain[-1] else 2, token))
            contexts.append(tuple(chain))
            ple_context = chain[committed]

        class Pending:
            waited = 0

            def rows(self, index):
                world.calls.append(("ple-rows", index))
                return tuple(streams[index][0])

            def wait(self):
                Pending.waited += 1

            wait_ms = 1.5

        self.pending = Pending()
        self.pending.contexts = tuple(contexts)
        return self.pending

    def prepare_chunk_inputs(self, chunk_state, tokens, *, ple_context, positions=None, ple_contexts=None):
        assert ple_contexts is not None and ple_contexts[0] == ple_context and len(ple_contexts) == len(tokens) + 1
        inputs = super().prepare_chunk_inputs(chunk_state, tokens, ple_context=ple_context, positions=positions)
        assert inputs.contexts == ple_contexts
        from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNChunkHostInputs

        return Qwen38TTNNChunkHostInputs(
            inputs.token_rows, None, inputs.contexts, inputs.rope_rows
        )

    def host_ple_embedding_rows(self, rows):
        return ("ple", rows)


@pytest.mark.parametrize("costs", (None, FAKE_COSTS))
@pytest.mark.parametrize("count,group_rows", ((1000, None), (1000, 300), (95, None)))
def test_pending_ple_rows_are_copied_at_layer_one_after_layer_zero(monkeypatch, setup, count, group_rows, costs) -> None:
    """W39: with the model's background PLE read the passes, contexts and layer-1 copies are the per-pass lookups'
    (same final context, same rows in pass order), the rows are first taken after layer 0's passes were enqueued,
    and the read is waited for once at the end."""

    fake, world, _model = setup
    model = PendingPLEModel(world)
    streamer, _ = make_streamer(monkeypatch, fake, tuple(range(0, LAYERS, 3)))
    short, long, slab = chunk_states()
    tokens = list(range(1000, 1000 + count))
    passes = streamed_module.plan_passes(
        tokens, 0, chunk_state=short, long_chunk_state=long, slab_state=slab, pass_costs=costs,
        context_end=model.allocated_context,
    )
    reference_world = World(fake)
    reference = FakeModel(reference_world)
    expected_context = None
    for item in passes:
        expected_context = reference.prepare_chunk_inputs(
            item.chunk_state, list(item.tokens), ple_context=expected_context
        ).contexts[item.real_rows]
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, group_rows=group_rows,
        pass_costs=costs,
    )
    result = prefill.run(tokens, start_position=0, ple_context=None)
    assert result.position == count and result.ple_context == expected_context
    ple_copies = [entry[1][1] for entry in fake.log if entry[0] == "copy" and entry[1][0] == "ple"]
    assert ple_copies == [item.tokens for item in passes]
    first_rows = world.calls.index(("ple-rows", 0))
    first_layer_one = next(index for index, call in enumerate(world.calls) if call[0] == "moe" and call[1] == 1)
    layer_zero = [index for index, call in enumerate(world.calls[:first_layer_one]) if call[0] == "moe" and call[1] == 0]
    assert layer_zero and max(layer_zero) < first_rows < first_layer_one  # the first group's layer 0, then the rows
    assert model.pending.waited == 1 and result.streamed.ple_wait_ms == 1.5
    assert prefill._pending_ple is None
