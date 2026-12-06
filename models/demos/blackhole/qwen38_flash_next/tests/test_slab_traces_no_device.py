# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""W25 traced slab bodies (``ttnn/slab_traces.py``) without a device: the env switch, the pinned slot sets, which
(layer, pass) takes a body, the replay's copy-in / replay / copy-out, and the arena / headroom / sentinel placement of
the capture against a first-fit DRAM allocator stand-in."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import slab_traces as module
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType


def test_slab_trace_rows_env(monkeypatch) -> None:
    monkeypatch.delenv(module.SLAB_TRACES_ENV, raising=False)
    assert module.slab_trace_rows_from_env((512, 2048)) == (2048, 512)  # Q4c: on by default
    assert not module.slab_traces_env_set()
    monkeypatch.setenv(module.SLAB_TRACES_ENV, "all")
    assert module.slab_trace_rows_from_env((512, 2048)) == (2048, 512)
    for value, expected in (("0", ()), ("1", (2048, 512)), ("512", (512,)), ("2048,512", (2048, 512))):
        monkeypatch.setenv(module.SLAB_TRACES_ENV, value)
        assert module.slab_trace_rows_from_env((2048, 512)) == expected
    for bad in ("1024", "x", ","):
        monkeypatch.setenv(module.SLAB_TRACES_ENV, bad)
        with pytest.raises(ValueError):  # allow-pytest.raises: env contract
            module.slab_trace_rows_from_env((2048, 512))


def test_offloaded_slot_sets_follow_the_rank_with_the_first_set_pinned() -> None:
    keys = [("backbone", index) for index in range(6)] + [("mtp", 0)]
    resident = frozenset({("backbone", 0), ("backbone", 3)})
    sets = module.offloaded_slot_sets(keys, resident)
    assert sets == {("backbone", 1): 0, ("backbone", 2): 1, ("backbone", 4): 0, ("backbone", 5): 1, ("mtp", 0): 0}


def _traces(monkeypatch, log):
    fake = SimpleNamespace(
        copy=lambda a, b: log.append(("copy", a, b)),
        _ttnn_execute_trace=lambda mesh, trace_id, cq_id, blocking: log.append(("replay", trace_id, cq_id, blocking)),
        release_trace=lambda mesh, trace_id: log.append(("release", trace_id)),
        deallocate=lambda tensor: log.append(("free", tensor)),
    )
    monkeypatch.setattr(module, "ttnn", fake)
    traces = module.Qwen38SlabTraces("mesh", None, None, None)
    form = SimpleNamespace(rows=512)
    traces.forms = {512: form}
    traces.io = {512: "io-512"}
    traces.bodies = {(0, 512): module._Body(0, 512, 7, None), (2, 512): module._Body(2, 512, 8, 1)}
    return traces, form


def test_body_selection_and_replay(monkeypatch) -> None:
    log = []
    traces, form = _traces(monkeypatch, log)

    def item(kind="slab", rows=512, real=512, state=form):
        return SimpleNamespace(kind=kind, rows=rows, padded=real < rows, chunk_state=state)

    assert traces.body(0, item()).trace_id == 7
    assert traces.body(2, item()).slot_set == 1
    assert traces.body(1, item()) is None  # an untraced (QSA) layer
    assert traces.body(0, item(real=384)) is None  # a padded pass of a form without padded bodies
    assert traces.padding_for(item(real=384)) is None and traces.covers(item()) and not traces.covers(item(real=384))
    assert traces.body(0, item(kind="long", rows=128, real=128)) is None
    assert traces.body(0, item(state=SimpleNamespace(rows=512))) is None  # another chain's form
    assert traces.replay(traces.bodies[(0, 512)], "hold") == "hold"
    assert log == [("copy", "hold", "io-512"), ("replay", 7, 0, False), ("copy", "io-512", "hold")]
    assert traces.trace_ids() == [7, 8] and traces.summary()["replays"] == 1
    log.clear()
    traces._arena_filler = "arena"
    traces.release()
    assert log == [("release", 7), ("release", 8), ("free", "io-512"), ("free", "arena")]
    assert traces.body(0, item()) is None and traces.released
    traces.release()  # idempotent
    assert len(log) == 4


class FirstFitDram:
    """A first-fit-from-the-bottom DRAM bank (sizes per bank) with a top-down trace buffer allocation that checks
    tt-metal's rule: the buffer must sit above every live trace's allocation high-water mark."""

    PAGE = 1 << 20

    def __init__(self, size: int, used: list[tuple[int, int]]) -> None:
        self.size = size
        self.allocated: dict[int, tuple[int, int]] = {}  # id -> (start, size)
        self.next_id = 0
        for start, length in used:
            self.allocated[self._id()] = (start, length)
        self.capturing = None
        self.live_hwm: dict[int, int] = {}
        self.traces: dict[int, tuple[int, int]] = {}
        self.trace_bytes = 1 << 20  # each trace buffer, per bank

    def _id(self):
        self.next_id += 1
        return self.next_id

    def free_blocks(self):
        cursor, blocks = 0, []
        for start, length in sorted(self.allocated.values()):
            if start > cursor:
                blocks.append((cursor, start - cursor))
            cursor = max(cursor, start + length)
        if cursor < self.size:
            blocks.append((cursor, self.size - cursor))
        return blocks

    def allocate(self, size: int):
        for start, length in self.free_blocks():
            if length >= size:
                tensor = self._id()
                self.allocated[tensor] = (start, size)
                if self.capturing is not None:
                    self.capturing[1] = max(self.capturing[1], start + size)
                return tensor
        raise RuntimeError(f"out of DRAM: {size}")

    def free(self, tensor):
        start, size = self.allocated.pop(tensor)
        if self.capturing is not None:
            self.capturing[1] = max(self.capturing[1], start + size)

    def begin(self):
        trace = self._id()
        self.capturing = [trace, 0]
        return trace

    def end(self, trace):
        _trace, hwm = self.capturing
        self.capturing = None
        candidates = [(start, length) for start, length in self.free_blocks() if length >= self.trace_bytes]
        if not candidates:
            raise RuntimeError("no room for the trace buffer")
        start, length = max(candidates)
        address = start + length - self.trace_bytes
        if address < max([hwm, *self.live_hwm.values()]):
            raise RuntimeError(f"Trace buffer at address {address} overlaps with DRAM activity")
        buffer = self._id()
        self.allocated[buffer] = (address, self.trace_bytes)
        self.traces[trace] = (buffer, hwm)
        self.live_hwm[trace] = hwm

    def release(self, trace):
        buffer, _hwm = self.traces.pop(trace)
        self.allocated.pop(buffer)
        self.live_hwm.pop(trace)


@pytest.mark.parametrize("spill", (False, True))
def test_capture_places_the_arena_headroom_and_sentinel(monkeypatch, spill: bool) -> None:
    """Every free block is filled except the arena (bottom of the largest free block) and the headroom (its top) while
    the bodies are captured; the trace buffers land in the headroom; the arena keeps one filler for the chain's life;
    a body whose scratch leaves the arena is caught by the sentinel."""

    mib = 1 << 20
    dram = FirstFitDram(1024 * mib, used=[(0, 100 * mib), (150 * mib, 10 * mib)])  # free: [100, 150), [160, 1024)
    tensors = {}

    def alloc(size):
        tensor = dram.allocate(size)
        tensors[tensor] = size
        return SimpleNamespace(id=tensor, buffer_address=lambda tensor=tensor: dram.allocated[tensor][0])

    def free(tensor):
        if isinstance(tensor, SimpleNamespace):
            dram.free(tensor.id)

    monkeypatch.setattr(module, "dram_num_banks", lambda mesh: 1)
    monkeypatch.setattr(module, "allocate_filler", lambda mesh, size, banks: alloc(size))
    monkeypatch.setattr(
        module, "dram_free_blocks", lambda mesh: dram.free_blocks()
    )
    monkeypatch.setattr(
        module, "dram_allocated_blocks", lambda mesh: frozenset(dram.allocated.values())
    )
    body_scratch = (70 if spill else 40) * mib  # a spill fits the headroom: only the sentinel sees it
    fake = SimpleNamespace(
        DRAM_MEMORY_CONFIG="dram",
        BufferType=SimpleNamespace(DRAM="dram"),
        deallocate=free,
        clone=lambda tensor, memory_config=None: alloc(mib),
        copy=lambda a, b: None,
        synchronize_device=lambda mesh: None,
        begin_trace_capture=lambda mesh, cq_id: dram.begin(),
        end_trace_capture=lambda mesh, trace, cq_id: dram.end(trace),
        release_trace=lambda mesh, trace: dram.release(trace),
        get_memory_view=lambda mesh, kind: SimpleNamespace(
            total_bytes_allocated_per_bank=sum(length for _start, length in dram.allocated.values())
        ),
        allocate_tensor_on_device=lambda *args: alloc(mib),
        Shape=lambda shape: shape,
        bfloat16="bf16",
        TILE_LAYOUT="tile",
    )
    monkeypatch.setattr(module, "ttnn", fake)

    class Layer:
        def __init__(self, index):
            self.layer_index = index
            self.layer_type = Qwen38TTNNLayerType.GDN
            self.namespace = SimpleNamespace(value="backbone")
            self.expert_streamer = "streamer"

        def forward_chunk_generic(self, rows, generic, chunk, **kwargs):
            with self.expert_streamer.layer(self.layer_index) as packed:
                assert packed == ("set", 0) or packed == ("resident", self.layer_index)
            scratch = alloc(body_scratch)
            free(scratch)
            free(rows)
            return alloc(mib)

    @contextmanager
    def resident_layer(index, namespace="backbone"):
        yield ("resident", index)

    streamer = SimpleNamespace(
        resident_keys=lambda: frozenset({("backbone", 0)}),
        resident=SimpleNamespace(layer=resident_layer),
        slot_sets=(("set", 0), ("set", 1)),
    )
    form = SimpleNamespace(rows=512, token_row="t", feature_rows=SimpleNamespace(tensor="f"), layers=[None, None],
                           ple_rows="ple")
    model = SimpleNamespace(
        layers=[Layer(0), Layer(1)],
        _embed_residual_rows_from_device_token=lambda token_row, feature_rows=None: alloc(mib),
    )
    misses = []
    mesh = SimpleNamespace(set_program_cache_misses_allowed=misses.append)
    monkeypatch.setattr(
        "models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill._slab_forms", lambda state: (form,)
    )
    keys = [("backbone", 0), ("backbone", 1)]
    if spill:
        with pytest.raises(module.Qwen38SlabTraceError, match="left the arena"):  # allow-pytest.raises: the check
            module.Qwen38SlabTraces.capture(
                model, mesh, SimpleNamespace(layers=[None, None]), form, streamer, keys=keys,
                arena_bytes_per_device=64 * mib, headroom_bytes_per_device=80 * mib,
            )
        return
    traces = module.Qwen38SlabTraces.capture(
        model, mesh, SimpleNamespace(layers=[None, None]), form, streamer, keys=keys,
        arena_bytes_per_device=64 * mib, headroom_bytes_per_device=80 * mib,
    )
    assert misses == [False, True]  # misses forbidden while capturing
    assert [layer.expert_streamer for layer in model.layers] == ["streamer", "streamer"]  # restored
    assert sorted(traces.bodies) == [(0, 512), (1, 512)]
    assert traces.bodies[(0, 512)].slot_set is None and traces.bodies[(1, 512)].slot_set == 0
    low, high = traces.arena
    # the arena: the bottom of the largest free block [160, 1024)
    assert (low, high) == (160 * mib, 224 * mib)
    assert traces._arena_filler is not None and dram.allocated[traces._arena_filler.id] == (low, high - low)
    # the trace buffers at the top (headroom), every other filler released
    buffers = sorted(dram.allocated[buffer] for buffer, _hwm in dram.traces.values())
    assert buffers == [(1022 * mib, mib), (1023 * mib, mib)]
    assert all(hwm <= high for _buffer, hwm in dram.traces.values())
    assert traces.stats["trace_bytes_per_bank"] == 2 * mib
    traces.release()
    assert dram.traces == {}


def test_padded_bodies_and_the_persistent_padding(monkeypatch) -> None:
    """Q4c: a padded slab pass of a form with padded bodies takes its layer's padded body and the form's persistent
    padding, refilled with the pass's real rows (a view the pass may 'deallocate' without freeing it)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module

    log = []
    traces, form = _traces(monkeypatch, log)
    traces.padded_bodies = {(0, 512): module._Body(0, 512, 9, None)}
    traces.paddings = {512: "persistent-512"}
    refills = []
    monkeypatch.setattr(gdn_module, "refill_rows_padding", lambda padding, real: refills.append((padding, real)) or real)

    def item(rows=512, real=512, state=form, kind="slab"):
        return SimpleNamespace(kind=kind, rows=rows, real_rows=real, padded=real < rows, chunk_state=state)

    assert traces.body(0, item(real=384)).trace_id == 9
    assert traces.body(2, item(real=384)) is None  # no padded body for that layer (e.g. the PLE layer)
    assert traces.body(0, item()).trace_id == 7  # a full pass keeps the full body
    assert traces.covers(item(real=384)) and traces.covers(item())
    assert traces.padding_for(item(real=384)) == 384 and refills == [("persistent-512", 384)]
    assert traces.padding_for(item()) is None  # not padded
    assert traces.padding_for(item(real=384, state=SimpleNamespace(rows=512))) is None  # another chain's form
    assert traces.trace_ids() == [7, 8, 9]


def test_padded_traced_layers_skip_the_qsa_and_ple_layers() -> None:
    layers = [
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.GDN, ple=None),
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.GDN, ple="ple"),
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.QSA, ple=None),
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.GDN, ple=None),
    ]
    model = SimpleNamespace(layers=layers)
    assert module.traced_layers(model) == (0, 1, 3)
    assert module.padded_traced_layers(model) == (0, 3)


def test_start_bodies_serve_the_qsa_layers_at_position_zero(monkeypatch) -> None:
    """Q4c follow-up: a QSA layer's start body serves a slab pass of its form at position 0, full or padded, and its
    persistent RoPE rows take the pass's own rows (host-to-device copies); elsewhere the QSA layer stays eager."""

    log = []
    traces, form = _traces(monkeypatch, log)
    rope = SimpleNamespace(cos="cos-512", sin="sin-512", block_start_cos="bcos-512", block_start_sin="bsin-512")
    traces.start_bodies = {(1, 512): module._Body(1, 512, 11, None, True)}
    traces.start_inputs = {512: (rope, "scalar-0")}
    copies = []
    monkeypatch.setattr(module.ttnn, "copy_host_to_device_tensor", lambda host, device: copies.append((host, device)), raising=False)

    def item(position=0, rows=512, real=512, state=form, kind="slab"):
        return SimpleNamespace(
            kind=kind, rows=rows, real_rows=real, padded=real < rows, chunk_state=state, position=position
        )

    assert traces.body(1, item()).trace_id == 11 and traces.body(1, item()).start
    assert traces.body(1, item(real=384)).trace_id == 11  # padded alike: the QSA layer does not read the padding
    assert traces.body(1, item(position=512)) is None  # not the first pass: eager
    assert traces.body(0, item()).trace_id == 7  # the GDN layers keep their bodies at position 0
    assert traces.covers(item(position=0, real=384))
    assert traces.rope_for(item(), ["c", "s", "bc", "bs"]) is rope
    assert copies == [("c", "cos-512"), ("s", "sin-512"), ("bc", "bcos-512"), ("bs", "bsin-512")]
    assert traces.rope_for(item(position=512), ["c"]) is None and traces.rope_for_view(item(position=512)) is None
    assert traces.rope_for(item(state=SimpleNamespace(rows=512)), ["c"]) is None  # another chain's form
    assert traces.rope_for_view(item()) is rope
    assert 11 in traces.trace_ids()


def test_start_traced_layers_are_the_qsa_layers() -> None:
    layers = [
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.GDN, ple=None),
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.QSA, ple=None),
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.GDN, ple="ple"),
        SimpleNamespace(layer_type=Qwen38TTNNLayerType.QSA, ple=None),
    ]
    assert module.start_traced_layers(SimpleNamespace(layers=layers)) == (1, 3)
