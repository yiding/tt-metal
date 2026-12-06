# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Traced slab layer bodies of the layer-major streamed prefill (W25; [[2026-11-23 - q38fn slab traces]], design
[[2026-11-23 - q38fn prefill traces]]).

The streamed prefill (``streamed_prefill.py``) enqueues every (decoder layer, pass) eagerly: ~500 programs per layer
and 2048-row slab, ~61 us of host time each. A captured body replaces them with one trace replay. The unit is one
trace per (decoder layer, non-padded slab form), captured once at the chain's open (after the warm passes, before the
decode captures). Per (layer, pass) the driver copies the pass's held residual rows into the form's fixed ``io``
buffer, replays, and copies ``io`` back (two programs instead of hundreds).

What a body binds, and why each is fixed:

* the residual rows through ``io`` (one per form; the body clones it, runs the layer, copies the result back);
* the layer's generic state and the form's chunk state (allocated once by the chain);
* the PLE layer's ``form.ple_rows`` (host-written before each pass's layer-1 work, as the eager path does);
* the MoE's experts: a resident layer's slots, or for an offloaded layer one of the streamer's two slot sets. The
  streamer's set of the k-th offloaded layer is ``(first_set + k) % 2`` and ``first_set`` alternates per group, so a
  traced prefill **pins** ``first_set = 0`` (``Qwen38BF4PrefillStreamer.begin(first_set=0)``) and each body is captured
  with set ``k % 2``; the upload of an offloaded layer is staged (``streamer.stage``) before its first replay, so no
  upload or event lands inside a body.

Which bodies: the GDN layers and the PLE layer (``traced_layers``). The QSA layers stay eager: their slab selection
runs at a width bucket picked per pass on the host (W24's position-bounded selection), so one trace per (layer, form)
would be one per (layer, form, bucket).

Padded bodies (Q4c, [[2026-12-06 - q4a3b q4c short prompt prefill]]): a padded slab pass (rows past the prompt: the
short prompts' one pass) takes its own body per (GDN layer, form), captured on a **persistent padding** per form
(``gdn.build_rows_padding(rows_word=True)``). Per padded pass the driver writes the pass's images into it
(:meth:`padding_for`: host-to-device copies, no program) and every layer of the pass, traced or eager, reads it. The
padding's tensors are the masks and history selects the eager path uploads per pass, plus ``real`` as a device word
that the GDN slab body's pre program reads (``gdn_pre_rows`` ``GDN_ROWS_WORD``) instead of a runtime arg; nothing
else of a GDN layer's padded body depends on ``real`` on the host. The PLE layer's padded body does (``ple_slab``
skips the blocks past ``real``), so it stays eager, as do the QSA layers.

Start bodies (Q4c follow-up): a QSA layer's slab pass at position 0 (the first pass of every prompt; a short prompt's
only one) takes a body per (QSA layer, form), full or padded alike (the QSA layer does not read the padding). At
position 0 everything the QSA body reads on the host is fixed per form: the score width (``slab_score_blocks(0, rows)``)
and the sparse SDPA's ``kv_valid_rows`` hint (``rows``). Its device inputs are persistent per form: the position
scalar (0) and the RoPE rows, which the driver writes per pass (:meth:`rope_for`: host-to-device copies of the pass's
own rows, so image positions stay right). The chunk inputs (``derive_qsa_chunk_inputs``) are derived inside the body.
A paged cache's page table is a device tensor (the writes and reads go through it); the SDPA's L1 staging window hint
from the host page row is baked at capture, which only costs speed when stale (the op does not hash it).

Row groups (T4) are unchanged by the bodies: a body replaces only a pass that runs alone (a unit of one pass), so a
long prompt's full-size slabs still run in their row groups and a short prompt's single slab is replayed.

DRAM. A replay writes its intermediates where the capture put them. The captures run with every free DRAM block filled
except an **arena** at the bottom of the largest free block (where the bodies' intermediates go) and a **headroom** at
its top (where the trace buffers go, top down; tt-metal requires them above every live trace's DRAM activity). After
the captures the arena stays **reserved by a filler for the chain's life**: nothing else is ever allocated there, so a
replay can only overwrite its own scratch. Both come out of the slab workspace the residency plan kept
(``hybrid.SLAB_WORKSPACE_BYTES_PER_DEVICE``); the resident layers do not change. A **sentinel** capture checks the
arena bound with tt-metal's own rule: with every free block filled except a slot right above the arena, an empty
trace's buffer lands in that slot, and tt-metal refuses it unless every live trace's DRAM high-water mark is below it,
i.e. unless no slab body spilled out of the arena.

Opt-in (measured, W25): after W23's one-call MoE the streamed prefill is device bound. At 32k (TP2, p150 x2) the
traced GDN / PLE bodies cut the host enqueue of those layers 9.25 -> 1.11 s, but their device time rose 13.70 -> 13.92 s
(the io copies) and TTFT went 21.28 -> 21.52 s; the host's savings are hidden behind the device. Off by default.
Re-measured after W26's fused slab kernels (W27, [[2026-11-23 - q38fn slab followup]]): still device bound. At 32k the
isolated GDN layers enqueue 6.75 s vs 9.12 s device (traced: 1.04 / 9.24 s), the QSA layers 5.51 vs 6.53 s; TTFT 32k
16.55 -> 16.79 s with traces, 262k build 32,760 / 131,063 / 249,991 16.74 / 70.31 / 146.10 -> 16.94 / 71.47 / 147.89 s.

``QWEN38_SLAB_TRACES`` (Q4c: on by default): unset / ``1`` every slab form's full and padded bodies; ``0`` off; or a
comma list of slab row counts (``512``). Unset, a capture that does not fit the DRAM left is skipped (the chain opens
without bodies, marked); set, it raises.
``QWEN38_SLAB_TRACE_ARENA_MIB`` / ``QWEN38_SLAB_TRACE_HEADROOM_MIB``: the arena and headroom per device.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.chunk_pipeline import (
    FILLER_PAGE_BYTES,
    allocate_filler,
    dram_allocated_blocks,
    dram_free_blocks,
    dram_num_banks,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

SLAB_TRACES_ENV = "QWEN38_SLAB_TRACES"
ARENA_ENV = "QWEN38_SLAB_TRACE_ARENA_MIB"
HEADROOM_ENV = "QWEN38_SLAB_TRACE_HEADROOM_MIB"
# Per device. The arena holds one body's intermediates at a time (the largest: a 2048-row slab body); the headroom every
# slab trace buffer (W24's probe: ~0.26 GB per device for all 48 layers and both forms before W23's one-call MoE).
DEFAULT_ARENA_BYTES_PER_DEVICE = 384 << 20
DEFAULT_HEADROOM_BYTES_PER_DEVICE = 320 << 20
# The sentinel's slot above the arena (per bank): holds the sentinel trace's buffer (one copy program).
SENTINEL_SLOT_BYTES_PER_BANK = 1 << 20
PLE_LAYER = 1


class Qwen38SlabTraceError(RuntimeError):
    pass


def slab_traces_env_set() -> bool:
    """Whether ``QWEN38_SLAB_TRACES`` is set (a capture that does not fit then raises instead of being skipped)."""

    return bool(os.environ.get(SLAB_TRACES_ENV, "").strip())


def slab_trace_rows_from_env(available: Sequence[int]) -> tuple[int, ...]:
    """The slab forms to trace, full and padded bodies (``QWEN38_SLAB_TRACES``): unset / ``1`` all of ``available``
    (the default since Q4c: see the module docstring), ``0`` none, else a comma list of row counts (each must be
    available)."""

    value = os.environ.get(SLAB_TRACES_ENV, "").strip().lower()
    available = tuple(sorted({int(rows) for rows in available}, reverse=True))
    if value in ("0", "off", "false", "no"):
        return ()
    if value in ("", "1", "on", "true", "yes", "all"):
        return available
    try:
        chosen = {int(part) for part in value.replace(" ", "").split(",") if part}
    except ValueError as error:
        raise ValueError(f"{SLAB_TRACES_ENV} must be 0, 1 or a comma list of slab row counts, got {value!r}") from error
    if not chosen or not chosen <= set(available):
        raise ValueError(f"{SLAB_TRACES_ENV}={value!r}: the chain's slab forms are {list(available)}")
    return tuple(rows for rows in available if rows in chosen)


def _mib_env(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    mib = float(value)
    if mib <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return int(mib * (1 << 20))


def traced_layers(model) -> tuple[int, ...]:
    """The decoder layers whose slab bodies are traced: every non-QSA layer (the GDN layers and the PLE layer)."""

    return tuple(index for index, layer in enumerate(model.layers) if layer.layer_type is not Qwen38TTNNLayerType.QSA)


def padded_traced_layers(model) -> tuple[int, ...]:
    """The decoder layers whose padded slab bodies are traced: the GDN layers (:func:`traced_layers` without the PLE
    layer, whose padded body skips blocks by ``real`` on the host)."""

    return tuple(index for index in traced_layers(model) if getattr(model.layers[index], "ple", None) is None)


def start_traced_layers(model) -> tuple[int, ...]:
    """The decoder layers whose position-0 slab bodies are traced (start bodies): the QSA layers."""

    return tuple(index for index, layer in enumerate(model.layers) if layer.layer_type is Qwen38TTNNLayerType.QSA)


def offloaded_slot_sets(keys: Sequence[tuple[str, int]], resident: frozenset) -> dict[tuple[str, int], int]:
    """The slot set of each offloaded key with the streamer's ``first_set`` pinned to 0: ``rank % 2`` in ``keys``'
    order (``Qwen38BF4PrefillStreamer.begin``'s rule)."""

    offloaded = [tuple(key) for key in keys if tuple(key) not in resident]
    return {key: rank % 2 for rank, key in enumerate(offloaded)}


def _position(item) -> int:
    """A pass's start position (-1 when it has none: a start body never serves it)."""

    position = getattr(item, "position", None)
    return -1 if position is None else int(position)


class _PinnedExperts:
    """A layer's expert seam while its body is captured: a resident layer's slots from the streamer's resident owner,
    an offloaded layer's from its pinned slot set; no upload, no event."""

    def __init__(self, streamer, slot_sets: dict[tuple[str, int], int]) -> None:
        self.streamer = streamer
        self.slot_sets = slot_sets

    @contextmanager
    def layer(self, layer_index: int, *, namespace: str = "backbone"):
        key = (namespace, layer_index)
        if key in self.streamer.resident_keys():
            with self.streamer.resident.layer(layer_index, namespace=namespace) as packed:
                yield packed
            return
        if key not in self.slot_sets:
            raise Qwen38SlabTraceError(f"slab trace capture: layer {key} is neither resident nor in the streamed keys")
        yield self.streamer.slot_sets[self.slot_sets[key]]


@dataclass
class _Body:
    layer_index: int
    rows: int
    trace_id: Any
    slot_set: int | None  # the pinned slot set of an offloaded layer; None when resident
    start: bool = False  # a QSA start body (position 0 only)


class _Placer:
    """Fillers placed at exact DRAM addresses (the allocator places buffers first fit from the bottom, as
    ``chunk_pipeline.Qwen38DramRegions`` relies on); addresses are the allocator view's (per bank)."""

    def __init__(self, mesh) -> None:
        self.mesh = mesh
        self.banks = dram_num_banks(mesh)
        before = dram_allocated_blocks(mesh)
        probe = allocate_filler(mesh, FILLER_PAGE_BYTES, self.banks)
        try:
            added = sorted(dram_allocated_blocks(mesh) - before)
            if len(added) != 1:
                raise Qwen38SlabTraceError(f"a probe buffer shows as DRAM blocks {added[:4]}")
            self.offset = int(probe.buffer_address()) - added[0][0]
        finally:
            ttnn.deallocate(probe)

    def place(self, start: int, size: int):
        filler = allocate_filler(self.mesh, size, self.banks)
        actual = int(filler.buffer_address()) - self.offset
        if actual != start:
            ttnn.deallocate(filler)
            raise Qwen38SlabTraceError(
                f"a {size} B filler landed at {actual}, not {start}: the DRAM allocator is not first fit from the bottom"
            )
        return filler

    def fill(self, pieces: Sequence[tuple[int, int]]) -> list:
        """One filler per ``(start, size)`` piece, placed in ascending address order (each piece a whole free block or
        a part of one whose lower parts are placed first)."""

        fillers = []
        try:
            for start, size in sorted(pieces):
                fillers.append(self.place(start, size))
        except BaseException:
            for filler in fillers:
                ttnn.deallocate(filler)
            raise
        return fillers


class Qwen38SlabTraces:
    """The captured slab bodies of one chain (see the module docstring): :meth:`capture` at open, :meth:`body` /
    :meth:`replay` from the streamed prefill, :meth:`release` at close."""

    def __init__(self, mesh, model, state, streamer) -> None:
        self.mesh = mesh
        self.model = model
        self.state = state
        self.streamer = streamer
        self.io: dict[int, Any] = {}
        self.forms: dict[int, Any] = {}
        self.bodies: dict[tuple[int, int], _Body] = {}
        # Q4c: the padded bodies, (layer, form rows) -> body, and each padded form's persistent padding
        self.padded_bodies: dict[tuple[int, int], _Body] = {}
        self.paddings: dict[int, Any] = {}
        # start bodies: (QSA layer, form rows) -> body, and each start form's persistent (RoPE rows, position scalar)
        self.start_bodies: dict[tuple[int, int], _Body] = {}
        self.start_inputs: dict[int, tuple[Any, Any]] = {}
        self.slot_sets: dict[tuple[str, int], int] = {}
        self.arena: tuple[int, int] | None = None  # (low, high) per bank, allocator view addresses
        self._arena_filler = None
        self.stats: dict[str, Any] = {}
        self.replays = 0
        self.released = False

    # ------------------------------------------------------------------ capture

    @classmethod
    def capture(
        cls,
        model,
        mesh,
        state,
        slab_state,
        streamer,
        *,
        keys: Sequence[tuple[str, int]],
        rows: Sequence[int] | None = None,
        padded_rows: Sequence[int] = (),
        layers: Sequence[int] | None = None,
        padded_layers: Sequence[int] | None = None,
        start_rows: Sequence[int] = (),
        start_layers: Sequence[int] | None = None,
        arena_bytes_per_device: int | None = None,
        headroom_bytes_per_device: int | None = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        sample: bool = False,
    ) -> "Qwen38SlabTraces":
        """Capture every (layer in ``layers``, slab form of ``rows``) body (defaults: :func:`traced_layers`, every
        form of ``slab_state``) and every padded (layer in ``padded_layers``, form of ``padded_rows``) body (defaults:
        :func:`padded_traced_layers`, no form). A padded form's rows-word programs are compiled first by one eager
        padded body of its first padded layer: that layer's state is advanced, so the caller resets the chain's state
        after the capture. ``keys`` is the streamed prefill's MoE key order (backbone, then the MTP layer when
        drafting): it fixes the offloaded layers' pinned slot sets. The program cache must already hold every
        program of the bodies (the open's streamed warm); misses are forbidden while capturing. ``sample`` records the
        arena's highest allocated byte seen at each deallocation inside the captures (a lower bound of its use)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import _slab_forms

        traces = cls(mesh, model, state, streamer)
        all_forms = _slab_forms(slab_state)
        forms = [form for form in all_forms if rows is None or int(form.rows) in set(rows)]
        padded_forms = [form for form in all_forms if int(form.rows) in {int(count) for count in padded_rows}]
        start_forms = [form for form in all_forms if int(form.rows) in {int(count) for count in start_rows}]
        if not forms and not padded_forms and not start_forms:
            return traces
        start_layers = tuple(start_traced_layers(model) if start_layers is None else start_layers) if start_forms else ()
        if any(model.layers[index].layer_type is not Qwen38TTNNLayerType.QSA for index in start_layers):
            raise Qwen38SlabTraceError("start bodies are QSA layers' (the other layers' bodies serve every position)")
        layers = tuple(traced_layers(model) if layers is None else layers)
        if not padded_forms:
            padded_layers = ()
        padded_layers = tuple(padded_traced_layers(model) if padded_layers is None else padded_layers)
        if any(model.layers[index].layer_type is Qwen38TTNNLayerType.QSA for index in layers + padded_layers):
            raise Qwen38SlabTraceError("the QSA layers' slab bodies are not traced (their selection width is per pass)")
        if any(getattr(model.layers[index], "ple", None) is not None for index in padded_layers):
            raise Qwen38SlabTraceError("the PLE layer's padded body is not traced (it skips blocks by real rows)")
        arena_bytes = _mib_env(ARENA_ENV, DEFAULT_ARENA_BYTES_PER_DEVICE) if arena_bytes_per_device is None else int(
            arena_bytes_per_device
        )
        headroom_bytes = (
            _mib_env(HEADROOM_ENV, DEFAULT_HEADROOM_BYTES_PER_DEVICE)
            if headroom_bytes_per_device is None
            else int(headroom_bytes_per_device)
        )
        traces.slot_sets = offloaded_slot_sets(keys, streamer.resident_keys())
        started = clock_ns()
        dram = ttnn.DRAM_MEMORY_CONFIG
        try:
            for form in {id(form): form for form in forms + padded_forms + start_forms}.values():
                count = int(form.rows)
                traces.forms[count] = form
                # the form's residual rows as the embedding makes them (spec and mesh topology of a pass's rows)
                traces.io[count] = model._embed_residual_rows_from_device_token(
                    form.token_row, feature_rows=form.feature_rows.tensor
                )
                # the body's own programs outside the layer (the clone and the copy back), compiled here
                scratch = ttnn.clone(traces.io[count], memory_config=dram)
                ttnn.copy(scratch, traces.io[count])
                ttnn.deallocate(scratch)
            for form in padded_forms if padded_layers else ():
                traces._warm_padded(form, padded_layers[0])
            for form in start_forms if start_layers else ():
                traces._warm_start(form, start_layers[0])
            sentinel_pair = (traces._small(), traces._small())
            ttnn.copy(sentinel_pair[0], sentinel_pair[1])  # the sentinel's program
            ttnn.synchronize_device(mesh)
            plan = [(form, layers, "full") for form in forms]
            plan += [(form, padded_layers, "padded") for form in padded_forms if padded_layers]
            plan += [(form, start_layers, "start") for form in start_forms if start_layers]
            traces._capture_all(plan, arena_bytes, headroom_bytes, sentinel_pair, sample=sample)
            for tensor in sentinel_pair:
                ttnn.deallocate(tensor)
        except BaseException:
            traces.release()
            raise
        traces.stats["capture_ms"] = round((clock_ns() - started) / 1e6, 1)
        return traces

    def _warm_padded(self, form, index: int) -> None:
        """The form's persistent padding (built for ``rows - 32`` real rows; every pass refills it), and one eager
        padded body of layer ``index`` on it: compiles the programs only the rows word adds (the capture forbids
        misses). Advances that layer's state (see :meth:`capture`)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import CHUNK_SIZE, build_rows_padding

        count = int(form.rows)
        self.paddings[count] = build_rows_padding(self.mesh, count - CHUNK_SIZE, count, rows_word=True)
        layer = self.model.layers[index]
        original = layer.expert_streamer
        layer.expert_streamer = _PinnedExperts(self.streamer, self.slot_sets)
        try:
            self._body(index, form, self.paddings[count])
        finally:
            layer.expert_streamer = original

    def _warm_start(self, form, index: int) -> None:
        """The form's persistent start inputs (RoPE rows of positions 0 .. rows - 1, position scalar 0), and one eager
        start body of layer ``index`` on them: compiles the position-0 programs before the capture (which forbids
        misses). Advances that layer's state (see :meth:`capture`)."""

        import torch

        from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs
        from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import _scalar_uint32

        count = int(form.rows)
        positions = torch.arange(count, dtype=torch.int64).reshape(1, -1).expand(3, -1)
        hosts = self.model.chunk_rope_host_rows(form, positions)
        ropes = [ttnn.to_device(host, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) for host in hosts]
        self.start_inputs[count] = (Qwen38TTNNRoPEInputs(None, *ropes), _scalar_uint32(self.mesh, 0))
        layer = self.model.layers[index]
        original = layer.expert_streamer
        layer.expert_streamer = _PinnedExperts(self.streamer, self.slot_sets)
        try:
            self._body(index, form, start=True)
        finally:
            layer.expert_streamer = original

    def _small(self):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def _capture_all(self, plan, arena_bytes, headroom_bytes, sentinel_pair, *, sample: bool) -> None:
        """``plan``: ``(form, layers, kind)`` triples (kind ``full`` / ``padded`` / ``start``), captured in order."""

        mesh = self.mesh
        placer = _Placer(mesh)
        banks = placer.banks
        unit = FILLER_PAGE_BYTES
        arena = -(-int(arena_bytes) // (banks * unit)) * unit
        headroom = -(-int(headroom_bytes) // (banks * unit)) * unit
        slot = SENTINEL_SLOT_BYTES_PER_BANK
        free = dram_free_blocks(mesh)
        if not free:
            raise Qwen38SlabTraceError("no free DRAM for the slab traces")
        base, size = max(free, key=lambda block: (block[1], block[0]))
        top = base + size
        if size < arena + slot + headroom + unit:
            raise Qwen38SlabTraceError(
                f"the largest free DRAM block holds {size} B per bank: the slab traces' arena ({arena}), sentinel slot "
                f"({slot}) and headroom ({headroom}) need more"
            )
        middle = (base + arena + slot, top - headroom - (base + arena + slot))
        pieces = [block for block in free if block[0] != base] + [
            (base, arena),
            (base + arena, slot),
            middle,
            (top - headroom, headroom),
        ]
        fillers = dict(zip(sorted(pieces), placer.fill(pieces)))
        arena_temp = fillers.pop((base, arena))
        headroom_temp = fillers.pop((top - headroom, headroom))
        slot_filler = fillers.pop((base + arena, slot))
        ttnn.deallocate(arena_temp)
        ttnn.deallocate(headroom_temp)
        self.arena = (base, base + arena)
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        allocated_before = int(view.total_bytes_allocated_per_bank)
        highest = [0]
        original_deallocate = ttnn.deallocate

        def sampling_deallocate(*args, **kwargs):
            blocks = [block for block in dram_allocated_blocks(mesh) if base <= block[0] < base + arena]
            highest[0] = max([highest[0]] + [start + length - base for start, length in blocks])
            return original_deallocate(*args, **kwargs)

        set_misses = getattr(mesh, "set_program_cache_misses_allowed", None)
        layer_objects = self.model.layers
        try:
            if callable(set_misses):
                set_misses(False)
            for form, layers, kind in plan:
                count = int(form.rows)
                padding = self.paddings[count] if kind == "padded" else None
                for index in layers:
                    layer = layer_objects[index]
                    key = (layer.namespace.value, layer.layer_index)
                    original = layer.expert_streamer
                    layer.expert_streamer = _PinnedExperts(self.streamer, self.slot_sets)
                    if sample:
                        ttnn.deallocate = sampling_deallocate
                    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
                    try:
                        self._body(index, form, padding, start=kind == "start")
                    finally:
                        ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
                        ttnn.deallocate = original_deallocate
                        layer.expert_streamer = original
                    target = {"full": self.bodies, "padded": self.padded_bodies, "start": self.start_bodies}[kind]
                    target[(index, count)] = _Body(index, count, trace_id, self.slot_sets.get(key), kind == "start")
            view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
            trace_bytes_per_bank = int(view.total_bytes_allocated_per_bank) - allocated_before
            # the sentinel: every free block filled except the slot right above the arena
            rest = placer.fill(dram_free_blocks(mesh))
            try:
                ttnn.deallocate(slot_filler)
                slot_filler = None
                if [block[0] for block in dram_free_blocks(mesh)] != [base + arena]:
                    raise Qwen38SlabTraceError(f"the sentinel slot is not the only free block: {dram_free_blocks(mesh)[:4]}")
                sentinel = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    ttnn.copy(sentinel_pair[0], sentinel_pair[1])
                finally:
                    try:
                        ttnn.end_trace_capture(mesh, sentinel, cq_id=0)
                    except RuntimeError as error:
                        raise Qwen38SlabTraceError(
                            f"a slab body's DRAM activity left the arena ({arena} B per bank; raise {ARENA_ENV}): {error}"
                        ) from error
                ttnn.release_trace(mesh, sentinel)
            finally:
                # the arena's free block got one filler of exactly its size: kept for the chain's life
                arena_filler = None
                for filler in rest:
                    if arena_filler is None and int(filler.buffer_address()) - placer.offset == base:
                        arena_filler = filler
                        continue
                    ttnn.deallocate(filler)
                self._arena_filler = arena_filler
        finally:
            if callable(set_misses):
                set_misses(True)
            if slot_filler is not None:
                ttnn.deallocate(slot_filler)
            for filler in fillers.values():
                ttnn.deallocate(filler)
        if self._arena_filler is None:
            raise Qwen38SlabTraceError("the arena's filler was not placed at the arena")
        self.stats.update(
            {
                "forms": sorted({int(form.rows) for form, _layers, kind in plan if kind == "full"}, reverse=True),
                "padded_forms": sorted({int(form.rows) for form, _layers, kind in plan if kind == "padded"}, reverse=True),
                "start_forms": sorted({int(form.rows) for form, _layers, kind in plan if kind == "start"}, reverse=True),
                "layers": max([len(layers) for _form, layers, kind in plan if kind == "full"] or [0]),
                "padded_layers": max([len(layers) for _form, layers, kind in plan if kind == "padded"] or [0]),
                "start_layers": max([len(layers) for _form, layers, kind in plan if kind == "start"] or [0]),
                "bodies": len(self.bodies),
                "padded_bodies": len(self.padded_bodies),
                "start_bodies": len(self.start_bodies),
                "arena_bytes_per_bank": arena,
                "headroom_bytes_per_bank": headroom,
                "trace_bytes_per_bank": trace_bytes_per_bank,
                "arena": [base, base + arena],
                "arena_sampled_peak_bytes_per_bank": highest[0] if sample else None,
            }
        )

    def _body(self, index: int, form, padding=None, *, start: bool = False) -> None:
        layer = self.model.layers[index]
        count = int(form.rows)
        io = self.io[count]
        rope = qsa_chunk = constants = None
        if start:
            from types import SimpleNamespace

            from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
            from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import _score_blocks

            rope, scalar = self.start_inputs[count]
            constants = form.qsa_chunk_constants
            # the eager pass's chunk inputs at position 0 (streamed_prefill._run_group): score width and SDPA hint
            qsa_chunk = qsa_module.derive_qsa_chunk_inputs(
                scalar,
                self.model.qsa_position_constants,
                constants,
                score_blocks=_score_blocks(self.model, SimpleNamespace(kind="slab", position=0, rows=count)),
                kv_valid_rows=count,
            )
        rows = ttnn.clone(io, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out = layer.forward_chunk_generic(
            rows,
            self.state.layers[index],
            form.layers[index],
            prepared_ple_rows=form.ple_rows if index == PLE_LAYER else None,
            rope_rows=rope,
            qsa_chunk=qsa_chunk,
            qsa_chunk_constants=constants,
            selectors=None,
            padding=padding,
        )
        if qsa_chunk is not None:
            qsa_chunk.deallocate()
        ttnn.copy(out, io)
        ttnn.deallocate(out)

    # ------------------------------------------------------------------ replay

    def body(self, layer_index: int, item) -> _Body | None:
        """The captured body for this (layer, pass): a slab pass of a traced form on this chain's state, full or (its
        padding from :meth:`padding_for`) padded, else None (eager)."""

        if self.released or item.kind != "slab":
            return None
        if self.forms.get(int(item.rows)) is not item.chunk_state:
            return None
        if _position(item) == 0:
            start = self.start_bodies.get((layer_index, int(item.rows)))
            if start is not None:
                return start
        bodies = self.padded_bodies if item.padded else self.bodies
        return bodies.get((layer_index, int(item.rows)))

    def covers(self, item) -> bool:
        """Whether some layer of this pass has a body (the streamed driver pins the streamer's first slot set then)."""

        if self.released or item.kind != "slab" or self.forms.get(int(item.rows)) is not item.chunk_state:
            return False
        bodies = self.padded_bodies if item.padded else self.bodies
        if any(rows == int(item.rows) for _layer, rows in bodies):
            return True
        return _position(item) == 0 and any(rows == int(item.rows) for _layer, rows in self.start_bodies)

    def padding_for(self, item):
        """A padded pass of a form with padded bodies: its padding, written into the form's persistent one (a view,
        not owned: its ``deallocate`` is a no-op); else None (the caller builds the per-pass padding)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import refill_rows_padding

        if self.released or not item.padded or item.kind != "slab":
            return None
        padding = self.paddings.get(int(item.rows))
        if padding is None or self.forms.get(int(item.rows)) is not item.chunk_state:
            return None
        return refill_rows_padding(padding, int(item.real_rows))

    def rope_for(self, item, host_rope_rows):
        """A position-0 slab pass of a form with start bodies: its RoPE rows written into the form's persistent ones
        (host-to-device copies; the eager layers of the pass read them too), else None (the caller uploads its own)."""

        if self.released or item.kind != "slab" or _position(item) != 0:
            return None
        inputs = self.start_inputs.get(int(item.rows))
        if inputs is None or self.forms.get(int(item.rows)) is not item.chunk_state:
            return None
        rope = inputs[0]
        tensors = [rope.cos, rope.sin, rope.block_start_cos, rope.block_start_sin][: len(host_rope_rows)]
        if any(tensor is None for tensor in tensors):
            raise Qwen38SlabTraceError(f"a pass has {len(host_rope_rows)} RoPE rows, the start inputs {len(tensors)}")
        for host, device in zip(host_rope_rows, tensors):
            ttnn.copy_host_to_device_tensor(host, device)
        return rope

    def rope_for_view(self, item):
        """The persistent RoPE rows :meth:`rope_for` writes for this pass (no copy), else None."""

        if self.released or item.kind != "slab" or _position(item) != 0:
            return None
        inputs = self.start_inputs.get(int(item.rows))
        if inputs is None or self.forms.get(int(item.rows)) is not item.chunk_state:
            return None
        return inputs[0]

    def replay(self, body: _Body, residual):
        """The pass's residual rows (held between layers) through the body, in place: copy in, replay, copy out.
        Returns ``residual`` (now the layer's output rows)."""

        io = self.io[body.rows]
        ttnn.copy(residual, io)
        ttnn._ttnn_execute_trace(self.mesh, body.trace_id, cq_id=0, blocking=False)
        ttnn.copy(io, residual)
        self.replays += 1
        return residual

    def trace_ids(self) -> list:
        return [
            body.trace_id
            for body in (*self.bodies.values(), *self.padded_bodies.values(), *self.start_bodies.values())
        ]

    # ------------------------------------------------------------------ lifetime

    def release(self) -> None:
        if self.released:
            return
        for body in (*self.bodies.values(), *self.padded_bodies.values(), *self.start_bodies.values()):
            ttnn.release_trace(self.mesh, body.trace_id)
        self.bodies = {}
        self.padded_bodies = {}
        self.start_bodies = {}
        for rope, scalar in self.start_inputs.values():
            rope.deallocate()
            ttnn.deallocate(scalar)
        self.start_inputs = {}
        for padding in self.paddings.values():
            padding.deallocate()
        self.paddings = {}
        for tensor in self.io.values():
            ttnn.deallocate(tensor)
        self.io = {}
        if self._arena_filler is not None:
            ttnn.deallocate(self._arena_filler)
            self._arena_filler = None
        self.released = True

    def summary(self) -> dict[str, Any]:
        return {**self.stats, "replays": self.replays, "released": self.released}


__all__ = [
    "ARENA_ENV",
    "DEFAULT_ARENA_BYTES_PER_DEVICE",
    "DEFAULT_HEADROOM_BYTES_PER_DEVICE",
    "HEADROOM_ENV",
    "SLAB_TRACES_ENV",
    "Qwen38SlabTraceError",
    "Qwen38SlabTraces",
    "offloaded_slot_sets",
    "padded_traced_layers",
    "slab_trace_rows_from_env",
    "slab_traces_env_set",
    "start_traced_layers",
    "traced_layers",
]
