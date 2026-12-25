# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Thin layer over ``ttnn.generic_op`` for this model's fused decode kernels.

A fused kernel is one program: kernel sources under ``ttnn/fused/<name>/kernels/*.cpp`` (paths relative to the
repository root), circular buffers, semaphores and per-core runtime args described from Python, run with
``run_program``.

Rows contract: every decode activation is one 32-row tile with ``rows`` valid rows (1 for decode, up to 32 for lanes
and MTP verify); ``rows_of`` reads and checks it.  A kernel takes the padded tile and produces only the valid rows.

generic_op leaves each output with its allocation's default placement, so a builder declares its outputs' placements
with ``program_meta`` and ``run_program`` stamps them after the launch.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import ttnn

TILE = ttnn.TILE_SIZE
FACE = 16
ROWS_MAX = TILE
CB_COUNT = (
    64  # NUM_CIRCULAR_BUFFERS, the maximum over architectures; the JIT wants unpack_to_dest_mode at least that long
)
REPO_ROOT = Path(__file__).resolve().parents[6]
KERNEL_ROOT = "models/demos/blackhole/qwen38_flash_next/ttnn/fused"
ELEMENT_BYTES = {ttnn.bfloat16: 2, ttnn.uint16: 2, ttnn.float32: 4, ttnn.uint32: 4, ttnn.int32: 4}
TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.uint16: 2048,
    ttnn.float32: 4096,
    ttnn.uint32: 4096,
    ttnn.int32: 4096,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
}


def kernel_source(name: str, file: str) -> str:
    """``ttnn/fused/<name>/kernels/<file>`` relative to the repository root; the file must exist."""

    relative = f"{KERNEL_ROOT}/{name}/kernels/{file}"
    if not (REPO_ROOT / relative).is_file():
        raise FileNotFoundError(f"fused kernel source {relative} is absent under {REPO_ROOT}")
    return relative


def _padded_shape(tensor) -> tuple[int, ...]:
    return tuple(getattr(tensor, "padded_shape", tensor.shape))


def is_row_tile(tensor) -> bool:
    """Whether ``tensor`` is one row tile ``[1, 1, rows, W]`` with ``1 <= rows <= ROWS_MAX`` padded to ``TILE`` rows.

    The fused programs' input contract as a predicate, so a dispatcher can take the composed chain instead of
    raising."""

    shape, padded = tuple(tensor.shape), _padded_shape(tensor)
    return len(shape) == 4 and shape[:2] == (1, 1) and 1 <= shape[-2] <= ROWS_MAX and padded[-2] == TILE


def is_tile_width(tensor, width: int | None = None) -> bool:
    """Whether the last dimension is whole tiles, unpadded, and (when given) exactly ``width``."""

    actual, padded = tensor.shape[-1], _padded_shape(tensor)[-1]
    return actual % TILE == 0 and padded == actual and (width is None or actual == width)


def rows_of(tensor) -> int:
    """The valid rows of one row tile ``[1, 1, rows, W]`` (padded to 32 rows); rejects any other shape."""

    if not is_row_tile(tensor):
        raise ValueError(
            f"expected one row tile [1, 1, 1..{ROWS_MAX}, W] padded to {TILE} rows, got {tuple(tensor.shape)} padded "
            f"{_padded_shape(tensor)}"
        )
    return tensor.shape[-2]


def tile_width_of(tensor) -> int:
    """The width of a tensor whose last dimension is whole tiles."""

    if not is_tile_width(tensor):
        raise ValueError(f"expected a width of whole tiles, got {tensor.shape[-1]} padded {_padded_shape(tensor)[-1]}")
    return tensor.shape[-1]


@dataclass(frozen=True)
class CoreWork:
    core: ttnn.CoreCoord
    start: int
    count: int


def split_work(units: int, mesh, cores: int | None = None) -> list[CoreWork]:
    """``units`` work items over the compute grid in linear core order, as evenly as possible; cores with work only.

    ``cores`` caps the core count below one unit per core."""

    grid = mesh.compute_with_storage_grid_size()
    if units <= 0:
        raise ValueError(f"nothing to split: {units} units")
    most = min(units, grid.x * grid.y)
    cores = most if cores is None else cores
    if not 1 <= cores <= most:
        raise ValueError(f"cannot split {units} units over {cores} cores (grid {grid.x}x{grid.y})")
    base, extra = divmod(units, cores)
    work, start = [], 0
    for i in range(cores):
        count = base + (1 if i < extra else 0)
        work.append(CoreWork(ttnn.CoreCoord(i // grid.y, i % grid.y), start, count))
        start += count
    return work


def core_set(work: Iterable[CoreWork]) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(w.core, w.core) for w in work])


def core_rectangle(work: Sequence[CoreWork], mesh=None) -> ttnn.CoreRangeSet:
    """The cores of ``work`` as few CoreRanges: one range when they fill a rectangle; with ``mesh``, the whole columns
    plus the partial one; otherwise the per-core set.

    Dispatch multicasts the binaries once per range, so fewer ranges launch faster."""

    cores = {(w.core.x, w.core.y) for w in work}
    xs, ys = sorted({x for x, _ in cores}), sorted({y for _, y in cores})
    if cores and len(cores) == len(xs) * len(ys) and all((x, y) in cores for x in xs for y in ys):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(xs[0], ys[0]), ttnn.CoreCoord(xs[-1], ys[-1]))])
    if mesh is not None and work:
        grid = mesh.compute_with_storage_grid_size()
        if [(w.core.x, w.core.y) for w in work] == [(i // grid.y, i % grid.y) for i in range(len(work))]:
            columns, rest = divmod(len(work), grid.y)
            ranges = []
            if columns:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, grid.y - 1)))
            if rest:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(columns, 0), ttnn.CoreCoord(columns, rest - 1)))
            return ttnn.CoreRangeSet(ranges)
    return core_set(work)


def cell_rectangles(cells: Iterable[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """An exact, non-overlapping cover of the logical cells ``(x, y)`` by rectangles ``(x0, y0, x1, y1)`` (inclusive),
    greedy in (x, y) order: from each uncovered cell the longest run up in y, then as many whole such columns right in
    x as are all uncovered cells. Duplicates are ignored."""

    left = set((int(x), int(y)) for x, y in cells)
    rectangles = []
    for x, y in sorted(left):
        if (x, y) not in left:
            continue
        y1 = y
        while (x, y1 + 1) in left:
            y1 += 1
        x1 = x
        while all((x1 + 1, yy) in left for yy in range(y, y1 + 1)):
            x1 += 1
        for xx in range(x, x1 + 1):
            for yy in range(y, y1 + 1):
                left.discard((xx, yy))
        rectangles.append((x, y, x1, y1))
    return rectangles


def cells_to_ranges(cores: Iterable) -> ttnn.CoreRangeSet:
    """The cores (``ttnn.CoreCoord``s) as few CoreRanges (:func:`cell_rectangles`): the same core set as one range per
    core, launched faster since dispatch writes the binaries, CB and semaphore configs once per range (dg9: the
    rows_scan q/k form's 104 single-core ranges cost ~40 us per launch at the start of a B=1 trace segment)."""

    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))
            for x0, y0, x1, y1 in cell_rectangles((c.x, c.y) for c in cores)
        ]
    )


def tensor_accessor_args(tensor) -> list[int]:
    """The TensorAccessor compile-time args of a device tensor (the one place that asks ttnn; tests replace it)."""

    return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())


def accessor_args(tensor) -> list[int]:
    return tensor_accessor_args(tensor._tensor if type(tensor) is AddressProxy else tensor)


def cb_descriptor(index: int, dtype, page_bytes: int, pages: int, cores: ttnn.CoreRangeSet) -> ttnn.CBDescriptor:
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _named(named_compile_time_args) -> list[tuple[str, int]]:
    items = named_compile_time_args.items() if isinstance(named_compile_time_args, dict) else named_compile_time_args
    return [(str(name), int(value)) for name, value in items]


def _kernel(source, cores, compile_time_args, runtime_args, defines, config, named=()) -> ttnn.KernelDescriptor:
    """``named`` = named compile-time args (``get_named_compile_time_arg_val`` in the kernel), a dict or pairs.

    Inside a plan build (:class:`ProgramPlan`) a runtime arg may be a :class:`Slot`: it is built as 0 and recorded,
    and every launch of the plan writes its value in place."""

    slots = []
    try:
        values = [(core, [int(a) for a in args]) for core, args in runtime_args]
    except TypeError:
        values = []
        for core, args in runtime_args:
            words = []
            for index, a in enumerate(args):
                if type(a) is Slot:
                    slots.append((core, index, a))
                    words.append(0)
                else:
                    words.append(int(a))
            values.append((core, words))
        if not slots:
            raise
    kernel = ttnn.KernelDescriptor(
        kernel_source=source,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[int(a) for a in compile_time_args],
        named_compile_time_args=_named(named),
        defines=list(defines) + ([("GDN_ZONES", "1")] if os.environ.get("QWEN38_GDN_ZONES") == "1" else []),
        runtime_args=values,
        config=config,
    )
    if slots:
        if _recording is None:
            raise TypeError(f"{source}: a runtime-arg Slot outside a plan build")
        _recording[id(kernel)] = (kernel, slots)
    return kernel


def reader_kernel(source, cores, compile_time_args, runtime_args, defines=(), named=()) -> ttnn.KernelDescriptor:
    return _kernel(source, cores, compile_time_args, runtime_args, defines, ttnn.ReaderConfigDescriptor(), named)


def writer_kernel(source, cores, compile_time_args, runtime_args, defines=(), named=()) -> ttnn.KernelDescriptor:
    return _kernel(source, cores, compile_time_args, runtime_args, defines, ttnn.WriterConfigDescriptor(), named)


def compute_kernel(
    source,
    cores,
    compile_time_args,
    runtime_args=(),
    defines=(),
    named=(),
    *,
    fidelity=ttnn.MathFidelity.HiFi4,
    fp32_dest: bool = False,
    approx: bool = False,
    dst_full_sync: bool = False,
    bfp8_pack_precise: bool = False,
    unpack_to_dest_fp32: Sequence[int] = (),
) -> ttnn.KernelDescriptor:
    """``unpack_to_dest_fp32`` = the CB indices unpacked to DST as exact fp32; the other CBs keep the default."""

    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32_dest,
        dst_full_sync_en=dst_full_sync,
        bfp8_pack_precise=bfp8_pack_precise,
    )
    if unpack_to_dest_fp32:
        modes = [ttnn.UnpackToDestMode.Default] * CB_COUNT
        for cb in unpack_to_dest_fp32:
            modes[int(cb)] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
        )
        config.unpack_to_dest_mode = vector(modes) if vector else modes
    return _kernel(source, cores, compile_time_args, runtime_args, defines, config, named)


def semaphore_descriptor(id: int, cores: ttnn.CoreRangeSet, initial: int = 0) -> ttnn.SemaphoreDescriptor:
    return ttnn.SemaphoreDescriptor(id=id, core_ranges=cores, initial_value=initial)


def program_descriptor(kernels: Sequence, cbs: Sequence = (), semaphores: Sequence = ()) -> ttnn.ProgramDescriptor:
    """The ProgramDescriptor; inside a plan build the template :class:`ProgramPlan` keeps (the kernel objects with
    their recorded slots, the CBs and semaphores) instead."""

    if _recording is not None:
        return _Template(list(kernels), list(cbs), list(semaphores))
    return ttnn.ProgramDescriptor(kernels=list(kernels), semaphores=list(semaphores), cbs=list(cbs))


def allocate(shape: Sequence[int], dtype, layout, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, mesh, memory_config)


def stamp_topology(tensor, reference, shard_dim: int | None = None):
    """Give a program's output the topology the chain's op would have produced; returns ``tensor``.

    ``reference``'s mesh and coordinates, replicated or sharded on ``shard_dim``; downstream collectives read it."""

    topology = reference.tensor_topology()
    placements = [
        ttnn.PlacementReplicate(),
        ttnn.PlacementReplicate() if shard_dim is None else ttnn.PlacementShard(shard_dim),
    ]
    tensor.update_tensor_topology(
        ttnn.TensorTopology(topology.distribution_shape(), placements, topology.mesh_coords())
    )
    return tensor


# ---------------------------------------------------------------- program metadata


@dataclass(frozen=True)
class FusedProgramMeta:
    """The written buffers of one fused program as its builder declares them.

    ``kernel`` is the registry name, ``variant`` the program form."""

    kernel: str
    variant: str
    # ``(tensor, placement)`` pairs for the written buffers: ``None`` replicated, an int the sharded dim, a tensor "as
    # that tensor's". ``run_program`` stamps them; generic_op leaves the allocation's default placement.
    outputs: tuple


def program_meta(kernel: str, variant: str, *, outputs: Iterable) -> FusedProgramMeta:
    declared = []
    for entry in outputs:
        tensor, placement = entry
        if not (placement is None or isinstance(placement, int) or hasattr(placement, "tensor_topology")):
            raise ValueError(
                f"program meta of {kernel}/{variant}: an output placement is None, a shard dim or a tensor"
            )
        declared.append((tensor, placement))
    return FusedProgramMeta(str(kernel), str(variant), tuple(declared))


def restamp_outputs(outputs, io_tensors: Sequence, result=None) -> None:
    """Give the launch's written buffers their declared placements on the first io tensor's mesh.

    ``result`` (the launch's returned handle) is stamped with the output it shares a buffer with."""

    if not outputs:
        return
    reference = next(t for t in io_tensors if hasattr(t, "tensor_topology"))
    for tensor, placement in outputs:
        targets = [tensor]
        if result is not None and result is not tensor and hasattr(result, "buffer_address"):
            if result.buffer_address() == tensor.buffer_address():
                targets.append(result)
        for target in targets:
            if placement is None or isinstance(placement, int):
                stamp_topology(target, reference, placement)
            else:
                target.update_tensor_topology(placement.tensor_topology())


def run_program(io_tensors: Sequence, descriptor, *, meta: FusedProgramMeta | None = None):
    """Inputs first, pre-allocated outputs last; returns the last tensor.

    ``descriptor`` is a ProgramDescriptor or a MeshProgramDescriptor; ``meta``'s ``outputs`` are stamped with their
    declared placements after the launch."""

    result = ttnn.generic_op(list(io_tensors), descriptor)
    if meta is not None:
        restamp_outputs(meta.outputs, io_tensors, result)
    return result


# ---------------------------------------------------------------- launch plans (host descriptor cache)
#
# A fused program's descriptor is a pure function of its shapes, dtypes, memory layouts, the grid and a few integers;
# per launch only the buffer addresses (and per-launch integers such as a pass index or a row base) change. Building it
# from Python costs ~0.1-4 ms per launch (the per-core runtime-arg lists, ~110 us per kernel), which the prefill pays
# thousands of times per prompt. A plan builds it ONCE per key with the builder's own code, the addresses and the
# per-launch integers replaced by :class:`Slot` placeholders, records where each slot landed, and per launch writes
# only those words in place (a few hundred nanobind stores) before handing generic_op a copy of the descriptor.
# The program bits are the builder's: the cached descriptor equals a fresh build word for word (``QWEN38_FUSED_PLANS=
# check`` asserts it on every launch; tests/test_fused_plans_no_device.py on representative shapes).

PLANS_ENV = "QWEN38_FUSED_PLANS"  # on (default) | off (build every launch, the uncached path) | check
PLANS_MAX = 4096
plan_stats = {"built": 0, "hits": 0, "checked": 0}


class MeshCache:
    """A per-mesh cache: values stored under a mesh (and optional extra key parts), each entry holding its mesh.

    Keyed by ``id(mesh)``, but an entry is returned only to the mesh object that stored it (``is``), and holding the
    mesh keeps its id from being reused while the entry lives (ProgramPlan's rule). A bare ``id(mesh)`` key is not
    enough: once a mesh is freed (a test process opens one per test) a new mesh can get the same id and would be
    handed the old mesh's values: device tensors, placements or global semaphores whose L1 the new device never
    reserved."""

    def __init__(self) -> None:
        self._entries: dict[tuple, tuple] = {}

    def get(self, mesh, *key, default=None):
        """The value ``mesh`` stored under ``key``, or ``default``."""

        entry = self._entries.get((id(mesh), *key))
        return entry[1] if entry is not None and entry[0] is mesh else default

    def put(self, mesh, value, *key):
        """Store ``value`` for ``mesh`` under ``key`` (replacing any entry under the same id) and return it."""

        self._entries[(id(mesh), *key)] = (mesh, value)
        return value

    def keys(self) -> list[tuple]:
        """The stored ``(id(mesh), *key)`` keys (diagnostics)."""

        return list(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


_PLANS = MeshCache()
_recording: dict | None = None


def plans_mode() -> str:
    import os

    mode = os.environ.get(PLANS_ENV, "on")
    if mode not in ("on", "off", "check"):
        raise ValueError(f"{PLANS_ENV} must be on, off or check, got {mode!r}")
    return mode


def clear_plans() -> None:
    _PLANS.clear()


class Slot:
    """A per-launch runtime-arg word in a plan build: ``values[index] * scale + offset`` of the launch.

    It takes integer ``+``, ``-`` and ``*`` (an address plus an offset, a pass index times a stride) and nothing else:
    a comparison, ``int()`` or a truth test raises, so a builder that branches on a per-launch value fails its plan
    build instead of baking one launch's branch into the plan (that value belongs in the key)."""

    __slots__ = ("index", "scale", "offset")

    def __init__(self, index: int, scale: int = 1, offset: int = 0):
        self.index, self.scale, self.offset = index, scale, offset

    def _int(self, other) -> int:
        if type(other) is not int:
            raise TypeError(f"a plan slot only takes integer arithmetic, got {type(other).__name__}")
        return other

    def __add__(self, other):
        return Slot(self.index, self.scale, self.offset + self._int(other))

    __radd__ = __add__

    def __sub__(self, other):
        return Slot(self.index, self.scale, self.offset - self._int(other))

    def __mul__(self, other):
        k = self._int(other)
        return Slot(self.index, self.scale * k, self.offset * k)

    __rmul__ = __mul__

    def __bool__(self):
        raise TypeError("a plan slot has no truth value (a per-launch value cannot steer the build)")

    def __eq__(self, other):
        raise TypeError("a plan slot cannot be compared (a per-launch value cannot steer the build)")

    __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __eq__
    __hash__ = object.__hash__

    def __repr__(self):
        return f"Slot({self.index}, {self.scale}, {self.offset})"


class AddressProxy:
    """A tensor in a plan build: everything is the tensor's but ``buffer_address()``, which is the tensor's slot."""

    __slots__ = ("_tensor", "_slot")

    def __init__(self, tensor, slot: Slot):
        self._tensor, self._slot = tensor, slot

    def buffer_address(self):
        return self._slot

    def __getattr__(self, name):
        return getattr(self._tensor, name)


class _Template:
    __slots__ = ("kernels", "cbs", "semaphores")

    def __init__(self, kernels, cbs, semaphores):
        self.kernels, self.cbs, self.semaphores = kernels, cbs, semaphores


class ProgramPlan:
    """One program's descriptor with its per-launch words located: :meth:`descriptor` writes a launch's values into
    them (only those that changed since the last launch) and returns a ProgramDescriptor (a copy: generic_op's
    attributes never alias the plan)."""

    def __init__(self, build, tensors, scalar_count: int, *, mesh=None):
        global _recording
        if _recording is not None:
            raise RuntimeError("nested plan builds")
        count = len(tensors)
        proxies = [AddressProxy(t, Slot(i)) for i, t in enumerate(tensors)]
        slots = [Slot(count + i) for i in range(scalar_count)]
        _recording = {}
        try:
            template = build(*proxies, *slots)
            recorded = _recording
        finally:
            _recording = None
        if type(template) is not _Template:
            raise TypeError(f"a plan build must return fp.program_descriptor(...), got {type(template).__name__}")
        self.kernels, self.cbs, self.semaphores = template.kernels, template.cbs, template.semaphores
        self.mesh = mesh  # pins the mesh while its plans live (MeshCache holds it too)
        groups: dict[int, list] = {}
        for kernel in self.kernels:
            entry = recorded.pop(id(kernel), None)
            if entry is None:
                continue
            view, vectors = kernel.runtime_args, {}
            for core, index, slot in entry[1]:
                xy = (int(core.x), int(core.y))
                vector = vectors.get(xy)
                if vector is None:
                    vector = vectors[xy] = view[xy[0]][xy[1]]
                groups.setdefault(slot.index, []).append((vector, index, slot.scale, slot.offset))
        if recorded:
            raise RuntimeError("a plan build made kernels with slots it did not put in the program")
        self.groups = sorted(groups.items())
        self.last = [None] * (count + scalar_count)

    def descriptor(self, values) -> ttnn.ProgramDescriptor:
        last = self.last
        for index, patches in self.groups:
            value = values[index]
            if value == last[index]:
                continue
            last[index] = None  # a failed store below leaves the words unknown: rewrite them all next time
            for vector, arg, scale, offset in patches:
                vector[arg] = value * scale + offset
            last[index] = value
        return ttnn.ProgramDescriptor(kernels=self.kernels, semaphores=self.semaphores, cbs=self.cbs)


def tensor_key(tensor) -> tuple:
    """What a builder may read of a tensor besides its address: shape, padded shape, dtype, layout and its
    TensorAccessor compile-time args (the memory layout).

    The shapes go in as ``str``: a ttnn Shape compares by value but hashes by identity (never a dict hit), and
    ``str`` (~0.3 us) is cheaper than ``tuple`` (~1.2 us)."""

    return (
        str(tensor.shape),
        str(tensor.padded_shape),
        tensor.dtype,
        tensor.layout,
        tuple(tensor_accessor_args(tensor)),
    )


LIVE_ROWS_DEFINE = "GR_LIVE_ROWS"
LIVE_ROWS_MAX = 16  # VectorMode::R: faces 0 and 1 (tile rows 0..15) in one row-limited SFPU call
# The live-row count of the calls inside ``live_rows_hint`` (None outside): the MTP verify and batch passes run their
# GR reads and writes on the padded 32-row tile (logical 32 rows), of which only the pass's R rows are live.
_live_rows_hint: int | None = None


@contextmanager
def live_rows_hint(rows: int):
    """Inside, :func:`live_rows_defines` takes at most ``rows`` live rows of a one-tile-row tensor (the verify pass's
    fixed per-trace R): the GR kernels' SFPU ops then skip the tile's padding rows [R, 32), which hold rows no live row
    reads (the verify tile's rows past R). Nests by replacing; restored on exit."""

    global _live_rows_hint
    if not isinstance(rows, int) or isinstance(rows, bool) or not 1 <= rows <= TILE:
        raise ValueError(f"live rows hint must be 1..{TILE}, got {rows!r}")
    saved, _live_rows_hint = _live_rows_hint, rows
    try:
        yield
    finally:
        _live_rows_hint = saved


def live_rows_hinted() -> bool:
    """Whether the caller runs inside :func:`live_rows_hint` (the passes whose GR operands have zero padding rows)."""

    return _live_rows_hint is not None


def live_rows_defines(tensor) -> tuple:
    """``((GR_LIVE_ROWS, R),)`` when ``tensor`` is one tile row holding R <= 16 live rows, else ``()``.

    R is the tensor's logical row count (``shape[-2]``: a draft's 1 row, a lanes tile's rows), or inside
    :func:`live_rows_hint` the smaller of that and the hint (the MTP verify / batch passes: logical 32 rows, R live).
    The GR kernels then run their SFPU ops over tile rows [0, R) only (``kernels/gr_live_rows.h``, the callers' exact
    template arguments: rows [0, R) bitwise the full-tile op, the padding rows left as the op's input). Above 16 rows
    (one call cannot cover rows 16..R-1 alone) and for whole tile rows the define is off: the full-tile op."""

    rows, padded = int(tensor.shape[-2]), int(tensor.padded_shape[-2])
    if _live_rows_hint is not None:
        rows = min(rows, _live_rows_hint)
    if padded == TILE and 1 <= rows <= LIVE_ROWS_MAX:
        return ((LIVE_ROWS_DEFINE, str(rows)),)
    return ()


def launch(key: tuple, build, tensors: Sequence, scalars: Sequence = (), *, io: Sequence | None = None, meta=None):
    """Run ``build(*tensors, *scalars)``'s program from the plan cached under ``key``.

    ``build`` is the program builder (it returns ``fp.program_descriptor(...)``): it may read anything of ``tensors``
    but their addresses, and use ``scalars`` only as runtime-arg words (the plan build passes Slots for both).
    ``key`` must hold everything else the build reads: the caller's name, the integers it branches on and
    :func:`tensor_key` of every tensor (cached per mesh, :class:`MeshCache`). ``io`` is generic_op's tensor list (default
    ``tensors``); ``meta`` as :func:`run_program`'s."""

    io = tensors if io is None else io
    mode = plans_mode()
    if mode == "off":
        return run_program(io, build(*tensors, *scalars), meta=meta)
    mesh = tensors[0].device()
    plan = _PLANS.get(mesh, *key)
    if plan is None:
        if len(_PLANS) >= PLANS_MAX:
            _PLANS.clear()
        plan = _PLANS.put(mesh, ProgramPlan(build, tensors, len(scalars), mesh=mesh), *key)
        plan_stats["built"] += 1
    else:
        plan_stats["hits"] += 1
    values = [t.buffer_address() for t in tensors]
    values.extend(int(s) for s in scalars)
    descriptor = plan.descriptor(values)
    if mode == "check":
        expected = describe(build(*tensors, *scalars))
        if describe(descriptor) != expected:
            raise RuntimeError(f"fused plan {key[:1]}: the cached descriptor differs from a fresh build")
        plan_stats["checked"] += 1
    return run_program(io, descriptor, meta=meta)


def _ranges(core_ranges) -> tuple:
    return tuple(
        (int(r.start.x), int(r.start.y), int(r.end.x), int(r.end.y)) for r in core_ranges.ranges()
    )


def _fields(obj) -> tuple:
    names = sorted(n for n in dir(obj) if not n.startswith("_"))
    out = [type(obj).__name__]
    for name in names:
        value = getattr(obj, name)
        if callable(value):
            continue
        if hasattr(value, "__len__") and not isinstance(value, str):
            value = tuple(str(v) for v in value)
        out.append((name, str(value)))
    return tuple(out)


def describe(descriptor) -> tuple:
    """Everything of a ProgramDescriptor generic_op consumes, as plain values (kernels with every core's runtime args,
    CBs, semaphores), for equality checks."""

    kernels = []
    for kernel in descriptor.kernels:
        ranges = _ranges(kernel.core_ranges)
        view, per_core = kernel.runtime_args, []
        for x0, y0, x1, y1 in ranges:
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    try:
                        per_core.append(((x, y), tuple(view[x][y])))
                    except (IndexError, ValueError, KeyError):
                        pass
        if len(per_core) != len(view):
            raise RuntimeError(f"{kernel.kernel_source}: runtime args on cores outside its core ranges")
        kernels.append(
            (
                kernel.kernel_source,
                str(kernel.source_type),
                ranges,
                tuple(kernel.compile_time_args),
                tuple((str(n), int(v)) for n, v in kernel.named_compile_time_args),
                tuple((str(n), str(v)) for n, v in kernel.defines),
                tuple(sorted(per_core)),
                tuple(kernel.common_runtime_args),
                _fields(kernel.config),
            )
        )
    cbs = tuple(
        (
            int(cb.total_size),
            _ranges(cb.core_ranges),
            tuple((int(f.buffer_index), int(f.data_format_as_uint8), int(f.page_size)) for f in cb.format_descriptors),
        )
        for cb in descriptor.cbs
    )
    semaphores = tuple(
        (int(s.id), _ranges(s.core_ranges), int(s.initial_value), str(getattr(s, "core_type", ""))) for s in descriptor.semaphores
    )
    return tuple(kernels), cbs, semaphores
