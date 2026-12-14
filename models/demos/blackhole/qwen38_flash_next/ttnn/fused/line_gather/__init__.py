# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``line_gather``: a streaming TP2 all-gather over the 1D fabric from inside a program (T7).

One transport core per fabric link carries a contiguous range of the local tensor's tiles to the peer (NCRISC reads
them into a scratch CB, BRISC sends 2-tile scatter packets; ``kernels/stream.h`` states the protocol).  A gather can
stand alone (``gather``: the local copy too, bitwise ``ttnn.all_gather`` since every tile is copied unchanged), or ride
in a producer's program (``transport_kernels``): the producer writes its own pages of the gathered tensor and raises the
transport cores' ready semaphore per finished chunk, so the transfer overlaps the producer's compute.

TP2 only (the line of two devices: one peer, one hop).
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import tp_size_from_env

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "line_gather"
TP_SIZE = tp_size_from_env()
READ = fp.kernel_source(NAME, "stream_read.cpp")
SEND = fp.kernel_source(NAME, "stream_send.cpp")
ROWS_SEND = fp.kernel_source(NAME, "rows_send.cpp")
LINKS = 2  # transport cores per program: one per fabric link of the TP2 line (one worker sender channel each)
PPT_BF16 = 2  # bf16 tiles per packet (the 4352-byte payload holds two 2 KB tiles)
SYNC_EVERY = 8  # packets per data-semaphore increment
SCRATCH_CB = 31
BATCH = 4  # packets per sender flush (one packet header each; 6 headers per RISC, one is the inc header)
READ_BATCH = 16  # packets per reader read barrier (hw-lg3: 8 -> 16 took the 16384-row AG from 1.39 to 1.28 ms)
SCRATCH_PACKETS = 32  # packets of scratch per transport core (at least two read batches)
READY_SEM = 4  # first of the per-group ready semaphore ids on the transport cores (the producers raise group g's)
MAX_GROUPS = 12  # ids READY_SEM .. 15; the fabric connection takes two of the free ids below
CONSUMER_SEM_NONE = 0
_SEMAPHORES: dict = {}


class GatherSemaphores:
    """(barrier, data) global semaphores on every core of the grid, one address on both devices."""

    def __init__(self, mesh) -> None:
        grid = mesh.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        self.handles = (ttnn.create_global_semaphore(mesh, cores, 0), ttnn.create_global_semaphore(mesh, cores, 0))
        self.barrier, self.data = (int(ttnn.get_global_semaphore_address(h)) for h in self.handles)


def semaphores(mesh) -> GatherSemaphores:
    key = id(mesh)
    if key not in _SEMAPHORES:
        _SEMAPHORES[key] = GatherSemaphores(mesh)
    return _SEMAPHORES[key]


def core_set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def ready_semaphores(cores, groups: int) -> list:
    """The per-group ready semaphores of a producer-fed transport on ``cores`` (ids READY_SEM ..)."""

    if not 1 <= groups <= MAX_GROUPS:
        raise ValueError(f"line_gather: {groups} column groups, at most {MAX_GROUPS} ready semaphores")
    return [fp.semaphore_descriptor(READY_SEM + g, core_set(cores), 0) for g in range(groups)]


def split(row_tiles: int, cores: int) -> list[tuple[int, int]]:
    """``row_tiles`` in contiguous (first, count) runs over ``cores`` (counts differing by at most one)."""

    base, extra = divmod(row_tiles, cores)
    out, start = [], 0
    for i in range(cores):
        n = base + (1 if i < extra else 0)
        out.append((start, n))
        start += n
    return out


def geometry(dim: int, local) -> tuple[int, int, int, int, int]:
    """(row tiles, width tiles, inner, outer_stride, rank_stride) of a dim-3 (width) or dim-0 gather of TILE
    tensors: local tile t = r * width + c lands on gathered page (t / inner) * outer_stride + rank * rank_stride +
    t % inner."""

    shape = [int(v) for v in local.padded_shape]
    width = shape[3] // fp.TILE
    row_tiles = shape[0] * shape[1] * shape[2] // fp.TILE
    if dim == 3:
        return row_tiles, width, width, width * TP_SIZE, width
    if dim == 0:
        tiles = row_tiles * width
        return row_tiles, width, tiles, 0, tiles
    raise ValueError(f"line_gather gathers dim 3 or 0, got {dim}")


def transport_kernels(
    mesh, rank: int, cores, local, out, *, dim: int, ppt: int, sync_every: int, local_copy: bool,
    group: int | None = None, batch: int = BATCH, read_batch: int = READ_BATCH, producers: int = 0,
    consumers=(),
    consumer_sem: int = CONSUMER_SEM_NONE,
    connections=None,
    scratch_packets: int = SCRATCH_PACKETS,
    geometry_override=None,
):
    """The reader and sender kernel descriptors of the transport cores (``cores[i]`` on link i) for device ``rank``
    and the scratch CB descriptor; ``connections[i]`` (``mesh_program``) ends sender i's runtime args.
    ``scratch_packets``: the scratch CB's packets (a decode row's few packets need less than the default).
    ``geometry_override``: ``geometry``'s tuple for a local tensor laid out other than the gathered rows (the decode
    gather in gr_read's low_rank_gate: one block row staged as one row tile per transport core)."""

    row_tiles, width, inner, outer_stride, rank_stride = geometry_override or geometry(dim, local)
    group = width if group is None else group
    if group % ppt or width % group:
        raise ValueError(f"line_gather: group {group} must be whole {ppt}-tile packets and divide the width {width}")
    # a batch is one contiguous span of the scratch CB, so both batches divide it (no wrap inside a batch)
    if not 1 <= batch <= 5 or scratch_packets % batch:
        raise ValueError(f"line_gather: batch {batch} must be 1..5 and divide {scratch_packets} packets")
    if read_batch < 1 or scratch_packets % read_batch or scratch_packets < 2 * read_batch:
        raise ValueError(f"line_gather: read batch {read_batch} must divide half of {scratch_packets} packets")
    ranges = split(row_tiles, len(cores))
    named = dict(
        batch=batch, read_batch=read_batch, cb=SCRATCH_CB, ppt=ppt, width=width, group=group, inner=inner,
        outer_stride=outer_stride, rank_stride=rank_stride, local_copy=int(local_copy), ready_sem=READY_SEM,
        sync_every=sync_every,
    )
    sems = semaphores(mesh)
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    reader = fp.reader_kernel(
        READ, cs, fp.accessor_args(local) + fp.accessor_args(out),
        [(c, [local.buffer_address(), out.buffer_address(), first, count, rank, producers])
         for c, (first, count) in zip(cores, ranges)],
        named=named,
    )
    consumer_args = [len(consumers), consumer_sem] + [v for xy in consumers for v in xy]
    senders = [
        fp.writer_kernel(
            SEND, ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]), fp.accessor_args(out),
            [(c, [out.buffer_address(), first, count, rank, sems.barrier, sems.data] + consumer_args + list(extra))],
            named=named,
        )
        for c, (first, count), extra in zip(cores, ranges, connections or [[]] * len(cores))
    ]
    tile_bytes = fp.TILE_BYTES[local.dtype]
    cb = fp.cb_descriptor(SCRATCH_CB, local.dtype, tile_bytes, scratch_packets * ppt, cs)
    return reader, senders, cb


ROWS_MAX = 16  # the rows form's live rows lie in faces 0 and 1
ROWS_TILE_BYTES = 2048  # bf16


def rows_staging_bytes(tiles: int) -> tuple[int, int, int]:
    """The rows form's staging region per transport core: (landing offset, zero offset, total bytes) -- the packed
    outgoing rows at 0 (at most 16 rows: 1 KB a tile), the peer's at the landing offset, a zero tile after."""

    half = tiles * ROWS_TILE_BYTES // 2
    return half, 2 * half, 2 * half + ROWS_TILE_BYTES


def rows_transport_kernels(mesh, rank: int, cores, staging, out, *, rows: int, tiles: int, hidden_tiles: int,
                           producers: int, connections=None):
    """The rows form of a producer-fed decode gather (``kernels/rows_send.cpp``, one BRISC kernel per transport core
    ``cores[i]`` on link i): each producer packs its tile's ``rows`` live rows into the core's staging region (a
    height-sharded L1 tensor, the same address on every core); the core sends them to the peer and unpacks the
    peer's into the peer rank's slot of ``out`` (``tiles`` tiles per link), zeroing that slot's padding rows. The
    producers guarantee their tiles' rows [rows, 32) are zero (``out``'s padding is then all_gather's)."""

    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"line_gather rows form: 1..{ROWS_MAX} live rows, got {rows}")
    if out.dtype != ttnn.bfloat16 or fp.TILE_BYTES[out.dtype] != ROWS_TILE_BYTES:
        raise ValueError("line_gather rows form gathers bf16 tiles")
    landing, zero, _ = rows_staging_bytes(tiles)
    sems = semaphores(mesh)
    return [
        fp.writer_kernel(
            ROWS_SEND, ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]),
            [tiles, rows, READY_SEM, producers, hidden_tiles] + fp.accessor_args(out),
            [(c, [out.buffer_address(), staging.buffer_address(), rank, i, sems.barrier, sems.data, landing, zero]
              + list(extra))],
        )
        for i, (c, extra) in enumerate(zip(cores, connections or [[]] * len(cores)))
    ]


def gather(
    local, out, *, dim: int, links: int = LINKS, ppt: int = 2, sync_every: int = SYNC_EVERY, cores=None, group=None,
    batch: int = BATCH, read_batch: int = READ_BATCH,
):
    """Standalone all-gather of ``local`` into the pre-allocated ``out`` over ``links`` transport cores (bitwise
    ``ttnn.all_gather``: every tile copied unchanged)."""

    if TP_SIZE != 2:
        raise ValueError("line_gather is TP2 only")
    cores = list(cores or [ttnn.CoreCoord(i, 0) for i in range(links)])
    key = ("line_gather.gather", dim, ppt, sync_every, group, batch, read_batch,
           tuple((int(c.x), int(c.y)) for c in cores),
           fp.tensor_key(local), fp.tensor_key(out))

    def build(rank, connections, local_, out_):
        reader, senders, cb = transport_kernels(
            local_.device(), rank, cores, local_, out_, dim=dim, ppt=ppt, sync_every=sync_every, local_copy=True,
            group=group, batch=batch, read_batch=read_batch, connections=connections,
        )
        return fp.program_descriptor([reader, *senders], cbs=[cb])

    return launch_mesh(key, build, (local, out))


# ---------------------------------------------------------------- launch plans for the per-device programs
#
# A program with a transport is one ProgramDescriptor per device (its rank and fabric connection differ), launched as
# a MeshProgramDescriptor. As ``fp.launch`` does for one descriptor, a plan per (key, rank) builds each device's
# descriptor once with the addresses as slots; the fabric connection args and the semaphores
# ``setup_fabric_connection`` adds are taken once from a real build of that rank (they depend on the cores and the
# program's own semaphores only, never on an address).

_MESH_PLANS: dict = {}
mesh_plan_stats = {"built": 0, "hits": 0}


def _connect(mesh, rank: int, seed, cores):
    from ..gr_fold import line

    geometry_ = line(mesh)
    node, peer = geometry_.nodes[rank], geometry_.nodes[1 - rank]
    return [ttnn.setup_fabric_connection(mesh, node, peer, i, seed, c) for i, c in enumerate(cores)]


def _transport_cores(descriptor) -> list:
    """The transport (sender) kernels' cores, in kernel order (link i = the i-th sender)."""

    cores = []
    for kernel in descriptor.kernels:
        if kernel.kernel_source.endswith(("line_gather/kernels/stream_send.cpp", "line_gather/kernels/rows_send.cpp")):
            for r in kernel.core_ranges.ranges():
                cores.append(ttnn.CoreCoord(int(r.start.x), int(r.start.y)))
    return cores


def launch_mesh(key: tuple, build, tensors, *, io=None):
    """Run ``build(rank, connections, *tensors)``'s per-device programs (each returns ``fp.program_descriptor``) as
    one MeshProgramDescriptor, from plans cached under ``key`` (``fp.launch``'s contract for ``key``)."""

    from ..gr_fold import line

    io = tensors if io is None else io
    mesh = tensors[0].device()
    ranks = line(mesh).ranks()
    mode = fp.plans_mode()
    mesh_program = ttnn.MeshProgramDescriptor()
    full_key = (id(mesh), *key)
    plans = _MESH_PLANS.get(full_key) if mode != "off" else None
    if plans is None:
        plans = []
        for rank, _ in enumerate(ranks):
            seed = build(rank, None, *tensors)
            own = len(seed.semaphores)
            connections = _connect(mesh, rank, seed, _transport_cores(seed))
            extra = list(seed.semaphores)[own:]

            def ranked(*args, rank=rank, connections=connections, extra=extra):
                template = build(rank, connections, *args)
                template.semaphores = list(template.semaphores) + extra
                return template

            if mode == "off":
                plans.append(ranked)
            else:
                plans.append(fp.ProgramPlan(ranked, tensors, 0, mesh=mesh))
        if mode != "off":
            if len(_MESH_PLANS) >= fp.PLANS_MAX:
                _MESH_PLANS.clear()
            _MESH_PLANS[full_key] = plans
            mesh_plan_stats["built"] += 1
    else:
        mesh_plan_stats["hits"] += 1
    values = [t.buffer_address() for t in tensors]
    for rank, (coordinate, _node) in enumerate(ranks):
        plan = plans[rank]
        descriptor = plan(*tensors) if mode == "off" else plan.descriptor(values)
        if mode == "off":
            descriptor = ttnn.ProgramDescriptor(
                kernels=list(descriptor.kernels), semaphores=list(descriptor.semaphores), cbs=list(descriptor.cbs)
            )
        mesh_program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = descriptor
    return fp.run_program(io, mesh_program)


def _composed_all_gather(local, *, dim: int = 3):
    """The chain a gather replaces: the generic TP all-gather."""

    return ttnn.all_gather(local, dim=dim, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)


register(
    FusedKernel(
        name=NAME,
        replaces="the consumer's ttnn.all_gather of a row-group GR read's block rows (the GDN row-group body, the "
        "row-group MoE), run inside lowrank_gate (fused/gr_rows) over the fabric while it computes",
        tolerance=BITWISE,
        fused=gather,
        composed=_composed_all_gather,
        gate=None,
    )
)
