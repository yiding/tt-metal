# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 line_gather (N49 / B1): the TP2 rows all-gather run inside the producing program, over the 1D fabric.

Model-side port of q38fn's ``ttnn/fused/line_gather`` (AG1; that package and ``gr_fold`` are unchanged): the line
geometry (``gr_fold.Line``), the global barrier / data semaphores, the per-rank mesh launch with one fabric connection
per transport core, and the protocol of q38fn's ``kernels/stream.h`` (barrier handshake; the data semaphore raised
behind the data with the flush flag; each global semaphore reset by its owner before the program ends).

What differs from q38fn's rows form (``rows_send.cpp``): nc95's all-reduce inputs are fp32 row-major live rows (N39,
``tt/fused/ar_rows``) gathered into [tp, 1, T, N] row-major DRAM (page = one row; rank c's rows are pages c*T ..). The
producers stage their row segments in the transport cores' L1 (link l carries bytes [l*H, (l+1)*H) of every row,
H = N*4 / links) and write their own slot locally; ``kernels/rows_dram_send.cpp`` sends the staged bytes straight into
the peer's DRAM pages of this rank's slot (<= 4 KB packets), so there is no landing region and no unpack. The gathered
tensor is byte for byte ``ttnn.all_gather``'s.

TP2 only. LINKS = 2 (the 400G config's mesh graph offers channels count 2; one sender channel per link, as q38fn).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

from models.demos.blackhole.nc95.tt import fused as F

NAME = "line_gather"
ENABLED = os.environ.get("NC95_AR_FUSED", "1") != "0"  # B1 off switch (separate ttnn.all_gather when 0)
XIDX = os.environ.get("NC95_AR_FUSED_XIDX", "1") != "0"  # B1 stage 2 alone: the experts_idx (MoE latent) gather
LINKS = 2
READY_SEM = 4  # program semaphore id on producers + transport cores: producers raise it on their link's core
MAX_PACKET = 4096  # payload bytes per fabric packet (the fabric's 4352-byte packet holds 4 KB of data)
MAX_ROWS = 16  # staging rows (decode / verify / lanes); more rows keep ttnn.all_gather
_SEMAPHORES = fp.MeshCache()
_LINES = fp.MeshCache()
_CONNECTIONS = fp.MeshCache()


class Line:
    """The (1, 2) mesh as the fabric's line: rank r -> (mesh coordinate, fabric node id); ``links`` per direction.
    (q38fn gr_fold.Line, TP2 only.)"""

    def __init__(self, mesh) -> None:
        shape = tuple(int(v) for v in mesh.shape)
        if shape != (1, 2):
            raise ValueError(f"line_gather needs the (1, 2) mesh, got {shape}")
        self.coordinates = [ttnn.MeshCoordinate(0, r) for r in range(2)]
        self.nodes = [mesh.get_fabric_node_id(c) for c in self.coordinates]
        fwd = ttnn.get_eth_forwarding_direction(self.nodes[0], self.nodes[1])
        bwd = ttnn.get_eth_forwarding_direction(self.nodes[1], self.nodes[0])
        if fwd is None or bwd is None or fwd == bwd:
            raise RuntimeError(f"mesh axis 1 is not the fabric's line: forward {fwd} backward {bwd}")
        counts = {len(ttnn.get_forwarding_link_indices(mesh, self.nodes[a], self.nodes[b])) for a, b in ((0, 1), (1, 0))}
        if len(counts) != 1 or min(counts) < 1:
            raise RuntimeError(f"the line's directions offer different link counts: {counts}")
        self.links = counts.pop()

    def ranks(self):
        return list(zip(self.coordinates, self.nodes))


def line(mesh) -> Line:
    cached = _LINES.get(mesh)
    return cached if cached is not None else _LINES.put(mesh, Line(mesh))


class GatherSemaphores:
    """(barrier, data) global semaphores on every core of the grid, one address on both devices (made before any
    trace capture: ``prepare``)."""

    def __init__(self, mesh) -> None:
        grid = mesh.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        self.handles = (ttnn.create_global_semaphore(mesh, cores, 0), ttnn.create_global_semaphore(mesh, cores, 0))
        self.barrier, self.data = (int(ttnn.get_global_semaphore_address(h)) for h in self.handles)


def semaphores(mesh) -> GatherSemaphores:
    cached = _SEMAPHORES.get(mesh)
    return cached if cached is not None else _SEMAPHORES.put(mesh, GatherSemaphores(mesh))


def prepare(mesh) -> None:
    """line + global semaphores of ``mesh``: call at open, before any trace capture"""
    if tuple(int(v) for v in mesh.shape) == (1, 2):
        line(mesh)
        semaphores(mesh)


def admit(T: int, tp: int) -> bool:
    return ENABLED and tp == 2 and 1 <= T <= MAX_ROWS


def transport_cores(mesh, exclude=()) -> list:
    """the two transport cores (link 0, link 1): the first two cores of the bottom grid row, scanning from the right,
    that are not producers (``exclude``). The bottom row is outside experts_idx's 96 row-major cores (resid.cores_for),
    so unshard and experts_idx take the same pair whenever the DS output shards leave it free."""
    g = mesh.compute_with_storage_grid_size()
    ex = {(int(c.x), int(c.y)) for c in exclude}
    free = [ttnn.CoreCoord(x, y) for y in range(g.y - 1, -1, -1) for x in range(g.x - 1, -1, -1) if (x, y) not in ex]
    return free[:LINKS]


def link_bytes(N: int, links: int = LINKS) -> int:
    """H: the bytes of one fp32 row each link carries"""
    assert (N * 4) % (links * 64) == 0, N
    return N * 4 // links


def staging_config(cores, T: int, H: int):
    """the L1 height-sharded staging of the transport cores: one shard of T rows x H bytes per core"""
    spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]), [T, H // 4],
                          ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def sender_kernels(mesh, rank: int, cores, staging, out, *, T: int, H: int, producers, connections=None):
    """the BRISC transport kernels (``rows_dram_send.cpp``), one per link core: link i sends bytes [i*H, (i+1)*H) of
    staged rows 0..T-1 into the peer's pages rank*T + r of ``out``; ``producers[i]``: READY_SEM raises on link i"""
    sems = semaphores(mesh)
    src = F.kernel_source(NAME, "rows_dram_send.cpp")
    return [
        F.writer(src, ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]),
                 [T, H, READY_SEM, producers[i]] + F.accessor_args(out),
                 [(c, [out.buffer_address(), staging.buffer_address(), rank, i, sems.barrier, sems.data]
                   + list(extra))])
        for i, (c, extra) in enumerate(zip(cores, connections or [[]] * len(cores)))
    ]


def _transport_cores_of(descriptor) -> list:
    cores = []
    for k in descriptor.kernels:
        if k.kernel_source.endswith("line_gather/kernels/rows_dram_send.cpp"):
            for r in k.core_ranges.ranges():
                cores.append(ttnn.CoreCoord(int(r.start.x), int(r.start.y)))
    return cores


def launch(build, io, key: tuple):
    """Run ``build(rank, connections)`` (a ProgramDescriptor per device) as one MeshProgramDescriptor. The fabric
    connection runtime args and the semaphores ``setup_fabric_connection`` adds depend on the transport cores and the
    program's own semaphores only: they are made once per (mesh, key, rank) and reused."""
    mesh = io[0].device()
    ln = line(mesh)
    mp = ttnn.MeshProgramDescriptor()
    for rank, (coord, node) in enumerate(ln.ranks()):
        conn = _CONNECTIONS.get(mesh, *key, rank)
        if conn is None:
            seed = build(rank, None)
            own = len(seed.semaphores)
            connections = [list(ttnn.setup_fabric_connection(mesh, node, ln.nodes[1 - rank], i, seed, c))
                           for i, c in enumerate(_transport_cores_of(seed))]
            conn = _CONNECTIONS.put(mesh, (connections, list(seed.semaphores)[own:]), *key, rank)
        connections, extra = conn
        d = build(rank, connections)
        mp[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
            kernels=list(d.kernels), semaphores=list(d.semaphores) + list(extra), cbs=list(d.cbs))
    return fp.run_program(list(io), mp)


def spin(mesh, rank: int, cycles: int, anchor) -> None:
    """test aid: one core of device ``rank`` spins ``cycles`` wall-clock cycles (the other device runs nothing), so that
    device's next program starts late. ``anchor``: any mesh tensor (generic_op's io)."""
    c = ttnn.CoreCoord(0, 0)
    k = F.reader(F.kernel_source(NAME, "spin.cpp"), ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]), [], [(c, [int(cycles)])])
    coord = line(mesh).coordinates[rank]
    mp = ttnn.MeshProgramDescriptor()
    mp[ttnn.MeshCoordinateRange(coord, coord)] = F.program([k])
    fp.run_program([anchor, anchor], mp)  # generic_op takes >= 2 io tensors (nothing is written)
