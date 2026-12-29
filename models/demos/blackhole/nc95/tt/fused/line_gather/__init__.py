# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 line_gather (N49 / B1): the all-gather of an all-reduce's rows between the two cards, inside the program that makes them.

The producers write fp32 "rows", which here are only pieces of bytes: experts_idx T live rows of N numbers, for ``[2, 1, T, N]``
row-major in DRAM; ar_rows.unshard 8 pieces of 12 tiles, whatever T is (`ar_rows.pages`). A page is one row; card c's rows are pages
c*rows .. . Each producer writes its part of a row twice: to its own card's pages, and into the L1 of one of two transport cores
(link l has bytes [l*H, (l+1)*H) of every row, H = a row's bytes / links). kernels/send_rows.rs there sends
them straight into the other card's pages, over the 1D fabric, and waits for the other card's rows. So there is no landing
region and no unpack, and the gathered tensor is byte for byte ``ttnn.all_gather``'s.

The exchange itself, its order, the connections, the check that both cards' programs fit together and that a sender waits for as many
producers as raise READY_SEM are the Rust library's (``ttnn_rust.cards``, rust/safe/across.rs). It doesn't check that the
producers write only their own card's half of the pages: they write their rows from page card*rows on
(tests/test_n49_line_gather_no_device.py), the senders only the other card's half.

If a producer stops at a failed check, both cards wait, and the host's next wait raises the error with its card, core and line.

Two cards only. LINKS = 2 (the 400G config's mesh graph offers channels count 2; one core per link).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

ENABLED = os.environ.get("NC95_AR_FUSED", "1") != "0"  # B1 off switch (separate ttnn.all_gather when 0)
XIDX = os.environ.get("NC95_AR_FUSED_XIDX", "1") != "0"  # B1 stage 2 alone: the experts_idx (MoE latent) gather
LINKS = 2
READY_SEM = 4  # program semaphore id on producers + transport cores: producers raise it on their link's core
MAX_ROWS = 16  # staging rows (decode / verify / lanes); more rows keep ttnn.all_gather
KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SEND = os.path.join(KERNELS, "send_rows.rs")
_CARDS = fp.MeshCache()
_KEPT = fp.MeshCache()  # for each form a list of programs that the library keeps (`cards.kept`)


def cards(mesh):
    """the library's ``Cards`` of this mesh: the links, and two global semaphores on every core of the grid"""
    cached = _CARDS.get(mesh)
    return cached if cached is not None else _CARDS.put(mesh, helper().cards(mesh))


def prepare(mesh) -> None:
    """``cards`` of a (1, 2) mesh: call at open, before any trace capture (it allocates in L1)"""
    if tuple(int(v) for v in mesh.shape) == (1, 2):
        cards(mesh)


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


def launch(io, producer, producers, links, raises, *, staging, out, rows: int):
    """Run the program of the producers and the senders on both cards. producer(card): the producers' ``part`` for that card. rows: of
    each card, a page of `out` each; the producers have it too, as a constant or a shared argument of that name. producers: their cores, links: the transport cores, both as (x, y). raises[l]: how many producers raise READY_SEM on
    link l's core. Only a warm-up or the recording of a trace comes here. A program is kept for each form (QWEN38_FUSED_PLANS=off: none);
    unlike in rust_kept, `renew` gets and compares all arguments, so nothing can be missing in this key (experts_idx keeps its arguments under
    one of its own, rust.gather)."""
    rust, mesh = helper(), out.device()
    k = kernel_of(rust, SEND)
    ends = [(c, k.Args(other=rust.Link(i), ready=n)) for i, (c, n) in enumerate(zip(links, raises))]
    sender = k.part(dict(staging=staging, gathered=out), ends, shared=k.Shared(rows=rows))
    halves = [[producer(card), sender] for card in range(2)]
    build, of, same = halves.__getitem__, {READY_SEM: [*producers, *links]}, {"rows": rows}
    if fp.plans_mode() == "off":
        return fp.run_program(list(io), cards(mesh).program(build, of, same))
    first = halves[0][0]
    key = (first["source"], *first["constants"].values(), *producers, *links)
    kept, program = _KEPT.get(mesh, *key), None
    if kept is None:
        kept = _KEPT.put(mesh, [], *key)
    for x in kept:  # nearly always one: another only if a tensor has another layout, which `renew` refuses
        try:
            program = x.renew(build, same)
            break
        except ValueError:
            pass
    if program is None:
        kept.append(cards(mesh).kept(build, of, same))
        program = kept[-1].program
    return fp.run_program(list(io), program)


def spin(mesh, rank: int, cycles: int, anchor) -> None:
    """test aid: one core of device ``rank`` is busy for about ``cycles`` clock cycles (the other device runs nothing), so that device's
    next program starts late. ``anchor``: any mesh tensor (generic_op's io). A round of the kernel's loop takes 4 cycles (27000 rounds
    took 80 us on the cards)."""
    k = kernel_of(helper(), os.path.join(KERNELS, "spin.rs"))
    at, mp = ttnn.MeshCoordinate(0, rank), ttnn.MeshProgramDescriptor()
    mp[ttnn.MeshCoordinateRange(at, at)] = k.program({}, [((0, 0), k.Args(rounds=int(cycles) // 4))])
    fp.run_program([anchor, anchor], mp)  # generic_op takes >= 2 io tensors (nothing is written)
