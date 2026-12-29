# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 AR rows (N39, DP12 T1): decode all-reduce inputs as row-major fp32 live rows.

A decode / verify / lanes all-reduce gathered whole fp32 tiles ([1, 1, T, N] TILE: 32 rows per tile row) for T <= 16
live rows. Here the producers write only the live rows and send them to the other card themselves (tt/fused/line_gather), and the
fused residual program (tt/fused/resid) reads the parts into its tile slots. The values and the card-order fp32 sum are unchanged: bitwise.

Producers:
  - `unshard`: a DRAM-sharded matmul's L1 width-sharded fp32 output -> `pages`: 12 tiles in a page, of each tile first its
    left half's T rows and then its right half's, so a tile is two reads of 64 T bytes, not one of 64 for each half row.
  - experts_idx (`rows_out=True`, latent rows): [1, 1, T, N], a page for each row.
Both are row-major, and the shapes can be the same ([2, 1, 8, 768]: 8 latent rows, or 2 rows of 3072). resid.run knows which
one it gets by where it gets it: y and a fold's S are `pages`. T has to come from the hidden's shape, never from `pages`.

Gate: `ENABLED` (NC95_AR_ROWS, default on) and `admit(T, tp)`.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import line_gather as LG
from models.demos.blackhole.nc95.tt.fused import resid, rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

ENABLED = os.environ.get("NC95_AR_ROWS", "1") != "0"
MAX_ROWS = 16  # live rows inside a tile's top faces (resid / experts_idx row layout)
FP32 = ttnn.float32
PAGE, PIECE = 12, 6  # tiles of a page, and of what one core writes at once: as in ../kernels/ar_pages.rs
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "unshard.rs")
PROGRAMS = rust_kept.Programs()


def admit(T: int, tp: int) -> bool:
    """rows form for a T-row all-reduce at TP tp (the gathered parts' consumer must be resid.run): two cards, as line_gather"""
    return ENABLED and tp == 2 and 1 <= T <= MAX_ROWS


def is_rows(t) -> bool:
    return isinstance(t, ttnn.Tensor) and t.layout == ttnn.ROW_MAJOR_LAYOUT


def pages(parts: int, T: int, N: int) -> tuple:
    """the shape of `parts` parts of T rows of N numbers as `unshard` writes them and resid.run reads them, row-major: a page has
    PAGE tiles of a row (kernels/ar_pages.rs), and tile t of part p is where the library's `place(p, parts, t)` says"""
    assert N % (32 * PAGE) == 0 and 1 <= T <= MAX_ROWS, (T, N)
    return parts, 1, N // (32 * PAGE), 32 * PAGE * T


def shard_cores(y):
    """the cores of y's L1 width shard in shard order"""
    spec = y.memory_config().shard_spec
    assert spec is not None and y.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    cores = ttnn.corerange_to_cores(spec.grid, row_wise=spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
    return cores, tuple(spec.shape)


def _at(cores) -> list:
    return [(int(c.x), int(c.y)) for c in cores]


def _producer(y, staging, out, T, cores, links=()):
    """kernels/unshard.rs (safe Rust) for these tensors: the kernel, `part(args, card)`, and `args()`, the cores' arguments. T is an
    argument, so the program is the same for all"""
    N, tiles, mesh = int(tuple(y.shape)[-1]), int(shard_cores(y)[1][1]) // 32, y.device()
    assert tiles % PIECE == 0, f"shards of {tiles} tiles: a core writes {PIECE} at once"
    k, parts = kernel_of(helper(), KERNEL), len(links) or 1

    def args():
        noc = resid.noc_coords(mesh) if links else None
        return [(c, k.Args(shard=i, ready=noc[links[link_of(i, tiles, N)]] if links else None)) for i, c in enumerate(cores)]

    def part(args=None, card=0):
        # `rows` is what the senders call rows: the pages of a part. The library compares it with theirs.
        return k.part(dict(y=y, staging=staging, out=out), args, shared=dict(live=T, tiles=tiles, part=card, parts=parts, rows=N // (32 * PAGE)))

    return k, part, args


def link_of(core: int, tiles: int, N: int) -> int:
    """the link that carries the tiles of a shard: each has half of the hidden, and a shard belongs to one"""
    half = N // 32 // LG.LINKS
    assert half % tiles == 0, (tiles, N)
    return core * tiles // half


def unshard(y, T: int | None = None, gather: bool = False):
    """y: fp32 [1, 1, T, N] TILE, L1 width-sharded (a DRAM-sharded matmul output) -> its rows 0..T-1 in `pages(1, T, N)`, fp32
    ROW_MAJOR DRAM interleaved. gather (N49 / B1, TP2), as the model has it: the all-gather rides in this
    program (tt/fused/line_gather): returns both cards' parts, `pages(2, T, N)`, byte for byte ttnn.all_gather's.
    Without gather it is only the reference of the checks (tools/n49_*.py), which gather its rows with ttnn.all_gather and compare; it stays for them."""
    assert y.dtype == FP32 and y.layout == ttnn.TILE_LAYOUT, (y.dtype, y.layout)
    sh = tuple(y.shape)
    T, N, mesh = T or int(sh[-2]), int(sh[-1]), y.device()
    assert all(v == 1 for v in sh[:-2]) and 1 <= T <= MAX_ROWS, (sh, T)
    cores, (sh_h, sh_w) = shard_cores(y)
    assert sh_h == 32 and sh_w % 32 == 0 and sh_w * len(cores) == N, (sh_h, sh_w, len(cores), N)
    out = F.allocate(list(pages(2 if gather else 1, T, N)), FP32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    if gather:
        _run_gather(y, out, T, N, cores, sh_w // 32)
    else:
        at = _at(cores)
        k, part, args = _producer(y, None, out, T, at)
        key = (KERNEL, *k.constants.values(), *(x for c in at for x in c))
        F.run([y, out], PROGRAMS.program(helper(), mesh, key, lambda of=None: [part(of)], lambda: (args(),)))
    out.update_tensor_topology(y.tensor_topology())
    return out


def _run_gather(y, out, T, N, cores, tiles):
    """What a sender has as a row is a piece here: one for each page of a part"""
    mesh = y.device()
    links, rows, numbers = LG.transport_cores(mesh, exclude=cores), pages(1, T, N)[2], 32 * PIECE * T
    assert LG.LINKS * PIECE == PAGE and rows * PAGE == N // 32
    staging = ttnn.allocate_tensor_on_device(ttnn.Shape([LG.LINKS * rows, numbers]), FP32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                             LG.staging_config(links, rows, numbers * 4))
    per_link = [sum(1 for i in range(len(cores)) if link_of(i, tiles, N) == l) for l in range(LG.LINKS)]

    at, ends = _at(cores), _at(links)
    _, part, args = _producer(y, staging, out, T, at, ends)
    of = args()
    LG.launch([y, staging, out], lambda card: part(of, card), at, ends, per_link, staging=staging, out=out, rows=rows)
    ttnn.deallocate(staging)  # in queue order: the next program to take these L1 bytes runs after this one
