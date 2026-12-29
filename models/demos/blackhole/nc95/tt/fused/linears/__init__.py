# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Linears of a decode step that have the same input, as one program (kernels/linear.rs, safe Rust): x [1, 1, T <= 32, K] times each weight of a list. Each weight
has cores of its own, which read it from its width shards in DRAM (tt/dsmm.py: the plan of the weight says how many cores a bank has and how many rows a block has).

x: bf16 in dsmm's width shard in L1. The outputs: bf16 in tiles, interleaved in DRAM, with the bits of ttnn.matmul on these weights. Their rows from T on are 0.
T and K are numbers at run time: the kernels don't depend on them."""

from __future__ import annotations

import math
import os
import re
from collections import namedtuple

import ttnn

from models.demos.blackhole.nc95.tt.fused import rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of, refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "linear.rs")
PROGRAMS = rust_kept.Programs()
BANKS, TILE = 8, 32
DST = 4  # tiles, with numbers of 32 bits and half of Dst for the packer
PIECE = 8  # the most tiles of a weight that a core reads with one another
NOC = (17, 12)  # the size of the NoC, whose links go round
# Where the grid's columns are on it, on our cards. The numbers of the cores leave out the columns without cores, so they don't count the steps.
PLACES = (1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15)
BITS = {ttnn.bfloat4_b: 4, ttnn.bfloat8_b: 8, ttnn.bfloat16: 16}
# The cores that read from one bank, by the weight's size in tiles, where it isn't the number of ttnn's plan. The weight lies in the same way. gdp's wqkvz: with 3 the products take as long
# as the reads, and a core that has waited once can't catch up (note "2026-12-28 - nc95 own matmul in rust")
READERS = {(96, 288): 6}

Form = namedtuple("Form", "k n bank_tiles readers banks constants")  # k, n and bank_tiles in tiles. banks: how many have a part of the weight


def form(plan, dtype) -> Form:
    """How the kernel works on a weight with this plan"""
    k, n = plan.k // TILE, math.ceil(plan.n / TILE)
    readers = READERS.get((k, n), plan.readers)
    assert plan.bank_tiles % readers == 0, f"{plan}: {readers} cores can't share the columns of a bank"
    rows, columns = int(re.fullmatch(r"r\d+w(\d+)", plan.variant)[1]), plan.bank_tiles // readers
    width = max(w for w in range(1, DST + 1) if columns % w == 0)
    group = max(g for g in range(1, rows + 1) if rows % g == 0 and (g == 1 or g * width <= PIECE))
    return Form(k, n, plan.bank_tiles, readers, math.ceil(n / plan.bank_tiles),
                dict(ROWS=rows, GROUP=group, COLUMNS=columns, WIDTH=width, WEIGHT_BITS=BITS[dtype]))


def unsupported(x, weights, plans) -> str | None:
    """What there is no kernel for, or None"""
    shape = tuple(x.shape)
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or any(v != 1 for v in shape[:-2]) or shape[-2] > 32:
        return f"x: {x.dtype}, {x.layout}, {shape}"
    if not weights or len(weights) != len(plans):
        return f"{len(weights)} weights, {len(plans)} plans"
    for w, plan in zip(weights, plans):
        if plan is None or plan.pipeline:
            return f"a weight with the plan {plan}"
        rows = int(plan.variant.split("w")[1])
        if w.dtype not in BITS or plan.k != shape[-1] or plan.k // TILE % rows or plan.k // TILE < 2 * rows:
            return f"{w.dtype}, {plan}, x {shape}"
        if plan.bank_tiles * TILE >= plan.n:  # ttnn describes such a tensor with one dimension, and then the library takes all of it for one row
            return f"a weight that is in one bank, {plan}"
    return None


def place(ports, forms, grid, taken) -> list:
    """For each form its cores, [(logical core, bank, which of the bank's readers)]; bank None: the core has no work. ports: the core next to each bank, grid: its size, taken: cores
    that are not to be used. As ttnn's matmul: the first reader of a bank is the port, the next ones are the free cores to which the data has the fewest steps on NoC 0.

    Why some cores have no work: tt-metal sends the kernels once more for each rectangle of cores that have the same ones. With only the cores that have work the GDP step's pair is 15 rectangles
    and its first launch in a recording takes 16 us longer than with 2 (note "2026-12-28 - nc95 own matmul in rust"). So the form with the most work gets whole rows, in which the cores without
    work return at once, and the others get the free cores beside x. If these are too few, the cores of all forms are where they are nearest."""
    whole = [(x, y) for y in sorted(set(range(grid[1])) - {y for _, y in taken}) for x in range(grid[0])]
    beside = sorted({(x, y) for y in {y for _, y in taken} for x in range(grid[0])} - set(taken), key=lambda c: c[::-1])
    most = max(range(len(forms)), key=lambda i: forms[i].n)
    work = [[(bank, reader) for bank in range(f.banks) for reader in range(f.readers)] for f in forms]
    if len(work[most]) <= len(whole) and sum(map(len, work)) - len(work[most]) <= len(beside):
        (at,), left = _nearest(ports, [forms[most]], whole), iter(beside)
        busy = {c for c, _, _ in at}
        idle = [(c, None, None) for c in whole if c not in busy]
        return [at + idle if i == most else [(next(left), *w) for w in work[i]] for i in range(len(forms))]
    return _nearest(ports, forms, {(x, y) for x in range(grid[0]) for y in range(grid[1])} - set(taken))


def _nearest(ports, forms, free) -> list:
    free, out = set(free), [[] for _ in forms]

    def nearest(bank):
        x, y = ports[bank]
        return min(free, key=lambda c: ((PLACES[c[0]] - PLACES[x]) % NOC[0] + (c[1] - y) % NOC[1], c))

    # The ports first: the nearest core to one bank can be the port of another. A form with more work goes first.
    order = sorted(range(len(forms)), key=lambda i: -forms[i].n)
    for i in order:
        for bank in range(forms[i].banks):
            if ports[bank] in free:
                out[i].append((ports[bank], bank, 0))
                free.remove(ports[bank])
    for i in order:
        for bank in range(forms[i].banks):
            for reader in range(forms[i].readers):
                if not any(b == bank and r == reader for _, b, r in out[i]):
                    out[i].append((nearest(bank), bank, reader))
                    free.remove(out[i][-1][0])
        out[i].sort(key=lambda c: c[1:])
    return out


def cores(rust, mesh, forms, taken) -> list:
    """For each form [(logical core, arguments)]. The channels: as ttnn's matmul chooses them, the best of five ways for the cores of the GDP step"""
    size = mesh.compute_with_storage_grid_size()
    ports = [(int(c.x), int(c.y)) for c in mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    out = []
    for f, at in zip(forms, place(ports, forms, (int(size.x), int(size.y)), taken)):
        busy, columns = [a for a in at if a[1] is not None], f.constants["COLUMNS"]
        channels = rust.safe_program.channels([(c, bank) for c, bank, _ in busy])
        out.append([(c, dict(work=1, bank=bank, column=reader * columns, page=bank * f.bank_tiles + reader * columns, channel=v)) for (c, bank, reader), v in zip(busy, channels)])
        out[-1] += [(c, dict(work=0, bank=0, column=0, page=0, channel=0)) for c, bank, _ in at if bank is None]
    return out


def run(x, weights, plans) -> list:
    """The output of each weight"""
    refuse("linears", unsupported(x, weights, plans))
    rust, mesh, rows = helper(), x.device(), int(tuple(x.shape)[-2])
    forms = [form(p, w.dtype) for p, w in zip(plans, weights)]
    kernels = [kernel_of(rust, SOURCE, **f.constants) for f in forms]
    outs = [fp.allocate([1, 1, rows, p.n], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh) for p in plans]
    owners = tuple((int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(x.memory_config().shard_spec.grid))
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)

    def parts(*of):
        return [k.part(dict(x=x, weights=w, out=out), of[i] if of else None, compute=compute, shared=dict(rows=rows))
                for i, (k, w, out) in enumerate(zip(kernels, weights, outs))]

    key = (SOURCE, owners, *((f.n, f.bank_tiles, f.readers, *f.constants.values()) for f in forms))
    fp.run_program([x, *weights, *outs], PROGRAMS.program(rust, mesh, key, parts, lambda: cores(rust, mesh, forms, set(owners))))
    for out in outs:
        out.update_tensor_topology(x.tensor_topology())
    return outs
