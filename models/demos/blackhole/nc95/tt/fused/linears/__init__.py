# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Linears of a decode step that have the same input, as one program (kernels/linear.rs, safe Rust): x [1, 1, T <= 32, K] times each weight of a list. Each weight
has cores of its own, which read it from its width shards in DRAM (tt/dsmm.py: the plan of the weight says how many cores a bank has and how many rows a block has).

A weight can also be interleaved (a plan with `spread`), if its columns are no more than one bank's cores have, and its columns can go to several outputs (`splits`), if no core has columns of two of them.

x: bf16 in dsmm's width shard in L1. The outputs: bf16 or fp32 in tiles, interleaved in DRAM, with the bits of ttnn.matmul on these weights. Their rows from T on are 0.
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
OUT_BITS = {ttnn.bfloat16: 16, ttnn.float32: 32}
# For each format of a weight. HiFi3 has all bits of bf4's products: one phase less, and the bits of ttnn.matmul with HiFi3
FIDELITY = {ttnn.bfloat4_b: 3, ttnn.bfloat8_b: 4, ttnn.bfloat16: 4}
# The cores that read from one bank, by the weight's size in tiles, where it isn't the number of ttnn's plan. The weight lies in the same way. gdp's wqkvz: with 3 the products take as long
# as the reads, and a core that has waited once can't catch up (note "2026-12-28 - nc95 own matmul in rust")
# The DSA layer's wqkv: 4 and 12 are slower (same note, "DSA").
READERS = {(96, 288): 6, (96, 84): 6}
# Weights whose cores hold all of x and all of their columns at once, by size in tiles, and the grid's columns for them, below the row with x: two rectangles each, as the kernels are sent once
# for each rectangle. The MoE layers' down and gate. Measured on our cards (same note): from these cores the weights come as fast as the banks can send them
OWN_COLUMNS = {(96, 24): (0, 1, 6, 7), (96, 16): (2, 3, 8, 9)}
# Weights whose cores hold as much as those of OWN_COLUMNS, but which lie where `place` puts them: the DSA layer's wqkv and iwp
HOLD_ALL = {(96, 84), (96, 1)}
WHOLE = 8  # the most blocks of x that a core holds

Form = namedtuple("Form", "k n bank_tiles readers banks constants")  # k, n and bank_tiles in tiles. banks: how many have a part of the weight


def form(plan, dtype, out=ttnn.bfloat16, outs=1) -> Form:
    """How the kernel works on a weight with this plan. outs: the outputs that its columns go to"""
    k, n = plan.k // TILE, math.ceil(plan.n / TILE)
    readers = READERS.get((k, n), plan.readers)
    assert plan.bank_tiles % readers == 0, f"{plan}: {readers} cores can't share the columns of a bank"
    rows, columns = int(re.fullmatch(r"r\d+w(\d+)", plan.variant)[1]), plan.bank_tiles // readers
    width = max(w for w in range(1, DST + 1) if columns % w == 0)
    group = max(g for g in range(1, rows + 1) if rows % g == 0 and (g == 1 or g * width <= PIECE))
    return Form(k, n, plan.bank_tiles, readers, math.ceil(n / plan.bank_tiles),
                dict(ROWS=rows, GROUP=group, COLUMNS=columns, WIDTH=width, WEIGHT_BITS=BITS[dtype], OUT_BITS=OUT_BITS[out],
                     AHEAD=3, **(dict(HOLD=WHOLE, WHOLE=1) if (k, n) in (*OWN_COLUMNS, *HOLD_ALL) else dict(HOLD=3, WHOLE=0)),
                     SPREAD=n if plan.spread else 0, OUTS=outs, FIDELITY=FIDELITY[dtype]))


def unsupported(x, weights, plans, dtypes, splits) -> str | None:
    """What there is no kernel for, or None"""
    shape = tuple(x.shape)
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or any(v != 1 for v in shape[:-2]) or shape[-2] > 32:
        return f"x: {x.dtype}, {x.layout}, {shape}"
    if not weights or not len(weights) == len(plans) == len(dtypes) or any(d not in OUT_BITS for d in dtypes):
        return f"{len(weights)} weights, {len(plans)} plans, outputs {dtypes}"
    if len(splits) != len(weights):
        return f"{len(weights)} weights, splits {splits}"
    for w, plan, split in zip(weights, plans, splits):
        if plan is None or plan.pipeline:
            return f"a weight with the plan {plan}"
        rows = int(plan.variant.split("w")[1])
        if w.dtype not in BITS or plan.k != shape[-1] or plan.k // TILE % rows or plan.k // TILE < 2 * rows:
            return f"{w.dtype}, {plan}, x {shape}"
        if plan.bank_tiles * TILE >= plan.n and not plan.spread:  # ttnn describes such a tensor with one dimension, and then the library takes all of it for one row
            return f"a weight that is in one bank, {plan}"
        if plan.spread and plan.bank_tiles * TILE < plan.n:  # the kernel takes a core's first column for that of W, but it is that of the bank's shard: the same only in the first bank
            return f"an interleaved weight (spread) whose columns are for more than one bank, {plan}"
        if (plan.k // TILE, math.ceil(plan.n / TILE)) in (*OWN_COLUMNS, *HOLD_ALL) and plan.k // TILE // rows > WHOLE:
            return f"more than {WHOLE} blocks of x, {plan}"
        columns = form(plan, w.dtype).constants["COLUMNS"]
        if sum(split) != plan.n or len(split) > 1 and any(n % (columns * TILE) for n in split):
            return f"{plan} into outputs of {split}, {columns} columns for a core"
    return None


def place(ports, forms, grid, taken) -> list:
    """For each form its cores, [(logical core, bank, which of the bank's readers)]; bank None: the core has no work. ports: the core next to each bank, grid: its size, taken: cores
    that are not to be used. As ttnn's matmul: the first reader of a bank is the port, the next ones are the free cores to which the data has the fewest steps on NoC 0.

    Why some cores have no work: tt-metal sends the kernels once more for each rectangle of cores that have the same ones. With only the cores that have work the GDP step's pair is 15 rectangles
    and its first launch in a recording takes 16 us longer than with 2 (note "2026-12-28 - nc95 own matmul in rust"). So the form with the most work gets whole rows, in which the cores without
    work return at once, and the others get the free cores beside x. If these are too few, the cores of all forms are where they are nearest. Forms of OWN_COLUMNS have their own whole columns."""
    if all((f.k, f.n) in OWN_COLUMNS for f in forms):
        below = range(max((y for _, y in taken), default=-1) + 1, grid[1])
        at = [_nearest(ports, [f], {(x, y) for x in OWN_COLUMNS[f.k, f.n] for y in below if x < grid[0]})[0] for f in forms]
        return [a + [((x, y), None, None) for x in OWN_COLUMNS[f.k, f.n] for y in below if (x, y) not in {c for c, _, _ in a}] for f, a in zip(forms, at)]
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


def _outputs(split, page) -> dict:
    """The output that has this column of the weight, and its page there"""
    for i, n in enumerate(split):
        if page < math.ceil(n / TILE) or i == len(split) - 1:  # behind the last one's columns is padding
            return dict(output=i, page=page)
        page -= n // TILE


def cores(rust, mesh, forms, taken, splits, height: int | None = None) -> list:
    """For each form [(logical core, arguments)]. height: only the grid's first rows, so many. The channels: as ttnn's matmul chooses them, the best of five ways for the cores of the GDP step"""
    size = mesh.compute_with_storage_grid_size()
    ports = [(int(c.x), int(c.y)) for c in mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    placed = place(ports, forms, (int(size.x), height or int(size.y)), taken)
    busy = [[a for a in at if a[1] is not None] for at in placed]
    together = all(f.constants["WHOLE"] for f in forms)  # the weights have cores in the same rows
    channels = [rust.safe_program.channels([(c, bank) for at in some for c, bank, _ in at]) for some in ([busy] if together else [[at] for at in busy])]
    channels, turn, out = iter([v for some in channels for v in some]), 0, []
    for f, at, idle, split in zip(forms, busy, placed, splits):
        columns, blocks = f.constants["COLUMNS"], f.k // f.constants["ROWS"]
        out.append([])
        for c, bank, reader in at:
            first = turn % blocks if f.constants["WHOLE"] else 0
            out[-1].append((c, dict(work=1, bank=bank, column=reader * columns, **_outputs(split, bank * f.bank_tiles + reader * columns), channel=next(channels), turn=first, x_channel=first % 4)))
            turn += 1
        out[-1] += [(c, dict(work=0, bank=0, column=0, output=0, page=0, channel=0, turn=0, x_channel=0)) for c, bank, _ in idle if bank is None]
    return out


def compute_config(f: Form):
    return ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, f"HiFi{f.constants['FIDELITY']}"), fp32_dest_acc_en=True)


def run(x, weights, plans, dtypes=None, splits=None, into=None) -> list:
    """The output of each weight. dtypes: the format of each output, bf16 (without: all of them) or fp32. splits: for each weight None, or the widths of the outputs that its columns go to:
    then its place in the list has a list of these outputs. into: for each weight None, or (a tensor in tiles that the caller has, a column of it that begins a tile): the output is that tensor's
    columns from there on"""
    dtypes = dtypes or [ttnn.bfloat16] * len(plans)
    widths = [(p and p.n,) if s is None else tuple(s) for p, s in zip(plans, splits or [None] * len(plans))]
    refuse("linears", unsupported(x, weights, plans, dtypes, widths))
    rust, mesh, rows = helper(), x.device(), int(tuple(x.shape)[-2])
    into = into or [None] * len(plans)
    for s, d, to in zip(widths, dtypes, into):
        if to is not None and (len(s) > 1 or to[0].dtype != d or tuple(to[0].shape)[:-1] != (1, 1, rows) or to[1] % TILE or to[1] + s[0] > tuple(to[0].shape)[-1]):
            refuse("linears", f"{s[0]} columns of {d} from {to[1]} on into {to[0].dtype}, {tuple(to[0].shape)}")
    forms = [form(p, w.dtype, d, len(s)) for p, w, d, s in zip(plans, weights, dtypes, widths)]
    kernels = [kernel_of(rust, SOURCE, **f.constants) for f in forms]
    outs = [[to[0]] if to is not None else [fp.allocate([1, 1, rows, n], d, ttnn.TILE_LAYOUT, mesh) for n in s] for s, d, to in zip(widths, dtypes, into)]
    owners = tuple((int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(x.memory_config().shard_spec.grid))

    def parts(*of):
        return [k.part(dict(x=x, weights=w, outs=out), of[i] if of else None, compute=compute_config(forms[i]), shared=dict(rows=rows, start=0 if to is None else to[1] // TILE))
                for i, (k, w, out, to) in enumerate(zip(kernels, weights, outs, into))]

    key = (SOURCE, owners, *widths, *((f.n, f.bank_tiles, f.readers, *f.constants.values()) for f in forms))
    every = [t for out in outs for t in out]
    fp.run_program([x, *weights, *every], PROGRAMS.program(rust, mesh, key, parts, lambda: cores(rust, mesh, forms, set(owners), widths)))
    for t in every:
        t.update_tensor_topology(x.tensor_topology())
    return [out if splits and splits[i] is not None else out[0] for i, out in enumerate(outs)]
