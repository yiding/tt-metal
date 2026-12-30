# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The LM head of a step's draft passes: a bf4 copy, read in 127 us for a quarter of the columns, the bf8 head in 226. With 8 calls in a step of 2 drafts it makes steps 0.8 ms shorter, for 0.3 % fewer
tokens per step (note "2026-12-30 - nc95 bf4 drafter head"). HiFi3 multiplies with all its bits.

The main pass reads the bf8 head, so what the model says doesn't change. A draft pass takes the drafts and their laws from the same logits, so the accept rule sees the laws that the drafts were drawn
from. The first drafts after a prompt and steps without drafts use the bf8 head too.

tt/serving.open_serving places the copy, if there is a decoder with drafts. Tools that make their decoders without open_serving call place() themselves, or draft with the bf8 head.

The copy lies at the upper end of the largest hole in DRAM. All that is allocated later comes from the hole's lower end, so nothing lies elsewhere than without the copy: neither the weights nor the
tensors of a step, whose addresses change its time by up to 0.7 %."""

from __future__ import annotations

import time

import ttnn

from models.demos.blackhole.nc95 import config as C
from models.demos.blackhole.nc95.tt import head as H
from models.demos.blackhole.nc95.tt import weights as Wt

BANKS, TILE_BYTES = 8, C.tile_bytes(4)
DRAM = ttnn.DRAM_MEMORY_CONFIG


def bank_bytes(m) -> int:
    """What the copy takes in each bank"""
    return m.d.dim // 32 * (m.d.vocab // m.tp // 32) // BANKS * TILE_BYTES


def place(m, need_mb: float = 0.0) -> dict | None:
    """Give model m its draft head. Call it when all that stays is allocated and before a step is recorded; the program that it needs is built here. need_mb: what has to be free in one piece afterwards,
    on a card. If there is less room it says so and stops"""
    if m.draft_head is not None:
        return None
    t0, plan, size = time.time(), H.plan_of(m.W), bank_bytes(m)
    names = Wt.draft_head_names(m.d.vocab // m.tp)
    made = Wt.make_missing(names, m.tp, m.cache_dir, m.ck)
    host = [ttnn.load_tensor(Wt.tensor_path(m.cache_dir, n)) for n in names]
    assert all(t.dtype == ttnn.bfloat4_b and tuple(t.shape)[-2:] == (plan.k, H.CHUNK) for t in host), [(t.dtype, tuple(t.shape)) for t in host]
    largest = lambda: int(ttnn.get_memory_view(m.mesh, ttnn.BufferType.DRAM).largest_contiguous_bytes_free_per_bank)  # noqa: E731
    room = largest()
    if room < size + need_mb * 1e6 / BANKS + (1 << 20):  # 1 MB: the program's binaries and the filler's rest
        mb = lambda b: round(b * BANKS / 1e6)  # noqa: E731
        raise RuntimeError(f"nc95: no room for the draft passes' LM head: on each card the largest free piece of DRAM has {mb(room)} MB, the head needs {mb(size)} MB and a prompt's pass {round(need_mb)} MB "
                           "behind it. Leave more memory free: a smaller KV pool (NC95_KV_POOL_TOKENS) or context, or fewer expert slots (NC95_EXPERT_CACHE)")
    up = lambda t: ttnn.to_device(t, m.mesh, memory_config=plan.weight_memory_config())  # noqa: E731
    # One call first, with a copy that goes again: the program's binaries take their room before the copy that stays does
    first = H.ChunkedHead.of([up(host[0])], plan.k)
    x = ttnn.zeros([1, 1, 12, plan.k], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh, memory_config=DRAM)
    for t in (m.ops.linear(x, first, dtype=ttnn.float32), x, *first.chunks):
        ttnn.deallocate(t)
    room = largest()
    below = (room - size) // TILE_BYTES
    filler = ttnn.allocate_tensor_on_device(ttnn.Shape([32, below * BANKS * 32]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, m.mesh, DRAM)
    begin = filler.buffer_address()
    chunks, plugs = [], [filler]
    for t in host:
        while (c := up(t)).buffer_address() < begin and len(plugs) < 100:
            plugs.append(c)  # it fell into a smaller hole below: that is filled until all chunks are where they should be
        chunks.append(c)
    for t in plugs:
        ttnn.deallocate(t)
    at, step = [t.buffer_address() for t in chunks], size // len(host)
    # an address may be rounded up, by less than a page
    if any(not 0 <= a - (begin + below * TILE_BYTES + i * step) < TILE_BYTES for i, a in enumerate(at)) or at[-1] + step > begin + room:
        raise RuntimeError(f"nc95: the draft head's chunks lie at {at}, not at the end of the hole from {begin} to {begin + room}")
    m.draft_head = H.ChunkedHead.of(chunks, plan.k)
    info = dict(hole=(begin, begin + room), at=at, end=at[-1] + step, mb=round(size * BANKS / 1e6, 1), made=made, seconds=round(time.time() - t0, 2))
    print("nc95: the draft passes read a bf4 copy of the LM head", info, flush=True)
    return info
