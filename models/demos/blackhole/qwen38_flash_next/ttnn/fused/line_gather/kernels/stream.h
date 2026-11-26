// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// line_gather: a streaming TP2 all-gather of a tile range over the 1D fabric, one transport core per link (T7).
//
// The local tensor is a grid of row tiles x `width` column tiles (tile t = r * width + c). A transport core carries the
// row tiles [r0, r1) in column-group-major order (per group of `group` columns: every row, then the group's columns) --
// the order a producer that writes column group by column group finishes them -- and writes each tile into page (t /
// inner) * outer_stride + rank * rank_stride + t % inner of the gathered tensor, on the peer (fabric) and optionally on
// this device (a local copy, for the standalone gather). NCRISC reads the tiles from DRAM into the scratch CB,
// `read_batch` packets (`ppt` tiles each, ppt | group) per read barrier; with `producers` > 0 it first waits until this
// core's ready semaphore of column group g (program semaphore ready_sem + g) reaches `producers`: each producer core
// raises it once, after its writes of the group landed. One semaphore per group: a single count would let a producer
// that runs ahead (an empty core signals every group at once) stand in for one still on an earlier group. BRISC holds
// the fabric connection to the peer and sends each packet as one scatter write (`batch` packets on their own headers
// per flush), raising the peer's data semaphore once per `sync_every` packets and once at the end.
//
// Protocol per launch (the gr_fold transport's, kernels/transport_phase.h there):
//   1. barrier: BRISC raises the peer's barrier semaphore once, waits for its own to reach 1 and resets it before any
//      data send: the peer's program is running, so no earlier program of the peer still reads the pages written.
//   2. data: the peer raises this core's data semaphore `incs` times in total (the same count as this core sends, the
//      program is symmetric); BRISC waits for it, resets it, and only then raises each listed consumer's semaphore.
// No launch resets a global semaphore, so each is reset by its owner before the program ends.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace line_gather {

FORCE_INLINE uint32_t
gathered_page(uint32_t t, uint32_t inner, uint32_t outer_stride, uint32_t rank_stride, uint32_t rank) {
    return (t / inner) * outer_stride + rank * rank_stride + t % inner;
}

// The walk: packet p of a core carrying `rows` row tiles from r0: its first tile.
template <uint32_t width, uint32_t group, uint32_t ppt>
FORCE_INLINE uint32_t packet_tile(uint32_t p, uint32_t r0, uint32_t rows, uint32_t& g) {
    constexpr uint32_t per_row = group / ppt;  // packets per (row, group)
    const uint32_t per_group = rows * per_row;
    g = p / per_group;
    const uint32_t rem = p % per_group;
    return (r0 + rem / per_row) * width + g * group + (rem % per_row) * ppt;
}

FORCE_INLINE uint32_t incs_of(uint32_t packets, uint32_t sync_every) {
    return packets == 0 ? 0 : (packets + sync_every - 1) / sync_every;
}

}  // namespace line_gather
