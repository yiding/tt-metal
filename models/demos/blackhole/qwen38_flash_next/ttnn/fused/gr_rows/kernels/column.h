// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows: one grid column of `cores` cores sharing a weight stream (moe_grouped's gemm_reader pattern). Every core of
// the column reserves the same CB slot (the columns' CBs sit at the same L1 address and move in lockstep), reads its
// piece of the block from DRAM into its own slot and multicasts the piece into every other core's slot. Monotonic
// counters: `free` (each core raises every core's by one once its slot for round t is reserved; the pieces go out at
// cores * (t + 1)) and `landed` (raised everywhere after a core's piece landed; the slot is pushed at cores * (t + 1)).
// Runtime args at `arg`: self index, NoC x, the column's NoC ys (cores of them, consecutive).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

template <uint32_t cores>
struct GrColumn {
    uint32_t noc_x, y_first, y_last, self;
    uint32_t ys[cores];
    uint32_t free_l1, landed_l1;
    uint32_t round = 0;

    void load(uint32_t arg, uint32_t sem_free_id, uint32_t sem_landed_id) {
        self = get_arg_val<uint32_t>(arg++);
        noc_x = get_arg_val<uint32_t>(arg++);
        for (uint32_t i = 0; i < cores; ++i) {
            ys[i] = get_arg_val<uint32_t>(arg++);
        }
        y_first = ys[0];
        y_last = ys[cores - 1];
        free_l1 = get_semaphore(sem_free_id);
        landed_l1 = get_semaphore(sem_landed_id);
    }
    uint64_t multicast(uint32_t l1_addr) const {
        // NOC_1 runs from the far corner
        return noc_index == 0 ? get_noc_multicast_addr(noc_x, y_first, noc_x, y_last, l1_addr)
                              : get_noc_multicast_addr(noc_x, y_last, noc_x, y_first, l1_addr);
    }
    void raise_all(uint32_t sem_l1) const {
        for (uint32_t i = 0; i < cores; ++i) {
            noc_semaphore_inc(get_noc_addr(noc_x, ys[i], sem_l1), 1);
        }
    }
    // the piece [first_tile, first_tile + count) of a block of `tile_bytes` tiles: [first, end) of `block_tiles`
    static uint32_t piece_first(uint32_t who, uint32_t block_tiles) {
        constexpr uint32_t one = 1;
        const uint32_t per = (block_tiles + cores - one) / cores;
        const uint32_t first = who * per;
        return first < block_tiles ? first : block_tiles;
    }
    // Round begin: the slot at slot_l1 is reserved: tell the column.
    void slot_reserved() const { raise_all(free_l1); }
    // Round end: this core's piece (read into its slot, the read barrier done) multicast; returns when every piece
    // landed in this core's slot.
    void share(uint32_t piece_l1, uint32_t piece_bytes) {
        ++round;
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(free_l1), cores * round);
        if (piece_bytes) {
            noc_async_write_multicast(piece_l1, multicast(piece_l1), piece_bytes, cores - 1);
            noc_async_write_barrier();
        }
        raise_all(landed_l1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landed_l1), cores * round);
    }
    void finish() const { noc_async_atomic_barrier(); }
};
