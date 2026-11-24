// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared helpers for the dual-NoC K gather. The reader and writer each gather one half of every K chunk on
// their own (factory-assigned) NoC into the same shared cb_k_rm L1. Include after dataflow_api.h and
// experimental_device_api.hpp (the reader/writer already do).
#pragma once

#include <stdint.h>
#include "api/tile_constants.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"

#include "block_cyclic_remap.hpp"  // tt::block_cyclic::logical_to_physical_page (invP remap, rows)

namespace sparse_sdpa {

// Per-NoC trid-ring depths for each gather half. Raw tiled rows favor a shallow ring; packed scaled rows
// benefit from more outstanding reads because each transfer is smaller and has reconstruction work to overlap.
constexpr uint32_t K_TRID_RING = 4;
constexpr uint32_t SCALED_K_TRID_RING = 8;

// Offset, in tile elements, of column zero for a logical row in the four-face tile layout.
FORCE_INLINE uint32_t tile_col0_offset(uint32_t row) {
    const uint32_t face_row = row % tt::constants::FACE_HEIGHT;
    const uint32_t face_row_group = row / tt::constants::FACE_HEIGHT;
    constexpr uint32_t face_columns = tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH;
    return face_row_group * face_columns * tt::constants::FACE_HW + face_row * tt::constants::FACE_WIDTH;
}

template <uint32_t ScaleBlocks>
FORCE_INLINE void scatter_packed_scales(
    uint32_t packed_l1,
    uint32_t scale_tiles_l1,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t packed_row_bytes,
    uint32_t latent_row_bytes) {
    volatile tt_l1_ptr uint32_t* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packed_l1);
    volatile tt_l1_ptr uint32_t* scale_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale_tiles_l1);
    const uint32_t packed_row_words = packed_row_bytes / sizeof(uint32_t);
    const uint32_t latent_row_words = latent_row_bytes / sizeof(uint32_t);
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const uint32_t tile_row_offset = tile_col0_offset(row);
        volatile tt_l1_ptr uint32_t* row_scales = packed + row * packed_row_words + latent_row_words;
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = row_scales[block];
        }
    }
}

template <uint32_t ScaleBlocks>
FORCE_INLINE void clear_scale_rows(uint32_t scale_tiles_l1, uint32_t row_begin, uint32_t row_end) {
    volatile tt_l1_ptr uint32_t* scale_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale_tiles_l1);
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const uint32_t tile_row_offset = tile_col0_offset(row);
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = 0;
        }
    }
}

// L1 KV staging (sparse_sdpa_common.hpp namespace stage): the window of cache rows [base, base + rows) is held in the
// worker cores' L1, window row r on core r % N at l1_addr + (r / N) * row bytes; coords[i] is core i's packed NoC
// address.
struct L1Stage {
    uint32_t base = 0;
    uint32_t rows = 0;  // 0: nothing staged (every key comes from DRAM)
    uint32_t l1_addr = 0;
    volatile tt_l1_ptr uint32_t* coords = nullptr;
};

// Copy this core's slots [slot_lo, slot_hi) of the window into L1: slot j holds window row core_index + j * N (cache
// row base + that; page_offset selects an indexed cache's slot), clipped to the window's `rows`.
template <uint32_t NumCores, typename Accessor>
FORCE_INLINE void stage_rows(
    Noc& noc,
    const Accessor& kv,
    const L1Stage& stage,
    uint32_t core_index,
    uint32_t slot_lo,
    uint32_t slot_hi,
    uint32_t k_row_bytes,
    uint32_t page_offset) {
    const UnicastEndpoint local_l1;
    for (uint32_t j = slot_lo; j < slot_hi; ++j) {
        const uint32_t rel = core_index + j * NumCores;
        if (rel >= stage.rows) {
            break;
        }
        noc.async_read(
            kv,
            local_l1,
            k_row_bytes,
            {.page_id = page_offset + stage.base + rel},
            {.addr = stage.l1_addr + j * k_row_bytes});
    }
    noc.async_read_barrier();
}

// The staging barrier: count this RISC's slice as staged on the first core; the first core's reader (`release`)
// waits for every arrival (2 per core) and then releases every core; `wait` blocks until this core is released.
FORCE_INLINE void stage_barrier(
    Noc& noc,
    uint32_t first_x,
    uint32_t first_y,
    uint32_t count_sem_addr,
    uint32_t go_sem_addr,
    uint32_t num_cores,
    volatile tt_l1_ptr uint32_t* coords,
    bool release,
    bool wait) {
    const uint8_t noc_id = noc.get_noc_id();
    noc_semaphore_inc(get_noc_addr(first_x, first_y, count_sem_addr, noc_id), 1, noc_id);
    noc_async_atomic_barrier(noc_id);
    if (release) {
        volatile tt_l1_ptr uint32_t* arrivals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_sem_addr);
        noc_semaphore_wait(arrivals, 2 * num_cores);
        noc_semaphore_set(arrivals, 0);
        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t xy = coords[c];
            noc_semaphore_inc(
                get_noc_addr(xy & stage::COORD_MASK, xy >> stage::COORD_SHIFT, go_sem_addr, noc_id), 1, noc_id);
        }
        noc_async_atomic_barrier(noc_id);
    }
    if (wait) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_sem_addr), 1);
    }
}

template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t RingDepth,
    bool Staged = false,
    uint32_t StageNumCores = 1,
    typename Accessor>
FORCE_INLINE void trid_ring_gather(
    Noc& noc,
    const Accessor& kv,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t k_row_bytes,
    uint32_t page_offset,
    const L1Stage& stage = L1Stage{}) {
    constexpr uint32_t D = RingDepth;
    const UnicastEndpoint local_l1;
    const uint32_t cnt = hi - lo;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t p = lo + i;
        const uint32_t trid = (i % D) + 1;
        if (i >= D) {
            experimental::async_read_barrier_with_trid(noc, trid);  // free this trid slot before reuse
        }
        experimental::set_read_trid(noc, trid);
        if constexpr (Staged) {
            static_assert(!BlockCyclic, "L1 KV staging reads natural-order rows");
            const uint32_t rel = idx_ptr[base + p] - stage.base;
            if (rel < stage.rows) {
                // A staged key: read the row from its owner core's L1 (same trid accounting as a DRAM read).
                const uint32_t slot = rel / StageNumCores;  // a compile-time divisor: multiply + shift
                const uint32_t xy = stage.coords[rel - slot * StageNumCores];
                const uint32_t offset = slot * k_row_bytes;
                noc_async_read(
                    get_noc_addr(
                        xy & stage::COORD_MASK, xy >> stage::COORD_SHIFT, stage.l1_addr + offset, noc.get_noc_id()),
                    dst_l1 + p * k_row_bytes,
                    k_row_bytes,
                    noc.get_noc_id());
                continue;
            }
        }
        const uint32_t page =
            tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(
                idx_ptr[base + p]);
        noc.async_read(kv, local_l1, k_row_bytes, {.page_id = page_offset + page}, {.addr = dst_l1 + p * k_row_bytes});
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        experimental::async_read_barrier_with_trid(noc, ((cnt - to_drain + d) % D) + 1);
    }
    experimental::set_read_trid(noc, 0);  // restore untagged
}

}  // namespace sparse_sdpa
