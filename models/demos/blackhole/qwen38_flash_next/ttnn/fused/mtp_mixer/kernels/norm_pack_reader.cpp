// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 norm core reader, packed rows form (MT1; R <= 8 live rows): as norm_reader.cpp, but the tiles it hands
// the compute hold the four branches' rows in one tile, row b * 8 + r = token row r of branch b (r < R), every other
// row zero.  Mode 0 (the embedding group) replicates the embedding's row r into rows b * 8 + r of each of its tiles;
// mode 1 (the hidden group) gathers row r of branch b's tile into row b * 8 + r of the K tile's packed tile.  The
// statistics tiles are replicated the same way (row b * 8 + r = token row r: the hidden RMS is one per token over all
// four branches), so the post's per-row reduce, rsqrt and column-broadcast product give each packed row exactly the
// unpacked row's values.  Rows are moved by RISC copies in L1 (32 B per bf16 face row, 64 B per fp32 face row);
// the destination CB pages are zeroed once, and the copies always land on the same rows, so the padding stays zero.
// Compile-time args: 0 x cb, 1 stats cb, 2 gamma cb, 3 scaler cb, 4 eps cb, 5 reduce_factor, 6 stats tiles, 7 batch,
//   8 raw cb (scratch: the unpacked tiles as read), 9 live rows R, 10 mode, 11 local tiles per device, 12 staging pages
//   per device, 13 the group's first staging tile on a device (embedding 0, residual 40), 14 x cb pages,
//   15.. TensorAccessorArgs of the staging tensor, then of the gamma tensor.
// Runtime args: 0 staging addr, 1 gamma addr, 2 eps bits, 3 first K tile, 4 count, 5 first gamma page,
//   6.. the first page of each statistics tile's page pair.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_stats = get_compile_time_arg_val(1);
constexpr uint32_t cb_gamma = get_compile_time_arg_val(2);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(3);
constexpr uint32_t cb_eps = get_compile_time_arg_val(4);
constexpr uint32_t reduce_factor = get_compile_time_arg_val(5);
constexpr uint32_t stats_tiles = get_compile_time_arg_val(6);
constexpr uint32_t batch = get_compile_time_arg_val(7);
constexpr uint32_t cb_raw = get_compile_time_arg_val(8);
constexpr uint32_t live_rows = get_compile_time_arg_val(9);
constexpr uint32_t mode = get_compile_time_arg_val(10);
constexpr uint32_t local_tiles = get_compile_time_arg_val(11);
constexpr uint32_t stage_pages = get_compile_time_arg_val(12);
constexpr uint32_t group_stage = get_compile_time_arg_val(13);
constexpr uint32_t x_pages = get_compile_time_arg_val(14);
constexpr uint32_t BRANCHES = 4, SLOT = 8;
static_assert(live_rows >= 1 && live_rows <= SLOT, "packed rows take 1..8 live rows");

// Copy tile row `sq` of the tile at `src` to row `dq` of the tile at `dst`: a 32 x 32 tile of four 16 x 16 faces, row q
// in faces (q / 16) * 2 + {0, 1}, `row_bytes` per face row (32 bf16, 64 fp32).
template <uint32_t row_bytes>
FORCE_INLINE void copy_row(uint32_t dst, uint32_t dq, uint32_t src, uint32_t sq) {
    constexpr uint32_t face = 16 * row_bytes;
    for (uint32_t h = 0; h < 2; ++h) {
        volatile tt_l1_ptr uint32_t* d =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + ((dq >> 4) * 2 + h) * face + (dq & 15) * row_bytes);
        volatile tt_l1_ptr uint32_t* s =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + ((sq >> 4) * 2 + h) * face + (sq & 15) * row_bytes);
        for (uint32_t w = 0; w < row_bytes / 4; ++w) {
            d[w] = s[w];
        }
    }
}

FORCE_INLINE uint32_t stage_page(uint32_t k, uint32_t b) {
    return (k / local_tiles) * stage_pages + group_stage + b * local_tiles + (k % local_tiles);
}

void kernel_main() {
    constexpr auto stage_args = TensorAccessorArgs<15>();
    constexpr auto gamma_args = TensorAccessorArgs<stage_args.next_compile_time_args_offset()>();
    const auto stage = TensorAccessor(stage_args, get_arg_val<uint32_t>(0));
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(1));
    const uint32_t eps = get_arg_val<uint32_t>(2);
    const uint32_t first_k = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t first_gamma = get_arg_val<uint32_t>(5);

    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_scaler,
        ckernel::PoolType::AVG,
        ckernel::ReduceDim::REDUCE_ROW,
        reduce_factor>();
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps);

    const Noc noc;
    DataflowBuffer raw(cb_raw);
    raw.reserve_back(1);
    const uint32_t raw_base = raw.get_write_ptr();  // scratch only: never pushed
    DataflowBuffer stats(cb_stats);
    DataflowBuffer x(cb_x);
    const uint32_t stats_bytes = get_tile_size(cb_stats);
    const uint32_t x_bytes = get_tile_size(cb_x);
    // zero the statistics tiles and every x page once (the copies below only ever write the live packed rows)
    stats.reserve_back(stats_tiles);
    x.reserve_back(x_pages);
    noc.async_write_zeros(stats, stats_tiles * stats_bytes);
    noc.async_write_zeros(x, x_pages * x_bytes);
    noc.write_zeros_l1_barrier();
    {
        const uint32_t page_bytes = stats_bytes / 2;
        for (uint32_t s = 0; s < stats_tiles; ++s) {
            const uint32_t page = get_arg_val<uint32_t>(6 + s);
            for (uint32_t p = 0; p < 2; ++p) {
                noc.async_read(
                    stage, raw, page_bytes, {.page_id = page + p}, {.offset_bytes = s * stats_bytes + p * page_bytes});
            }
        }
        noc.async_read_barrier();
        const uint32_t dst = stats.get_write_ptr();
        for (uint32_t s = 0; s < stats_tiles; ++s) {
            for (uint32_t b = 0; b < BRANCHES; ++b) {
                for (uint32_t r = 0; r < live_rows; ++r) {
                    copy_row<64>(dst + s * stats_bytes, b * SLOT + r, raw_base + s * stats_bytes, r);
                }
            }
        }
        stats.push_back(stats_tiles);
    }
    DataflowBuffer g(cb_gamma);
    const uint32_t g_bytes = get_tile_size(cb_gamma);
    constexpr uint32_t raw_per_tile = mode == 0 ? 1 : BRANCHES;
    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t n = count - done < batch ? count - done : batch;
        x.reserve_back(n);
        g.reserve_back(n);
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t k = first_k + done + t;
            for (uint32_t b = 0; b < raw_per_tile; ++b) {
                noc.async_read(
                    stage, raw, x_bytes, {.page_id = stage_page(k, b)}, {.offset_bytes = (t * raw_per_tile + b) * x_bytes});
            }
            noc.async_read(gamma, g, g_bytes, {.page_id = first_gamma + done + t}, {.offset_bytes = t * g_bytes});
        }
        noc.async_read_barrier();
        const uint32_t xw = x.get_write_ptr();
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t b = 0; b < BRANCHES; ++b) {
                const uint32_t src = raw_base + (t * raw_per_tile + (mode == 0 ? 0 : b)) * x_bytes;
                for (uint32_t r = 0; r < live_rows; ++r) {
                    copy_row<32>(xw + t * x_bytes, b * SLOT + r, src, r);
                }
            }
        }
        x.push_back(n);
        g.push_back(n);
    }
}
