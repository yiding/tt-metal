// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 norm core reader (rmsnorm_post_allgather's reader for one RMS group on the full gathered width): the
// AVG row-reduce scaler 1/reduce_factor in the bf16 scaler CB (calculate_and_prepare_reduce_scaler, as the post reader),
// the bf16 eps column tile (generate_bcast_col_scalar), the group's fp32 statistics tiles (each two bf16 pages of the
// gathered staging tensor), then the core's `count` raw input tiles (consecutive staging pages) and their fp32 gamma
// tiles (consecutive pages of the replicated full-width gamma; row 0 used), `batch` at a time.
// Compile-time args: 0 x cb, 1 stats cb, 2 gamma cb, 3 scaler cb, 4 eps cb, 5 reduce_factor, 6 stats tiles, 7 batch,
//   8.. TensorAccessorArgs of the staging tensor, then of the gamma tensor.
// Runtime args: 0 staging addr, 1 gamma addr, 2 eps bits, 3 first x page, 4 count, 5 first gamma page,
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

void kernel_main() {
    constexpr auto stage_args = TensorAccessorArgs<8>();
    constexpr auto gamma_args = TensorAccessorArgs<stage_args.next_compile_time_args_offset()>();
    const auto stage = TensorAccessor(stage_args, get_arg_val<uint32_t>(0));
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(1));
    const uint32_t eps = get_arg_val<uint32_t>(2);
    const uint32_t first_x = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t first_gamma = get_arg_val<uint32_t>(5);

    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_scaler,
        ckernel::PoolType::AVG,
        ckernel::ReduceDim::REDUCE_ROW,
        reduce_factor>();
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps);

    const Noc noc;
    {
        DataflowBuffer stats(cb_stats);
        const uint32_t stats_bytes = get_tile_size(cb_stats);
        const uint32_t page_bytes = stats_bytes / 2;
        stats.reserve_back(stats_tiles);
        for (uint32_t s = 0; s < stats_tiles; ++s) {
            const uint32_t page = get_arg_val<uint32_t>(6 + s);
            for (uint32_t p = 0; p < 2; ++p) {
                noc.async_read(
                    stage, stats, page_bytes, {.page_id = page + p}, {.offset_bytes = s * stats_bytes + p * page_bytes});
            }
        }
        noc.async_read_barrier();
        stats.push_back(stats_tiles);
    }
    DataflowBuffer x(cb_x);
    DataflowBuffer g(cb_gamma);
    const uint32_t x_bytes = get_tile_size(cb_x);
    const uint32_t g_bytes = get_tile_size(cb_gamma);
    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t n = count - done < batch ? count - done : batch;
        x.reserve_back(n);
        g.reserve_back(n);
        for (uint32_t t = 0; t < n; ++t) {
            noc.async_read(stage, x, x_bytes, {.page_id = first_x + done + t}, {.offset_bytes = t * x_bytes});
            noc.async_read(gamma, g, g_bytes, {.page_id = first_gamma + done + t}, {.offset_bytes = t * g_bytes});
        }
        noc.async_read_barrier();
        x.push_back(n);
        g.push_back(n);
    }
}
