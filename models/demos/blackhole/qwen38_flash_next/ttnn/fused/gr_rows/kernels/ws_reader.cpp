// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows write_stats reader (P1). Unit u = row tile r (a core runs units [first, first + units)). Per unit: the
// injection tile of r (staged once), the block row's hidden_tiles tiles (one push, kept by the compute for the four
// branches), then per branch b the coefficient page (the staged injection tile with column b copied into column 0, as
// gr_write's reader builds it) and the residual tiles (b, r, 0..hidden_tiles) in pushes of `batch`. The fp32 reduce
// scaler (1.0, the rms_norm_pre_all_gather reader's) is generated once.
// Named compile-time args: cb_block, cb_res, cb_coef, cb_inj, cb_scaler, hidden_tiles, branches, row_tiles, batch.
// Compile-time args: TensorAccessorArgs of block, residual, injection, chained from 0.
// Runtime args: 0 block addr, 1 residual addr, 2 injection addr, 3 first unit, 4 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    const uint32_t block_addr = get_arg_val<uint32_t>(0);
    const uint32_t residual_addr = get_arg_val<uint32_t>(1);
    const uint32_t injection_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_unit = get_arg_val<uint32_t>(3);
    const uint32_t units = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_inj = get_named_compile_time_arg_val("cb_inj");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    static_assert(hidden_tiles % batch == 0, "the residual pushes divide the branch row");

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);

    constexpr auto block_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();
    constexpr auto injection_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    const auto block = TensorAccessor(block_args, block_addr);
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto injection = TensorAccessor(injection_args, injection_addr);
    const uint32_t tile_bytes = get_tile_size(cb_block);
    const Noc noc;
    DataflowBuffer block_cb(cb_block);
    DataflowBuffer res_cb(cb_res);
    DataflowBuffer coef_cb(cb_coef);
    DataflowBuffer inj_cb(cb_inj);
    inj_cb.reserve_back(1);  // scratch for the whole program: never pushed
    const uint32_t staged_addr = inj_cb.get_write_ptr();

    for (uint32_t r = first_unit; r < first_unit + units; ++r) {
        noc.async_read(injection, inj_cb, tile_bytes, {.page_id = r}, {.offset_bytes = 0});
        block_cb.reserve_back(hidden_tiles);
        for (uint32_t c = 0; c < hidden_tiles; ++c) {
            noc.async_read(block, block_cb, tile_bytes, {.page_id = r * hidden_tiles + c}, {.offset_bytes = c * tile_bytes});
        }
        noc.async_read_barrier();
        block_cb.push_back(hidden_tiles);
        for (uint32_t b = 0; b < branches; ++b) {
            coef_cb.reserve_back(1);
            {
                // the staged injection tile, then column 0 <- column b (bf16 element (i, j) is 16-bit word
                // (i >> 4) * 512 + (j >> 4) * 256 + (i & 15) * 16 + (j & 15))
                const CoreLocalMem<volatile uint32_t> source(staged_addr);
                const CoreLocalMem<volatile uint32_t> target(coef_cb.get_write_ptr());
                for (uint32_t w = 0; w < tile_bytes / 4; ++w) {
                    target[w] = source[w];
                }
                const CoreLocalMem<volatile uint16_t> words(coef_cb.get_write_ptr());
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t row_start = (i >> 4) * 512 + (i & 15) * 16;
                    words[row_start] = words[row_start + b];
                }
            }
            coef_cb.push_back(1);
            const uint32_t first_page = (b * row_tiles + r) * hidden_tiles;
            for (uint32_t c = 0; c < hidden_tiles; c += batch) {
                res_cb.reserve_back(batch);
                for (uint32_t i = 0; i < batch; ++i) {
                    noc.async_read(
                        residual, res_cb, tile_bytes, {.page_id = first_page + c + i}, {.offset_bytes = i * tile_bytes});
                }
                noc.async_read_barrier();
                res_cb.push_back(batch);
            }
        }
    }
}
