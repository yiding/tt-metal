// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows norm_down writer (P2). Per sub-block of m <= mb row tiles, per K block kb (branch b, columns c0..): each
// row's normalized tiles (in compute order) to pages r * flat_tiles + b * hidden_tiles + c0 + t of the flat
// [1, 1, rows, branches * hidden] normalized rows; after the last K block each row's fp32 partial tiles to pages
// r * n_tiles + n of [1, 1, rows, n_tiles * 32].
// Named compile-time args: cb_nrm, cb_out, hidden_tiles, k_block, n_tiles, branches, mb. Compile-time args:
// TensorAccessorArgs of normalized, partial, chained. Runtime args: 0 normalized addr, 1 partial addr, 2 first row
// tile, 3 row tiles.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t nrm_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_row = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_nrm = get_named_compile_time_arg_val("cb_nrm");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t k_block = get_named_compile_time_arg_val("k_block");
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t mb = get_named_compile_time_arg_val("mb");
    constexpr uint32_t blocks_per_branch = hidden_tiles / k_block;
    constexpr uint32_t k_blocks = branches * blocks_per_branch;
    constexpr uint32_t flat_tiles = branches * hidden_tiles;
    constexpr auto nrm_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<nrm_args.next_compile_time_args_offset()>();
    const auto nrm = TensorAccessor(nrm_args, nrm_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t nrm_bytes = get_tile_size(cb_nrm);
    const uint32_t out_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer nrm_cb(cb_nrm);
    DataflowBuffer out_cb(cb_out);
    for (uint32_t r0 = first_row; r0 < first_row + rows; r0 += mb) {
        const uint32_t m = (first_row + rows - r0) < mb ? (first_row + rows - r0) : mb;
        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            const uint32_t col0 = (kb / blocks_per_branch) * hidden_tiles + (kb % blocks_per_branch) * k_block;
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t first_page = (r0 + i) * flat_tiles + col0;
                for (uint32_t t = 0; t < k_block; t += 2) {
                    nrm_cb.wait_front(2);
                    noc.async_write(nrm_cb, nrm, nrm_bytes, {.offset_bytes = 0}, {.page_id = first_page + t});
                    noc.async_write(nrm_cb, nrm, nrm_bytes, {.offset_bytes = nrm_bytes}, {.page_id = first_page + t + 1});
                    noc.async_writes_flushed();
                    nrm_cb.pop_front(2);
                }
            }
        }
        for (uint32_t i = 0; i < m; ++i) {
            out_cb.wait_front(n_tiles);
            for (uint32_t n = 0; n < n_tiles; ++n) {
                noc.async_write(out_cb, out, out_bytes, {.offset_bytes = n * out_bytes}, {.page_id = (r0 + i) * n_tiles + n});
            }
            noc.async_writes_flushed();
            out_cb.pop_front(n_tiles);
        }
    }
    noc.async_write_barrier();
}
