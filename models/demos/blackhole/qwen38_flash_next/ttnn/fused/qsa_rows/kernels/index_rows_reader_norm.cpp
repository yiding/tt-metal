// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_tail_rows, norm core reader: the constant tiles (1.0 reduce scaler, eps), the gamma rows, the index query tile
// row (do_query), and (do_key, pair 0) the pooling's inputs: the pool select tiles and the raw window [raw history |
// this pass's raw keys], whose raw-key half is also written to raw_rows (the chain's ttnn.copy of the raw keys).
// Compile-time args: 0 eps bits, then TensorAccessorArgs index_q, raw_key, history, pool_select, gamma_q, gamma_k,
// raw_rows. Runtime args: 0 index_q, 1 raw_key, 2 history, 3 pool_select, 4 gamma_q, 5 gamma_k, 6 raw_rows addresses,
// 7 first tile of the pair's index query head in index_q, 8 first tile of the raw key in raw_key, 9 do_key, 10 do_query.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "index_rows_cbs.h"

using namespace index_rows;

void kernel_main() {
    const uint32_t index_query_addr = get_arg_val<uint32_t>(0);
    const uint32_t raw_key_addr = get_arg_val<uint32_t>(1);
    const uint32_t history_addr = get_arg_val<uint32_t>(2);
    const uint32_t pool_select_addr = get_arg_val<uint32_t>(3);
    const uint32_t gamma_query_addr = get_arg_val<uint32_t>(4);
    const uint32_t gamma_key_addr = get_arg_val<uint32_t>(5);
    const uint32_t raw_rows_addr = get_arg_val<uint32_t>(6);
    const uint32_t query_first_tile = get_arg_val<uint32_t>(7);
    const uint32_t raw_key_first_tile = get_arg_val<uint32_t>(8);
    const uint32_t do_key = get_arg_val<uint32_t>(9);
    const uint32_t do_query = get_arg_val<uint32_t>(10);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    constexpr auto index_query_args = TensorAccessorArgs<1>();
    constexpr auto raw_key_args = TensorAccessorArgs<index_query_args.next_compile_time_args_offset()>();
    constexpr auto history_args = TensorAccessorArgs<raw_key_args.next_compile_time_args_offset()>();
    constexpr auto pool_select_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    constexpr auto gamma_query_args = TensorAccessorArgs<pool_select_args.next_compile_time_args_offset()>();
    constexpr auto gamma_key_args = TensorAccessorArgs<gamma_query_args.next_compile_time_args_offset()>();
    constexpr auto raw_rows_args = TensorAccessorArgs<gamma_key_args.next_compile_time_args_offset()>();
    const auto index_query = TensorAccessor(index_query_args, index_query_addr);
    const auto raw_key = TensorAccessor(raw_key_args, raw_key_addr);
    const auto history = TensorAccessor(history_args, history_addr);
    const auto pool_select = TensorAccessor(pool_select_args, pool_select_addr);
    const auto gamma_query = TensorAccessor(gamma_query_args, gamma_query_addr);
    const auto gamma_key = TensorAccessor(gamma_key_args, gamma_key_addr);
    const auto raw_rows = TensorAccessor(raw_rows_args, raw_rows_addr);
    const Noc noc;

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);

    if (do_query) {
        CircularBuffer(cb_gamma_q).reserve_back(head_tiles);
        CircularBuffer(cb_x).reserve_back(head_tiles);
        for (uint32_t c = 0; c < head_tiles; ++c) {
            noc.async_read(
                gamma_query,
                CircularBuffer(cb_gamma_q),
                gamma_query.get_aligned_page_size(),
                {.page_id = c},
                {.offset_bytes = c * tile_bytes});
            noc.async_read(
                index_query,
                CircularBuffer(cb_x),
                index_query.get_aligned_page_size(),
                {.page_id = query_first_tile + c},
                {.offset_bytes = c * tile_bytes});
        }
        noc.async_read_barrier();
        CircularBuffer(cb_gamma_q).push_back(head_tiles);
        CircularBuffer(cb_x).push_back(head_tiles);
    }

    if (do_key) {
        CircularBuffer(cb_gamma_k).reserve_back(head_tiles);
        CircularBuffer(cb_psel).reserve_back(psel_tiles);
        CircularBuffer(cb_window).reserve_back(window_tiles);
        for (uint32_t c = 0; c < head_tiles; ++c) {
            noc.async_read(
                gamma_key,
                CircularBuffer(cb_gamma_k),
                gamma_key.get_aligned_page_size(),
                {.page_id = c},
                {.offset_bytes = c * tile_bytes});
            noc.async_read(
                history,
                CircularBuffer(cb_window),
                history.get_aligned_page_size(),
                {.page_id = c},
                {.offset_bytes = c * tile_bytes});
            noc.async_read(
                raw_key,
                CircularBuffer(cb_window),
                raw_key.get_aligned_page_size(),
                {.page_id = raw_key_first_tile + c},
                {.offset_bytes = (head_tiles + c) * tile_bytes});
        }
        for (uint32_t t = 0; t < psel_tiles; ++t) {
            noc.async_read(
                pool_select,
                CircularBuffer(cb_psel),
                pool_select.get_aligned_page_size(),
                {.page_id = t},
                {.offset_bytes = t * tile_bytes});
        }
        noc.async_read_barrier();
        // this pass's raw keys, kept for the next pass's history (commit_verify)
        for (uint32_t c = 0; c < head_tiles; ++c) {
            noc.async_write(
                CircularBuffer(cb_window),
                raw_rows,
                raw_rows.get_aligned_page_size(),
                {.offset_bytes = (head_tiles + c) * tile_bytes},
                {.page_id = c});
        }
        noc.async_write_barrier();
        CircularBuffer(cb_gamma_k).push_back(head_tiles);
        CircularBuffer(cb_psel).push_back(psel_tiles);
        CircularBuffer(cb_window).push_back(window_tiles);
    }
}
