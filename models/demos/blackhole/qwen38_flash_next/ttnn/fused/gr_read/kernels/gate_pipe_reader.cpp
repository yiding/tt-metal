// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// low_rank_gate's pipelined gate core (TP2): the reader.  Streams the up weight one branch column (k_tiles tiles, K
// order) at a time and pushes it per branch, so the compute starts on a branch while the next one streams.  The
// branches are taken in a rotated order (slot i holds branch (i + rot) % branches): cores with different `rot` read
// different DRAM banks at the same time (up branch b's columns live in banks 2b, 2b + 1 at TP2).  With `k_split` <
// k_tiles this RISC reads K tiles [0, k_split) of each column and the writer RISC the rest on the other NoC (into the
// same CB pages, gate_pipe_writer.cpp), raising the local semaphore `half_sem` per column; the push waits for it.
// Also generates the zero tile and reads the core's normalized tiles (one per branch, branch order) after the first
// column.
// Compile-time args: 0 normalized cb, 1 weight cb, 2 k_tiles (the column's nonzero K tiles: GATE_K_TILES), 3 branches, 4 zero cb, 5 k_split, 6 half semaphore id,
//   7.. two TensorAccessorArgs sets (normalized, up).
// Runtime args: 0 normalized addr, 1 normalized first page, 2 normalized branch stride, 3 up addr, 4 up first page,
//   5 up K stride (pages per weight row), 6 up branch stride, 7 rot.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

constexpr uint32_t nws_cb = get_compile_time_arg_val(0);
constexpr uint32_t weight_cb = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t branches = get_compile_time_arg_val(3);
constexpr uint32_t zero_cb = get_compile_time_arg_val(4);
constexpr uint32_t k_split = get_compile_time_arg_val(5);
constexpr uint32_t half_sem_id = get_compile_time_arg_val(6);

void kernel_main() {
    constexpr auto nws_args = TensorAccessorArgs<7>();
    constexpr auto up_args = TensorAccessorArgs<nws_args.next_compile_time_args_offset()>();
    const uint32_t up_first = get_arg_val<uint32_t>(4);
    const uint32_t up_k_stride = get_arg_val<uint32_t>(5);
    const uint32_t up_branch_stride = get_arg_val<uint32_t>(6);
    const uint32_t rot = get_arg_val<uint32_t>(7);
    const auto up = TensorAccessor(up_args, get_arg_val<uint32_t>(3));
    const Noc noc;
    DataflowBuffer weight(weight_cb);
    const uint32_t tile_bytes = get_tile_size(weight_cb);
    Semaphore<> half(half_sem_id);

    dataflow_kernel_lib::prepare_zero_tile<zero_cb>();
    for (uint32_t i = 0; i < branches; ++i) {
        const uint32_t b = (i + rot) % branches;
        weight.reserve_back(k_tiles);
        for (uint32_t kt = 0; kt < k_split; ++kt) {
            noc.async_read(
                up,
                weight,
                tile_bytes,
                {.page_id = up_first + b * up_branch_stride + kt * up_k_stride},
                {.offset_bytes = kt * tile_bytes});
        }
        noc.async_read_barrier();
        if constexpr (k_split < k_tiles) {
            half.wait_min(i + 1);
        }
        weight.push_back(k_tiles);
        if (i == 0) {
            // the normalized tiles: the first branch's product needs them
            const auto nws = TensorAccessor(nws_args, get_arg_val<uint32_t>(0));
            const uint32_t nws_first = get_arg_val<uint32_t>(1);
            const uint32_t nws_stride = get_arg_val<uint32_t>(2);
            DataflowBuffer nws_buf(nws_cb);
            const uint32_t nws_bytes = get_tile_size(nws_cb);
            nws_buf.reserve_back(branches);
            for (uint32_t c = 0; c < branches; ++c) {
                noc.async_read(
                    nws, nws_buf, nws_bytes, {.page_id = nws_first + c * nws_stride}, {.offset_bytes = c * nws_bytes});
            }
            noc.async_read_barrier();
            nws_buf.push_back(branches);
        }
    }
}
