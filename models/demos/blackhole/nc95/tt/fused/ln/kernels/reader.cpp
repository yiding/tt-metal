// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused LayerNorm, reader (adapted from tt/fused/resid's reader): this core's K hidden tiles of x, of the weight
// and of the bias (rows replicated); the ones tile; then, per partial (x, x^2), waits until all N cores have delivered
// theirs (semaphore p) and hands the gathered tiles to compute.
// Compile-time args: 0 K, 1 N, 2 x page bytes; TensorAccessorArgs of x, w, b.
// Runtime args: addresses of x, w, b; first hidden tile k0; semaphore ids 0, 1.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "cbs.h"

using namespace ln;

namespace {
constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr uint32_t x_bytes = get_compile_time_arg_val(2);
constexpr uint32_t G = (N + 3) / 4;
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_arg_val<uint32_t>(2);
    const uint32_t k0 = get_arg_val<uint32_t>(3);
    const uint32_t sem[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto X = TensorAccessor(x_args, x_addr);
    const auto W = TensorAccessor(w_args, w_addr);
    const auto B = TensorAccessor(b_args, b_addr);

    CircularBuffer(cb_x).reserve_back(K);
    const uint32_t lx = CircularBuffer(cb_x).get_write_ptr();
    for (uint32_t k = 0; k < K; ++k) {
        noc_async_read(X.get_noc_addr(k0 + k), lx + k * x_bytes, x_bytes);
    }
    CircularBuffer(cb_nw).reserve_back(2 * K);
    const uint32_t ln_ = CircularBuffer(cb_nw).get_write_ptr();
    for (uint32_t k = 0; k < K; ++k) {
        noc_async_read(W.get_noc_addr(k0 + k), ln_ + k * fp32_tile_bytes, fp32_tile_bytes);
        noc_async_read(B.get_noc_addr(k0 + k), ln_ + (K + k) * fp32_tile_bytes, fp32_tile_bytes);
    }
    CircularBuffer(cb_one).reserve_back(1);
    CoreLocalMem<volatile uint32_t> one(CircularBuffer(cb_one).get_write_ptr());
    for (uint32_t i = 0; i < fp32_tile_bytes / 4; ++i) {
        one[i] = 0x3F800000u;
    }
    CircularBuffer(cb_one).push_back(1);
    noc_async_read_barrier();
    CircularBuffer(cb_x).push_back(K);
    CircularBuffer(cb_nw).push_back(2 * K);
    for (uint32_t p = 0; p < 2; ++p) {
        CircularBuffer(cb_gat).reserve_back(G);
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem[p]));
        noc_semaphore_wait(sp, N);
        noc_semaphore_set(sp, 0);
        CircularBuffer(cb_gat).push_back(G);
    }
}
