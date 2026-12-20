// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused LayerNorm, writer (adapted from tt/fused/resid's writer): per partial (x, x^2), face 0 of this core's
// partial row sums to slot `me` of every core's gather CB (+ that core's semaphore p), then the normed output tiles.
// Compile-time args: 0 K, 1 N; TensorAccessorArgs of out.
// Runtime args: out address; first hidden tile k0; my index; semaphore ids 0, 1; then per core of the N: NoC 0 x, y,
// NoC 1 x, y (the pair of this kernel's NoC is used); then (N29) the activation width-shard copy address (0: none),
// tiles per shard core, shard core count and per shard core NoC 0 x, y, NoC 1 x, y: hidden tile t also goes to slot
// t % TPC of shard core t / TPC.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "cbs.h"

using namespace ln;

namespace {
constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr uint32_t G = (N + 3) / 4;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t k0 = get_arg_val<uint32_t>(1);
    const uint32_t me = get_arg_val<uint32_t>(2);
    const uint32_t sem[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)};
    constexpr uint32_t noc_base = 5;
    constexpr auto o_args = TensorAccessorArgs<2>();
    const auto O = TensorAccessor(o_args, out_addr);

    const uint32_t gat_base = CircularBuffer(cb_gat).get_write_ptr();
    const uint32_t slot = (me / 4) * fp32_tile_bytes + (me % 4) * face_bytes_fp32;
    for (uint32_t p = 0; p < 2; ++p) {
        CircularBuffer(cb_part).wait_front(1);
        const uint32_t src = CircularBuffer(cb_part).get_read_ptr();
        const uint32_t dst = gat_base + p * G * fp32_tile_bytes + slot;
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index),
                           y = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index + 1);
            noc_async_write(src, get_noc_addr(x, y, dst), face_bytes_fp32);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index),
                           y = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index + 1);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem[p])), 1);
        }
        CircularBuffer(cb_part).pop_front(1);
    }
    CircularBuffer(cb_out).wait_front(K);
    const uint32_t l = CircularBuffer(cb_out).get_read_ptr();
    for (uint32_t k = 0; k < K; ++k) {
        noc_async_write(l + k * bf16_tile_bytes, O.get_noc_addr(k0 + k), bf16_tile_bytes);
    }
    constexpr uint32_t sb = noc_base + 4 * N;
    const uint32_t sh_addr = get_arg_val<uint32_t>(sb), tpc = get_arg_val<uint32_t>(sb + 1);
    if (sh_addr != 0) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t t = k0 + k, c = t / tpc;
            const uint32_t x = get_arg_val<uint32_t>(sb + 3 + 4 * c + 2 * noc_index),
                           y = get_arg_val<uint32_t>(sb + 3 + 4 * c + 2 * noc_index + 1);
            noc_async_write(l + k * bf16_tile_bytes, get_noc_addr(x, y, sh_addr + (t % tpc) * bf16_tile_bytes), bf16_tile_bytes);
        }
    }
    noc_async_write_barrier();
    CircularBuffer(cb_out).pop_front(K);
    noc_async_atomic_barrier();
}
