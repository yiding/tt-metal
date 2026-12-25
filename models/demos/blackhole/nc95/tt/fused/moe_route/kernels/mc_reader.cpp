// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused MoE router tail, multi-core form (N40), reader (every core): this core's G logits and bias tiles
// [tile0, tile0 + G); the merge core also the ones tile (1 / sum broadcast); the other cores then wait for the merge
// core's k-th keys (cb_thr, semaphore 2) and build the mask tile from them (as the single-core writer does).
// Compile-time args: 0 G, 1 T; TensorAccessorArgs of logits, bias. Runtime args: their addresses, tile0, merge.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "cbs.h"
#include "route_zone.h"

using namespace mroute;

void kernel_main() {
    RZONE("r-rd-all")
    constexpr uint32_t G = get_compile_time_arg_val(0);
    constexpr uint32_t T = get_compile_time_arg_val(1);
    const uint32_t lg_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile0 = get_arg_val<uint32_t>(2);
    const uint32_t merge = get_arg_val<uint32_t>(3);
    constexpr auto lg_args = TensorAccessorArgs<2>();
    constexpr auto b_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
    const auto LG = TensorAccessor(lg_args, lg_addr);
    const auto B = TensorAccessor(b_args, b_addr);
    RZB("r-rd-in")
    CircularBuffer(cb_lg).reserve_back(G);
    CircularBuffer(cb_bias).reserve_back(G);
    const uint32_t l = CircularBuffer(cb_lg).get_write_ptr(), lb = CircularBuffer(cb_bias).get_write_ptr();
    for (uint32_t i = 0; i < G; ++i) {
        noc_async_read(LG.get_noc_addr(tile0 + i), l + i * fp32_tile_bytes, fp32_tile_bytes);
        noc_async_read(B.get_noc_addr(tile0 + i), lb + i * fp32_tile_bytes, fp32_tile_bytes);
    }
    if (merge) {
        CircularBuffer(cb_one).reserve_back(1);
        CoreLocalMem<volatile uint32_t> one(CircularBuffer(cb_one).get_write_ptr());
        for (uint32_t i = 0; i < fp32_tile_bytes / 4; ++i) {
            one[i] = 0x3F800000u;
        }
        CircularBuffer(cb_one).push_back(1);
    }
    noc_async_read_barrier();
    CircularBuffer(cb_lg).push_back(G);
    CircularBuffer(cb_bias).push_back(G);
    RZE
    if (!merge) {
        // the merge core wrote row t's k-th key (fp32 bits) to word t of this core's cb_thr page, then semaphore 2
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        RZB("r-rd-thrwait")
        noc_semaphore_wait(sp, 1);
        RZE
        noc_semaphore_set(sp, 0);
        RZONE("r-rd-mask")
        CoreLocalMem<volatile uint32_t> thr(CircularBuffer(cb_thr).get_write_ptr());
        CircularBuffer(cb_mask).reserve_back(1);
        CoreLocalMem<volatile uint32_t> m(CircularBuffer(cb_mask).get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t v = thr[t];
            for (uint32_t c = 0; c < 16; ++c) {
                m[t * 16 + c] = v;
                m[256 + t * 16 + c] = v;
            }
        }
        CircularBuffer(cb_mask).push_back(1);
    }
}
