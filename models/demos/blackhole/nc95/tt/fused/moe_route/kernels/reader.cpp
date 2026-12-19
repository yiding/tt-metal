// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused MoE router tail, reader: the logits and bias tiles, the ones tile; then (N18 split, ROUTE_EH < ET) the
// top-k scan of expert tiles [EH, ET) of every row, its sorted lists to the writer (cb_rtop).
// Compile-time args: 0 ET (expert tiles); TensorAccessorArgs of logits, bias. Runtime args: their addresses.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "cbs.h"
#include "topk_scan.h"

using namespace mroute;

void kernel_main() {
    constexpr uint32_t ET = get_compile_time_arg_val(0);
    const uint32_t lg_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    constexpr auto lg_args = TensorAccessorArgs<1>();
    constexpr auto b_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
    const auto LG = TensorAccessor(lg_args, lg_addr);
    const auto B = TensorAccessor(b_args, b_addr);
    CircularBuffer(cb_lg).reserve_back(ET);
    CircularBuffer(cb_bias).reserve_back(ET);
    const uint32_t l = CircularBuffer(cb_lg).get_write_ptr(), lb = CircularBuffer(cb_bias).get_write_ptr();
    for (uint32_t i = 0; i < ET; ++i) {
        noc_async_read(LG.get_noc_addr(i), l + i * fp32_tile_bytes, fp32_tile_bytes);
        noc_async_read(B.get_noc_addr(i), lb + i * fp32_tile_bytes, fp32_tile_bytes);
    }
    CircularBuffer(cb_one).reserve_back(1);
    CoreLocalMem<volatile uint32_t> one(CircularBuffer(cb_one).get_write_ptr());
    for (uint32_t i = 0; i < fp32_tile_bytes / 4; ++i) {
        one[i] = 0x3F800000u;
    }
    CircularBuffer(cb_one).push_back(1);
    noc_async_read_barrier();
    CircularBuffer(cb_lg).push_back(ET);
    CircularBuffer(cb_bias).push_back(ET);
#if defined(ROUTE_EH)
    constexpr uint32_t EH = ROUTE_EH, T = ROUTE_T, KK = ROUTE_K;
    if constexpr (EH < ET) {
        CircularBuffer(cb_keys3).wait_front(ET);
        CircularBuffer(cb_rtop).reserve_back(1);
        uint32_t* rb = reinterpret_cast<uint32_t*>(CircularBuffer(cb_rtop).get_write_ptr());
        topk_scan<T, KK>(reinterpret_cast<const uint32_t*>(CircularBuffer(cb_keys3).get_read_ptr()), EH, ET, rb,
                         rb + T * KK);
        asm volatile("" ::: "memory");
        CircularBuffer(cb_rtop).push_back(1);
        CircularBuffer(cb_keys3).pop_front(ET);
    }
#endif
}
