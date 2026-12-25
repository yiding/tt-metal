// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 head argmax, reader: rows 0..T-1 of this core's logit tiles [g0, g0 + ng) (faces 0 and 1 only, T <= 16), in
// batches of up to `batch` tiles; page = [face 0 rows | face 1 rows] (T * 128 bytes). Core 0 also reads the card's
// first global vocab index (element 0 of its vocab_ar shard) into cb_misc word 0.
// Compile-time args: 0 T, 1 batch; TensorAccessorArgs of lg, ar.
// Runtime args: lg address, ar address, g0, ng, is_owner.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(1);
constexpr uint32_t cb_lg = 0, cb_misc = 3;
constexpr uint32_t row_bytes = 64, face_bytes = 1024, page = T * 2 * row_bytes;
}  // namespace

void kernel_main() {
    const uint32_t lg_addr = get_arg_val<uint32_t>(0);
    const uint32_t ar_addr = get_arg_val<uint32_t>(1);
    const uint32_t g0 = get_arg_val<uint32_t>(2);
    const uint32_t ng = get_arg_val<uint32_t>(3);
    const uint32_t is_owner = get_arg_val<uint32_t>(4);
    constexpr auto lg_args = TensorAccessorArgs<2>();
    constexpr auto ar_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
    const auto LG = TensorAccessor(lg_args, lg_addr);
    const auto AR = TensorAccessor(ar_args, ar_addr);
    if (is_owner) {
        CircularBuffer(cb_misc).reserve_back(1);
        noc_async_read(AR.get_noc_addr(0), CircularBuffer(cb_misc).get_write_ptr(), row_bytes);
        noc_async_read_barrier();
        CircularBuffer(cb_misc).push_back(1);
    }
    for (uint32_t b = 0; b < ng; b += batch) {
        const uint32_t n = ng - b < batch ? ng - b : batch;
        CircularBuffer(cb_lg).reserve_back(n);
        const uint32_t l1 = CircularBuffer(cb_lg).get_write_ptr();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t g = g0 + b + i;
            noc_async_read(LG.get_noc_addr(g, 0), l1 + i * page, T * row_bytes);
            noc_async_read(LG.get_noc_addr(g, face_bytes), l1 + i * page + T * row_bytes, T * row_bytes);
        }
        noc_async_read_barrier();
        CircularBuffer(cb_lg).push_back(n);
    }
}
