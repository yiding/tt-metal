// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 matmul core reader: streams the core's weight column (k_tiles tiles, pages first + k * stride of the
// interleaved [K, N] weight, `batch` per push) into the weight CB while the norm cores normalise, then waits until
// `senders` norm cores have raised the semaphore (their multicast activation tiles have landed in the activation CB)
// and pushes the activation block.
// Compile-time args: 0 weight cb, 1 act cb, 2 act tiles, 3 semaphore id, 4 senders, 5 k_tiles, 6 batch, 7 stride,
//   8.. TensorAccessorArgs of the weight.
// Runtime args: 0 weight addr, 1 first page (the output column).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_w = get_compile_time_arg_val(0);
constexpr uint32_t cb_act = get_compile_time_arg_val(1);
constexpr uint32_t act_tiles = get_compile_time_arg_val(2);
constexpr uint32_t semaphore_id = get_compile_time_arg_val(3);
constexpr uint32_t senders = get_compile_time_arg_val(4);
constexpr uint32_t k_tiles = get_compile_time_arg_val(5);
constexpr uint32_t batch = get_compile_time_arg_val(6);
constexpr uint32_t stride = get_compile_time_arg_val(7);

void kernel_main() {
    constexpr auto w_args = TensorAccessorArgs<8>();
    const auto weight = TensorAccessor(w_args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1);
    const Noc noc;
    DataflowBuffer act(cb_act);
    DataflowBuffer w(cb_w);
    act.reserve_back(act_tiles);
    const uint32_t w_bytes = get_tile_size(cb_w);
    for (uint32_t k = 0; k < k_tiles; k += batch) {
        w.reserve_back(batch);
        for (uint32_t t = 0; t < batch; ++t) {
            noc.async_read(weight, w, w_bytes, {.page_id = first + (k + t) * stride}, {.offset_bytes = t * w_bytes});
        }
        noc.async_read_barrier();
        w.push_back(batch);
    }
    Semaphore<> landed(semaphore_id);
    landed.wait(senders);
    act.push_back(act_tiles);
}
