// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill post rows, writer: the unit's gated-norm tiles (bf16) -> out [1, 1, T, H * 64] at row tile
// tb0 + b, column tiles h * 2 + c. Compile-time: heads; TensorAccessorArgs of out.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "cbs.h"

using namespace gdp_post;

namespace {
constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
constexpr uint32_t bt = 2048;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(1);
    const uint32_t ncores = get_arg_val<uint32_t>(2);
    const uint32_t nunits = get_arg_val<uint32_t>(3);
    const uint32_t tb0 = get_arg_val<uint32_t>(4);
    constexpr auto o_args = TensorAccessorArgs<0>();
    const auto OUT = TensorAccessor(o_args, out_addr);
    for (uint32_t u = me; u < nunits; u += ncores) {
        const uint32_t b = u / heads, h = u % heads;
        cb_wait_front(cb_out, dv_tiles);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < dv_tiles; ++c) {
            noc_async_write(l1 + c * bt, OUT.get_noc_addr((tb0 + b) * heads * dv_tiles + h * dv_tiles + c), bt);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, dv_tiles);
    }
}
