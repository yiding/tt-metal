// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 row pick (N32), reader (one data-movement RISC per core): row r (run-time) of a TILE tensor [1, 1, T, W] to row
// 0 of the [1, 1, 1, W] output (its tile rows 1..31 zero). Column tiles c = index, index + ncores, ... Exact (a copy;
// no arithmetic), any 2- or 4-byte element type.
// Named compile-time: elem_bytes. TensorAccessorArgs of src, dst. Runtime: src, dst addresses; r, column tiles, index,
// ncores.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "../../gdp_prefill/kernels/rows.h"

using namespace gdp_rows_dm;

void kernel_main() {
    constexpr uint32_t eb = get_named_compile_time_arg_val("elem_bytes");
    constexpr uint32_t tile_bytes = 1024 * eb;
    uint32_t a = 0;
    const uint32_t src_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dst_addr = get_arg_val<uint32_t>(a++);
    const uint32_t r = get_arg_val<uint32_t>(a++);
    const uint32_t wt = get_arg_val<uint32_t>(a++);
    const uint32_t index = get_arg_val<uint32_t>(a++);
    const uint32_t ncores = get_arg_val<uint32_t>(a++);
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto d_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto S = TensorAccessor(s_args, src_addr);
    const auto D = TensorAccessor(d_args, dst_addr);
    cb_reserve_back(0, 2);
    const uint32_t in = get_write_ptr(0), out = in + tile_bytes;
    zero_words(out, tile_bytes / 4);
    const uint32_t rt = r / 32, rr = r % 32;
    for (uint32_t c = index; c < wt; c += ncores) {
        noc_async_read(S.get_noc_addr(rt * wt + c), in, tile_bytes);
        noc_async_read_barrier();
        copy_row<eb>(out, 0, in, rr);
        noc_async_write(out, D.get_noc_addr(c), tile_bytes);
        noc_async_write_barrier();
    }
}
