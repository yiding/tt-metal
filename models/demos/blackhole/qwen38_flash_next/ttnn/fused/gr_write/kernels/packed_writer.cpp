// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The packed form's writer (packed_reader.cpp): rows 0..15 of the computed tile are rows 0..15 of the first branch's
// output page, rows 16..31 those of the next branch's. Rows 16..31 of both pages are written as 0: what the one-branch
// program gives when those rows of block and residual are 0, as under fp.live_rows_hint. The zeros go last.
// Named compile-time args: cb_out, cb_zero, hidden_tiles, branches.  Compile-time args: TensorAccessorArgs(output).
// Runtime args: 0 output addr, 1 unit.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t half_tile = 1024;  // faces 0 and 1 of a bf16 tile: rows 0..15

void kernel_main() {
    const uint32_t unit = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t pairs = get_named_compile_time_arg_val("branches") / 2;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const uint32_t page = hidden_tiles * (unit % pairs * 2) + unit / pairs;

    const Noc noc;
    DataflowBuffer out_tile(cb_out), zero(cb_zero);
    zero.reserve_back(1);
    const CoreLocalMem<volatile uint32_t> words(zero.get_write_ptr());
    for (uint32_t i = 0; i < half_tile / 4; ++i) {
        words[i] = 0;
    }
    zero.push_back(1);
    out_tile.wait_front(1);
    for (uint32_t i = 0; i < 2; ++i) {
        noc.async_write(
            out_tile,
            out,
            half_tile,
            {.offset_bytes = i * half_tile},
            {.page_id = page + i * hidden_tiles, .offset_bytes = 0});
    }
    for (uint32_t i = 0; i < 2; ++i) {
        noc.async_write(
            zero, out, half_tile, {.offset_bytes = 0}, {.page_id = page + i * hidden_tiles, .offset_bytes = half_tile});
    }
    noc.async_write_barrier();
    out_tile.pop_front(1);
}
