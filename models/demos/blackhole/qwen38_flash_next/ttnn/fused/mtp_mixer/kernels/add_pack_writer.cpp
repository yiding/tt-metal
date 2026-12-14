// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 add core writer, packed rows form (MT1): each output column's packed tile (row b * 8 + r = branch b's
// token row r) is unpacked into the four branch tiles of the [1, branches, rows, N] output (row r of tile
// b * stride + first + c) by RISC row copies into scratch tiles whose other rows stay zero (zeroed once; the copies
// always land on rows [0, R)), then written as whole tiles.
// Compile-time args: 0 out cb (one packed tile per column), 1 columns, 2 branches, 3 stride, 4 scratch cb (branches
//   pages), 5 live rows R, 6.. TensorAccessorArgs of the output.
// Runtime args: 0 output addr, 1 first column.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t columns = get_compile_time_arg_val(1);
constexpr uint32_t branches = get_compile_time_arg_val(2);
constexpr uint32_t stride = get_compile_time_arg_val(3);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(4);
constexpr uint32_t live_rows = get_compile_time_arg_val(5);
constexpr uint32_t SLOT = 8;
static_assert(live_rows >= 1 && live_rows <= SLOT && branches * SLOT <= 32, "packed rows take 1..8 live rows");

// bf16 tile row q: faces (q / 16) * 2 + {0, 1}, 32 B per face row
FORCE_INLINE void copy_row(uint32_t dst, uint32_t dq, uint32_t src, uint32_t sq) {
    for (uint32_t h = 0; h < 2; ++h) {
        volatile tt_l1_ptr uint32_t* d =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + ((dq >> 4) * 2 + h) * 512 + (dq & 15) * 32);
        volatile tt_l1_ptr uint32_t* s =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + ((sq >> 4) * 2 + h) * 512 + (sq & 15) * 32);
        for (uint32_t w = 0; w < 8; ++w) {
            d[w] = s[w];
        }
    }
}

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<6>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1);
    const Noc noc;
    DataflowBuffer out(cb_out);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    scratch.reserve_back(branches);
    const uint32_t base = scratch.get_write_ptr();  // never pushed
    noc.async_write_zeros(scratch, branches * tile_bytes);
    noc.write_zeros_l1_barrier();
    for (uint32_t c = 0; c < columns; ++c) {
        out.wait_front(1);
        const uint32_t src = out.get_read_ptr();
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t r = 0; r < live_rows; ++r) {
                copy_row(base + b * tile_bytes, r, src, b * SLOT + r);
            }
        }
        out.pop_front(1);
        for (uint32_t b = 0; b < branches; ++b) {
            noc.async_write(scratch, output, tile_bytes, {.offset_bytes = b * tile_bytes}, {.page_id = b * stride + first + c});
        }
        noc.async_write_barrier();
    }
}
