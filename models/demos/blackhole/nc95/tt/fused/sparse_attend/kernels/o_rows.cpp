// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N43 decode o unpack (data movement only): sparse_sdpa's output bf16 ROW_MAJOR [1, heads, R, 256] (page h * R + r,
// 512 B), heads < hq -> bf16 TILE [1, 1, R (one tile row), hq * 256]: tile h * 8 + j holds head h's columns
// 32 j .. 32 j + 31; tile rows >= R are zero. Core h reads head h's R pages and builds / writes its 8 tiles (exact copy).
// Compile-time args: TensorAccessorArgs o, out. Named: rows, cb. Runtime args: o, out addresses, head h.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t cb = get_named_compile_time_arg_val("cb");
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, page_bytes = 512;
}  // namespace

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t h = get_arg_val<uint32_t>(2);
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto I = TensorAccessor(o_args, o_addr);
    const auto O = TensorAccessor(out_args, out_addr);

    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t tiles = base;                   // 8 tiles
    const uint32_t pages = tiles + 8 * tile_bytes;  // rows x 512 B
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read(I.get_noc_addr(h * rows + r), pages + r * page_bytes, page_bytes);
    }
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles);
    for (uint32_t i = 0; i < 8 * tile_bytes / 4; ++i) {
        t[i] = 0;
    }
    noc_async_read_barrier();
    for (uint32_t j = 0; j < 8; ++j) {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t dst_row = tiles + j * tile_bytes + ((r >> 4) * 2) * face_bytes + (r & 15) * 32;
            for (uint32_t f = 0; f < 2; ++f) {
                volatile tt_l1_ptr uint32_t* s =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pages + r * page_bytes + j * 64 + f * 32);
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_row + f * face_bytes);
                for (uint32_t w = 0; w < 8; ++w) {
                    d[w] = s[w];
                }
            }
        }
        noc_async_write(tiles + j * tile_bytes, O.get_noc_addr(h * 8 + j), tile_bytes);
    }
    noc_async_write_barrier();
}
