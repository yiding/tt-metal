// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DSL1 decode o unpack for every attention call of a lanes step (data movement only): call c's sparse_sdpa output
// bf16 ROW_MAJOR [1, heads, R_c, 256] (page h * R_c + r, 512 B), heads < hq, goes to rows row0_c .. row0_c + R_c - 1
// of one bf16 TILE [1, 1, T (one tile row), hq * 256] (tile h * 8 + j = head h's columns 32 j .. 32 j + 31); tile rows
// no call covers are zero. Per lane the same bytes as o_rows.cpp + the concat of the lanes' outputs. Core h reads
// head h's pages of every call and builds / writes its 8 tiles once.
// Compile-time args: TensorAccessorArgs out. Named: total_rows (sum of R_c), cb.
// Runtime args: out address, head h, calls, then MAX_CALLS slots of (o address, row0, rows) (unused slots zero).
// Inputs: DRAM interleaved, 512 B pages.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t total_rows = get_named_compile_time_arg_val("total_rows");
constexpr uint32_t cb = get_named_compile_time_arg_val("cb");
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, page_bytes = 512;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t h = get_arg_val<uint32_t>(1);
    const uint32_t calls = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto O = TensorAccessor(out_args, out_addr);

    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t tiles = base;                   // 8 tiles
    const uint32_t pages = tiles + 8 * tile_bytes;  // total_rows x 512 B, by tile row
    for (uint32_t c = 0; c < calls; ++c) {
        const InterleavedAddrGen<true> I = {.bank_base_address = get_arg_val<uint32_t>(3 + 3 * c), .page_size = page_bytes};
        const uint32_t row0 = get_arg_val<uint32_t>(4 + 3 * c);
        const uint32_t rows = get_arg_val<uint32_t>(5 + 3 * c);
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_read(I.get_noc_addr(h * rows + r), pages + (row0 + r) * page_bytes, page_bytes);
        }
    }
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles);
    for (uint32_t i = 0; i < 8 * tile_bytes / 4; ++i) {
        t[i] = 0;
    }
    noc_async_read_barrier();
    for (uint32_t j = 0; j < 8; ++j) {
        for (uint32_t c = 0; c < calls; ++c) {
            const uint32_t row0 = get_arg_val<uint32_t>(4 + 3 * c);
            const uint32_t rows = get_arg_val<uint32_t>(5 + 3 * c);
            for (uint32_t r = row0; r < row0 + rows; ++r) {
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
        }
        noc_async_write(tiles + j * tile_bytes, O.get_noc_addr(h * 8 + j), tile_bytes);
    }
    noc_async_write_barrier();
    (void)total_rows;
}
