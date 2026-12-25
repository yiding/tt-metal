// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N43 decode q pack (data movement only): q bf16 TILE [1, 1, R (one tile row), hq * 256] -> the sparse_sdpa query
// bf16 ROW_MAJOR [1, heads, R, 512] = [0 | q_h] (page h * R + r, 1 KB), heads >= hq all zero. Core h < hq reads head
// h's 8 column tiles, copies row r's 32 B face-row pieces into the second half of a 1 KB row (an exact copy: no
// untilize on the packer), writes its R real pages and the zero pages of heads hq + h, 2 hq + h, ... < heads.
// Compile-time args: TensorAccessorArgs q, out. Named: rows, heads, nt (column tiles of q), cb.
// Runtime args: q, out addresses, head h.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
constexpr uint32_t hq = get_named_compile_time_arg_val("hq");
constexpr uint32_t nt = get_named_compile_time_arg_val("nt");
constexpr uint32_t cb = get_named_compile_time_arg_val("cb");
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 1024;
}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t h = get_arg_val<uint32_t>(2);
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    const auto Q = TensorAccessor(q_args, q_addr);
    const auto O = TensorAccessor(out_args, out_addr);

    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t tiles = base;                     // 8 tiles
    const uint32_t zrow = tiles + 8 * tile_bytes;    // one zero row
    const uint32_t rbuf = zrow + row_bytes;          // rows x 1 KB
    for (uint32_t j = 0; j < 8; ++j) {
        noc_async_read(Q.get_noc_addr(h * 8 + j), tiles + j * tile_bytes, tile_bytes);
    }
    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zrow);
    for (uint32_t i = 0; i < row_bytes / 4; ++i) {
        z[i] = 0;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbuf + r * row_bytes);
        for (uint32_t i = 0; i < 128; ++i) {
            d[i] = 0;
        }
    }
    // zero heads first (independent of the reads)
    for (uint32_t hz = hq + h; hz < heads; hz += hq) {
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_write(zrow, O.get_noc_addr(hz * rows + r), row_bytes);
        }
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t src_row = tiles + ((r >> 4) * 2) * face_bytes + (r & 15) * 32;
        const uint32_t dst = rbuf + r * row_bytes + 512;
        for (uint32_t j = 0; j < 8; ++j) {
            for (uint32_t f = 0; f < 2; ++f) {
                volatile tt_l1_ptr uint32_t* s =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_row + j * tile_bytes + f * face_bytes);
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + j * 64 + f * 32);
                for (uint32_t w = 0; w < 8; ++w) {
                    d[w] = s[w];
                }
            }
        }
        noc_async_write(rbuf + r * row_bytes, O.get_noc_addr(h * rows + r), row_bytes);
    }
    noc_async_write_barrier();
    (void)nt;
}
