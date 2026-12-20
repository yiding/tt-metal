// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 head unshard (N31): copy rows 0..T-1 of this core's L1 width-shard tiles of `nchunks` column-chunk outputs
// (fp32, one tile row) into their column slices of the interleaved DRAM logits lg [1, 1, T, Vc] (TILE, fp32). Faces 0
// and 1 rows 0..min(T, 16)-1, faces 2 and 3 rows 0..T-17 when T > 16; rows >= T of lg are not written. The same
// source runs on both data-movement RISCs, each over its own tile range of every chunk.
// Compile-time args: 0 T, 1 nchunks; TensorAccessorArgs of lg.
// Runtime args: lg address, then per chunk: shard L1 address, first local tile, tiles, global tile of the first.

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t nchunks = get_compile_time_arg_val(1);
constexpr uint32_t row_bytes = 64, face_bytes = 1024, tile_bytes = 4096;
constexpr uint32_t top = T < 16 ? T : 16, bot = T > 16 ? T - 16 : 0;
}  // namespace

void kernel_main() {
    const uint32_t lg_addr = get_arg_val<uint32_t>(0);
    constexpr auto lg_args = TensorAccessorArgs<2>();
    const auto LG = TensorAccessor(lg_args, lg_addr);
    for (uint32_t c = 0; c < nchunks; ++c) {
        const uint32_t y = get_arg_val<uint32_t>(1 + 4 * c);
        const uint32_t l0 = get_arg_val<uint32_t>(2 + 4 * c);
        const uint32_t n = get_arg_val<uint32_t>(3 + 4 * c);
        const uint32_t g0 = get_arg_val<uint32_t>(4 + 4 * c);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t src = y + (l0 + i) * tile_bytes;
            const uint32_t g = g0 + i;
            noc_async_write(src, LG.get_noc_addr(g, 0), top * row_bytes);
            noc_async_write(src + face_bytes, LG.get_noc_addr(g, face_bytes), top * row_bytes);
            if constexpr (bot > 0) {
                noc_async_write(src + 2 * face_bytes, LG.get_noc_addr(g, 2 * face_bytes), bot * row_bytes);
                noc_async_write(src + 3 * face_bytes, LG.get_noc_addr(g, 3 * face_bytes), bot * row_bytes);
            }
        }
    }
    noc_async_write_barrier();
}
