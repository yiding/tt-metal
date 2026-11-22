// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// state_rows copy_rows (data movement only, M4 W14b): single rows between TILE tensors of one tile size and one width,
// several jobs per launch.  A TILE tensor [..., H, W] is a grid of rows (every leading index's H rows padded to 32);
// row g lives in tile row g / 32, at in-tile row r = g % 32, across the width's W / 32 tiles.  Within a tile the row
// is two 16-element runs: face 2 (r / 16) at row r % 16 (columns 0-15) and face 2 (r / 16) + 1 (columns 16-31).
// Job k copies row src_row of the tensor at src into row dst_row of the tensor at dst: per tile column the src tile
// and the dst tile are read whole (DRAM reads stay 64-byte aligned), the two runs patched in L1, the dst tile written
// back.  Core j of n takes the tile columns j, j + n, ... of every job, so no two cores write one tile.
// Compile-time args: TensorAccessorArgs (any DRAM-interleaved TILE tensor of the tile size).
// Runtime args: 0 core index, 1 core count, 2 tile bytes, 3 element bytes, 4 tiles per row (W / 32), 5 jobs, then 4 per
// job: src address, dst address, src row, dst row.  CB 0: two 64-byte aligned tile buffers.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t tile_side = 32;
constexpr uint32_t face_side = 16;
constexpr uint32_t face_elements = face_side * face_side;
}  // namespace

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t cores = get_arg_val<uint32_t>(1);
    const uint32_t tile_bytes = get_arg_val<uint32_t>(2);
    const uint32_t element_bytes = get_arg_val<uint32_t>(3);
    const uint32_t width_tiles = get_arg_val<uint32_t>(4);
    const uint32_t jobs = get_arg_val<uint32_t>(5);
    constexpr auto args = TensorAccessorArgs<0>();
    const Noc noc;

    if (core >= width_tiles) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t src_l1 = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t dst_l1 = (src_l1 + tile_bytes + 63) & ~63u;
    const uint32_t run_words = face_side * element_bytes / 4;  // one face row in 32-bit words (8 bf16, 16 fp32)
    const uint32_t face_words = face_elements * element_bytes / 4;
    for (uint32_t k = 0; k < jobs; ++k) {
        const uint32_t base = 6 + 4 * k;
        const auto src = TensorAccessor(args, get_arg_val<uint32_t>(base), tile_bytes);
        const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(base + 1), tile_bytes);
        const uint32_t src_row = get_arg_val<uint32_t>(base + 2);
        const uint32_t dst_row = get_arg_val<uint32_t>(base + 3);
        const uint32_t src_tile_row = src_row / tile_side, src_r = src_row % tile_side;
        const uint32_t dst_tile_row = dst_row / tile_side, dst_r = dst_row % tile_side;
        // word offsets of the two runs (face 2 (r / 16) + h at row r % 16) in each tile
        const uint32_t src_off = (src_r / face_side) * 2 * face_words + (src_r % face_side) * run_words;
        const uint32_t dst_off = (dst_r / face_side) * 2 * face_words + (dst_r % face_side) * run_words;
        for (uint32_t c = core; c < width_tiles; c += cores) {
            noc.async_read(src, CoreLocalMem<uint32_t>(src_l1), tile_bytes, {.page_id = src_tile_row * width_tiles + c}, {});
            noc.async_read(dst, CoreLocalMem<uint32_t>(dst_l1), tile_bytes, {.page_id = dst_tile_row * width_tiles + c}, {});
            noc.async_read_barrier();
            invalidate_l1_cache();
            const CoreLocalMem<volatile uint32_t> from(src_l1);
            const CoreLocalMem<volatile uint32_t> to(dst_l1);
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t w = 0; w < run_words; ++w) {
                    to[dst_off + h * face_words + w] = from[src_off + h * face_words + w];
                }
            }
            noc.async_write(CoreLocalMem<uint32_t>(dst_l1), dst, tile_bytes, {}, {.page_id = dst_tile_row * width_tiles + c});
            noc.async_write_barrier();
        }
    }
}
