// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Group B reader. Once per core: the full fp32 constant tiles (the dt_bias and neg_exp_A rows repeated in all 32
// rows, host-built with the same bits as binary_ng's row-broadcast reader; one of each per gate tile). Per unit of
// tile row c: kind j < gate_tiles reads the a and b column tiles of gate tile j (pages c * 130 + 128 + j and
// c * 130 + 129 + j at TP4, where gate_tiles = 1) into cb_ab; kind gate_tiles + hv reads value head hv of z (pages
// c * 130 + 80 + 4 hv + d) into cb_z. (TP4 numbers; the named compile-time args give the device's.)
//
// Compile-time args: TensorAccessorArgs of projected, constants (no chunk count); named: projection_tiles, z_tile0,
// a_tile, b_tile, gate_tiles.  Runtime args: 0 projected, 1 constants addresses, 2 row base (the pass's first tile
// row in ``projected``, T4), 3 units, then (tile row, kind) pairs; the tile rows are the pass's own.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_ab = 20, cb_z = 21, cb_const = 22;
constexpr uint32_t head_tiles = 4;
constexpr uint32_t projection_tiles = get_named_compile_time_arg_val("projection_tiles");  // 130
constexpr uint32_t z_tile0 = get_named_compile_time_arg_val("z_tile0");                    // 80
constexpr uint32_t a_tile = get_named_compile_time_arg_val("a_tile");                      // 128
constexpr uint32_t b_tile = get_named_compile_time_arg_val("b_tile");                      // 129
constexpr uint32_t gate_tiles = get_named_compile_time_arg_val("gate_tiles");              // 1 (2 at TP1)
constexpr uint32_t constant_tiles = 2 * gate_tiles, bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;
}  // namespace

void kernel_main() {
    constexpr auto projected_args = TensorAccessorArgs<0>();
    constexpr auto constants_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();

    const uint32_t projected_addr = get_arg_val<uint32_t>(0);
    const uint32_t constants_addr = get_arg_val<uint32_t>(1);
    const uint32_t row_base = get_arg_val<uint32_t>(2);
    const uint32_t units = get_arg_val<uint32_t>(3);
    uint32_t arg = 4;

    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto constants = TensorAccessor(constants_args, constants_addr);
    const Noc noc;

    {
        CircularBuffer(cb_const).reserve_back(constant_tiles);
        for (uint32_t t = 0; t < constant_tiles; ++t) {
            noc.async_read(
                constants,
                CircularBuffer(cb_const),
                constants.get_aligned_page_size(),
                {.page_id = t},
                {.offset_bytes = t * fp32_tile_bytes});
        }
        noc.async_read_barrier();
        CircularBuffer(cb_const).push_back(constant_tiles);
    }

    for (uint32_t unit = 0; unit < units; ++unit) {
        const uint32_t chunk = get_arg_val<uint32_t>(arg++);
        const uint32_t kind = get_arg_val<uint32_t>(arg++);
        const uint32_t base = (row_base + chunk) * projection_tiles;
        if (kind < gate_tiles) {
            CircularBuffer(cb_ab).reserve_back(2);
            noc.async_read(
                projected,
                CircularBuffer(cb_ab),
                projected.get_aligned_page_size(),
                {.page_id = base + a_tile + kind},
                {.offset_bytes = 0});
            noc.async_read(
                projected,
                CircularBuffer(cb_ab),
                projected.get_aligned_page_size(),
                {.page_id = base + b_tile + kind},
                {.offset_bytes = bf16_tile_bytes});
            noc.async_read_barrier();
            CircularBuffer(cb_ab).push_back(2);
        } else {
            const uint32_t head = kind - gate_tiles;
            CircularBuffer(cb_z).reserve_back(head_tiles);
            for (uint32_t d = 0; d < head_tiles; ++d) {
                noc.async_read(
                    projected,
                    CircularBuffer(cb_z),
                    projected.get_aligned_page_size(),
                    {.page_id = base + z_tile0 + head * head_tiles + d},
                    {.offset_bytes = d * bf16_tile_bytes});
            }
            noc.async_read_barrier();
            CircularBuffer(cb_z).push_back(head_tiles);
        }
    }
}
