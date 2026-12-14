// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// normalize_down's relayed down matmul (the final mixer at TP2): stage s of a column's chain multiplies K tiles
// [s * k_tiles, (s + 1) * k_tiles) of the normalized row by its quarter of the weight column. Stage 0 starts from an
// empty dest; a later stage first loads the previous stage's fp32 partial into the dest exactly (the relay CB is
// unpacked to the dest as fp32, UnpackToDest) and keeps accumulating. The dest therefore sees the K tiles in the same
// order as down_compute.cpp's single pass with no spill (the chain's down_spill = k: one block), and the packed fp32
// partial of the last stage is that pass's, bit for bit.
// CBs: in0 normalized row quarter (bf16, k_tiles), in1 weight quarter (block_tiles per push), relay (fp32, 1; stages
// > 0), out partial (fp32, 1). Compile-time args: 0 k_tiles, 1 block_tiles, 2-4 the cbs (row, weight, out), 5 relay
// cb (0xFF: stage 0, no reload).

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t c_in0 = get_compile_time_arg_val(2);
    constexpr uint32_t c_in1 = get_compile_time_arg_val(3);
    constexpr uint32_t c_out = get_compile_time_arg_val(4);
    constexpr uint32_t c_relay = get_compile_time_arg_val(5);
    constexpr bool reload = c_relay != 0xFF;
    static_assert(k_tiles % block_tiles == 0, "the weight pushes divide the K quarter");

    if constexpr (reload) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(c_in0, c_in1, c_relay);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(c_in0, c_in1, c_out);
    }
    DataflowBuffer in0(c_in0);
    DataflowBuffer in1(c_in1);
    DataflowBuffer out(c_out);

    in0.wait_front(k_tiles);
    tile_regs_acquire();
    if constexpr (reload) {
        DataflowBuffer relay(c_relay);
        reconfig_data_format_srca(c_in1, c_relay);
        copy_init(c_relay);
        relay.wait_front(1);
        copy_tile(c_relay, 0, 0);
        relay.pop_front(1);
        reconfig_data_format_srca(c_relay, c_in1);
    }
    matmul_block_init(c_in0, c_in1, 0, 1, 1, 1);
    for (uint32_t k = 0; k < k_tiles; k += block_tiles) {
        in1.wait_front(block_tiles);
        for (uint32_t kk = 0; kk < block_tiles; ++kk) {
            matmul_block(c_in0, c_in1, k + kk, kk, 0, 0, 1, 1, 1);
        }
        in1.pop_front(block_tiles);
    }
    tile_regs_commit();
    out.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(c_out);
    pack_tile(0, c_out);
    tile_regs_release();
    out.push_back(1);
    in0.pop_front(k_tiles);
}
