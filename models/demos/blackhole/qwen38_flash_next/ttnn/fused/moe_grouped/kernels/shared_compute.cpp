// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// T10 moe_grouped shared rows, compute (16-bit dest, as the replaced bf16 ops run): the row group's
//   ttnn.slice x3 (exact tile copies: the gate, up and scalar tiles are read in place) and
//   unary eltwise_sfpu.cpp  silu:            copy_tile, silu_tile_init, silu_tile, pack            -> cb_silu
//   binary_ng eltwise_binary_sfpu_no_bcast:  copy_tile x2, mul_binary_tile (silu(gate) x up), pack -> cb_inter
//   unary eltwise_sfpu.cpp  sigmoid:         copy_tile, sigmoid_tile_init<0>, sigmoid_tile<RC, 0>, pack -> cb_sig
// per row tile; the sequences of fused/shared_expert's compute_shared_eltwise.cpp (the decode form of the same ops).
// The sigmoid runs on the whole scalar tile (column 0 is the gate; the other columns are never read).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/common.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);  // row tiles
    constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
    constexpr uint32_t cb_up = get_named_compile_time_arg_val("cb_up");
    constexpr uint32_t cb_silu = get_named_compile_time_arg_val("cb_silu");
    constexpr uint32_t cb_inter = get_named_compile_time_arg_val("cb_inter");
    constexpr uint32_t cb_scalar = get_named_compile_time_arg_val("cb_scalar");
    constexpr uint32_t cb_sig = get_named_compile_time_arg_val("cb_sig");
    constexpr uint32_t gate_tiles = get_named_compile_time_arg_val("gate_tiles");

    compute_kernel_hw_startup(cb_gate, cb_silu);
    for (uint32_t rt = 0; rt < count; ++rt) {
        for (uint32_t c = 0; c < gate_tiles; ++c) {
            // ---- eltwise_sfpu.cpp, SFPU_OP_CHAIN_0 = silu ----
            reconfig_data_format_srca(cb_gate);
            pack_reconfig_data_format(cb_silu);
            copy_init(cb_gate);
            cb_wait_front(cb_gate, 1);
            cb_reserve_back(cb_silu, 1);
            tile_regs_acquire();
            copy_tile(cb_gate, 0, 0);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_silu);
            tile_regs_release();
            cb_pop_front(cb_gate, 1);
            cb_push_back(cb_silu, 1);

            // ---- eltwise_binary_sfpu_no_bcast.cpp, MUL ----
            cb_wait_front(cb_silu, 1);
            cb_wait_front(cb_up, 1);
            cb_reserve_back(cb_inter, 1);
            mul_binary_tile_init();
            tile_regs_acquire();
            reconfig_data_format_srca(cb_silu);
            copy_init(cb_silu);
            copy_tile(cb_silu, 0, 0);
            reconfig_data_format_srca(cb_up);
            copy_init(cb_up);
            copy_tile(cb_up, 0, 1);
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_inter);
            pack_tile(0, cb_inter);
            tile_regs_release();
            cb_pop_front(cb_silu, 1);
            cb_pop_front(cb_up, 1);
            cb_push_back(cb_inter, 1);
        }
        // ---- eltwise_sfpu.cpp, SFPU_OP_CHAIN_0 = sigmoid (vector mode RC, accurate) ----
        cb_wait_front(cb_scalar, 1);
        cb_reserve_back(cb_sig, 1);
        reconfig_data_format_srca(cb_scalar);
        copy_init(cb_scalar);
        tile_regs_acquire();
        copy_tile(cb_scalar, 0, 0);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sig);
        pack_tile(0, cb_sig);
        tile_regs_release();
        cb_pop_front(cb_scalar, 1);
        cb_push_back(cb_sig, 1);
    }
}
