// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped combine, compute: moe_slab_reduce's (compute_moe_slab_reduce.cpp), the unit count from cb_ctl (the
// reader's share of the pass) instead of a runtime arg. MoE slab reduce, compute. Per unit (one row tile by `band` output column tiles):
//   tilize: each slot's 32 row-major rows of the band -> `band` bf16 tiles of cb_act (the composed chain's to_layout:
//     a copy through the 32-bit dest, exact);
//   deepseek_moe_fast_reduce_nc_fused_compute.cpp: per output tile, FPU ELWMUL COL-broadcast MAC into the 32-bit dest
//     (acc_to_dest), slot order 0..top_k-1, one bf16 pack -> cb_out.
// The MAC is the chain's instruction sequence on the chain's operands, so the output is the chain's bit for bit.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/common.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
    constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t band = get_named_compile_time_arg_val("band");
    constexpr uint32_t cb_ctl = get_named_compile_time_arg_val("cb_ctl");

    DataflowBuffer stage(cb_stage);
    DataflowBuffer act(cb_act);
    DataflowBuffer scores(cb_scores);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_act, cb_scores, cb_out);
    cb_wait_front(cb_ctl, 1);
    const uint32_t units = read_tile_value(cb_ctl, 0, 0);
    cb_pop_front(cb_ctl, 1);
    for (uint32_t unit = 0; unit < units; ++unit) {
        // ---- the band's activation tiles, slot-major ----
        tilize_init(cb_stage, band, cb_act);
        act.reserve_back(top_k * band);
        for (uint32_t k = 0; k < top_k; ++k) {
            stage.wait_front(band);
            tilize_block(cb_stage, band, cb_act, 0, k * band);
            stage.pop_front(band);
        }
        act.push_back(top_k * band);
        tilize_uninit(cb_stage, cb_act);

        // ---- deepseek_moe_fast_reduce_nc_fused_compute.cpp ----
        bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_act, cb_scores);
        MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MATH_FIDELITY>(
            cb_act, cb_scores, 1 /*acc_to_dest*/)));
        reconfig_data_format(cb_act, cb_scores);
        pack_reconfig_data_format(cb_out);
        scores.wait_front(top_k);
        act.wait_front(top_k * band);
        for (uint32_t column = 0; column < band; ++column) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < top_k; ++k) {
                mul_tiles_bcast_cols(cb_act, cb_scores, k * band + column, k, 0);
            }
            tile_regs_commit();
            out.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            out.push_back(1);
        }
        act.pop_front(top_k * band);
        scores.pop_front(top_k);
    }
}
