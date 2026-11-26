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
// T10 has_shared: moe_post's epilogue (compute_moe_post.cpp) per band: the MAC tiles packed bf16 -> cb_routed, then
//   binary_ng eltwise_binary_sfpu_col_bcast: copy_tile x2, mul_binary_tile in the 16-bit dest rounding = the shared
//     partial times its column-broadcast sigmoid                                                    -> cb_gated
//   binary_ng eltwise_binary_no_bcast (ttnn.add, fast_and_approximate_mode): FPU add_tiles routed + gated -> cb_out
// = the row group's ttnn.mul(shared partial, sigmoid) and ttnn.add(routed, gated) bit for bit.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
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
    constexpr uint32_t has_shared = get_named_compile_time_arg_val("has_shared");
    constexpr uint32_t cb_shared = get_named_compile_time_arg_val("cb_shared");
    constexpr uint32_t cb_sig = get_named_compile_time_arg_val("cb_sig");
    constexpr uint32_t cb_routed = get_named_compile_time_arg_val("cb_routed");
    constexpr uint32_t cb_gated = get_named_compile_time_arg_val("cb_gated");
    constexpr uint32_t cb_mac = has_shared ? cb_routed : cb_out;  // where the MAC's bf16 tiles go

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
        pack_reconfig_data_format(cb_mac);
        scores.wait_front(top_k);
        act.wait_front(top_k * band);
        DataflowBuffer mac(cb_mac);
        for (uint32_t column = 0; column < band; ++column) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < top_k; ++k) {
                mul_tiles_bcast_cols(cb_act, cb_scores, k * band + column, k, 0);
            }
            tile_regs_commit();
            mac.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_mac);
            tile_regs_release();
            mac.push_back(1);
        }
        act.pop_front(top_k * band);
        scores.pop_front(top_k);

        if constexpr (has_shared) {
            DataflowBuffer shared(cb_shared);
            DataflowBuffer sig(cb_sig);
            DataflowBuffer gated(cb_gated);
            DataflowBuffer routed(cb_routed);
            // ---- binary_ng SFPU multiply of the ungated shared partial by its broadcast sigmoid ----
            shared.wait_front(band);
            sig.wait_front(1);
            gated.reserve_back(band);
            mul_binary_tile_init();
            for (uint32_t column = 0; column < band; ++column) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_act, cb_shared);
                copy_init(cb_shared);
                copy_tile(cb_shared, column, 0);
                reconfig_data_format_srca(cb_shared, cb_sig);
                copy_init(cb_sig);
                copy_tile(cb_sig, 0, 1);
                mul_binary_tile<false>(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_gated);
                pack_tile(0, cb_gated);
                tile_regs_release();
            }
            gated.push_back(band);
            shared.pop_front(band);
            sig.pop_front(1);
            // ---- binary_ng eltwise_binary_no_bcast.cpp: FPU ELWADD of the routed and the gated tile ----
            routed.wait_front(band);
            gated.wait_front(band);
            binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_routed, cb_gated);
            reconfig_data_format(cb_routed, cb_gated);
            pack_reconfig_data_format(cb_out);
            for (uint32_t column = 0; column < band; ++column) {
                tile_regs_acquire();
                add_tiles(cb_routed, cb_gated, column, column, 0);
                tile_regs_commit();
                out.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
            }
            routed.pop_front(band);
            gated.pop_front(band);
        }
    }
}
