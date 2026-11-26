// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill qk_tail program N, compute (fp32 dest): a query / key item runs the rms_norm mirror (q_norm / k_norm
// gamma) on its eight tiles, hands the two RoPE tiles on (copied to cb_head for program R) and untilizes the six
// pass-through tiles (cb_pass_rows); a value item untilizes its eight tiles (cb_value_rows). Copies and untilize move
// bf16 through the dest exactly. Named: kinds. Runtime args: 0 first item, 1 items.

#include "../../qsa_block/kernels/rms_norm_mirror.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "qk_cbs.h"

using namespace qk_tail;

void kernel_main() {
    constexpr uint32_t kinds = get_named_compile_time_arg_val("kinds");
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t items = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_x, cb_x, cb_xmm2);
    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t j = item % kinds;
        if (j == value_item) {
            compute_kernel_lib::untilize<head_tiles, cb_x, cb_value_rows>(1);
            continue;
        }
        if (j > value_item) {
            continue;
        }
        if (j == key_item) {
            rms_norm_rows<head_tiles, 256, cb_x, cb_scaler, cb_eps, cb_k_gamma, cb_xmm2, cb_ex2, cb_ex2pe, cb_fusion, cb_n>(
                1);
        } else {
            rms_norm_rows<head_tiles, 256, cb_x, cb_scaler, cb_eps, cb_q_gamma, cb_xmm2, cb_ex2, cb_ex2pe, cb_fusion, cb_n>(
                1);
        }
        {
            DataflowBuffer(cb_n).wait_front(head_tiles);
            DataflowBuffer(cb_head).reserve_back(rope_tiles);
            reconfig_data_format_srca(cb_n);
            pack_reconfig_data_format(cb_head);
            copy_init(cb_n);
            tile_regs_acquire();
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                copy_tile(cb_n, t, t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                pack_tile(t, cb_head);
            }
            tile_regs_release();
            DataflowBuffer(cb_head).push_back(rope_tiles);
            DataflowBuffer(cb_n).pop_front(rope_tiles);
        }
        compute_kernel_lib::untilize<pass_tiles, cb_n, cb_pass_rows>(1);
    }
    DataflowBuffer(cb_scaler).pop_front(1);
}
