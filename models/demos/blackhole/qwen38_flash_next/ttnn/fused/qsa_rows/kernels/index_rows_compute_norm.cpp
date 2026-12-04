// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_tail_rows, norm core compute (fp32 dest): rms_norm of the index query tile row (do_query), then (do_key) the
// verify chain's pooling, call for call: the pool select [32 x 64] times the raw window [64 x 128] as the matmul op
// runs it on one K block (in0_block_w = Kt = 2: both K tiles accumulated in the fp32 dest, one bf16 pack per output
// tile), and rms_norm of the pooled tile (row b = compressed block P // 4 + b).  Runtime args: 0 do_key, 1 do_query.

#include "../../qsa_block/kernels/rms_norm_mirror.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "index_rows_cbs.h"

using namespace index_rows;

void kernel_main() {
    const uint32_t do_key = get_arg_val<uint32_t>(0);
    const uint32_t do_query = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_x, cb_x, cb_xmm2);
    if (do_query) {
        rms_norm_rows<
            head_tiles,
            128,
            cb_x,
            cb_scaler,
            cb_eps,
            cb_gamma_q,
            cb_xmm2,
            cb_ex2,
            cb_ex2pe,
            cb_fusion,
            cb_nq>(1);
    }
    if (!do_key) {
        return;
    }
    CircularBuffer(cb_psel).wait_front(psel_tiles);
    CircularBuffer(cb_window).wait_front(window_tiles);
    CircularBuffer(cb_pooled).reserve_back(head_tiles);
    reconfig_data_format<SrcOrder::Reverse>(cb_psel, cb_window);
    pack_reconfig_data_format(cb_pooled);
    matmul_init(cb_psel, cb_window);
    for (uint32_t n = 0; n < head_tiles; ++n) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < psel_tiles; ++k) {
            matmul_tiles(cb_psel, cb_window, k, k * head_tiles + n, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_pooled);
        tile_regs_release();
    }
    CircularBuffer(cb_pooled).push_back(head_tiles);
    CircularBuffer(cb_psel).pop_front(psel_tiles);
    CircularBuffer(cb_window).pop_front(window_tiles);
    rms_norm_rows<
        head_tiles,
        128,
        cb_pooled,
        cb_scaler,
        cb_eps,
        cb_gamma_k,
        cb_xmm2,
        cb_ex2,
        cb_ex2pe,
        cb_fusion,
        cb_nk>(1);
}
