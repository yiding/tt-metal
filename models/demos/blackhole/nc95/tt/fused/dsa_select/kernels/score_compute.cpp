// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_score compute. Per key tile (32 keys) of this core's share:
//   A. q_h k^T for the 4 index heads: 4 dim-tile matmuls each (bf16 in, HiFi4, fp32 Dest: exact products, fp32
//      accumulation -- the composed ttnn.matmul(..., fp32) arithmetic), packed fp32 to cb_raw;
//   B. score = sum_h relu(raw_h) * w_h on the SFPU in fp32 Dest (raw and w unpacked to Dest as exact fp32), heads
//      added in order 0, 1, 2, 3; packed fp32 to cb_s.
// Batches of kb key tiles per phase (one matmul <-> SFPU switch per batch). Dest full-sync: 8 fp32 tiles.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"

#include "dsa_select_cbs.h"

using namespace dsa_select;

namespace {
constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_raw);
    cb_wait_front(cb_meta_c, 1);
    const uint32_t nc = read_tile_value(cb_meta_c, 0, 0);
    cb_pop_front(cb_meta_c, 1);
    if (nc == 0) {
        return;
    }
    cb_wait_front(cb_q, 16);
    cb_wait_front(cb_w, 4);
    for (uint32_t b0 = 0; b0 < nc; b0 += kb) {
        const uint32_t kk = nc - b0 < kb ? nc - b0 : kb;
        // A. raw q k^T per head
        cb_wait_front(cb_k, kb * 4);
        cb_reserve_back(cb_raw, kb * 4);
        reconfig_data_format(cb_k, cb_q);
        pack_reconfig_data_format(cb_raw);
        matmul_init(cb_q, cb_k, 1 /*transpose k*/);
        for (uint32_t j = 0; j < kk; ++j) {
            tile_regs_acquire();
            for (uint32_t h = 0; h < 4; ++h) {
                for (uint32_t d = 0; d < 4; ++d) {
                    matmul_tiles(cb_q, cb_k, h * 4 + d, j * 4 + d, h);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t h = 0; h < 4; ++h) {
                pack_tile<true>(h, cb_raw, j * 4 + h);
            }
            tile_regs_release();
        }
        cb_push_back(cb_raw, kb * 4);
        cb_pop_front(cb_k, kb * 4);
        // B. relu, weight, head sum (fp32)
        cb_wait_front(cb_raw, kb * 4);
        cb_reserve_back(cb_s, kb);
        reconfig_data_format_srca(cb_raw);
        pack_reconfig_data_format(cb_s);
        for (uint32_t j = 0; j < kk; ++j) {
            tile_regs_acquire();
            copy_init(cb_raw);
            for (uint32_t h = 0; h < 4; ++h) {
                copy_tile(cb_raw, j * 4 + h, h);
            }
            copy_init(cb_w);
            for (uint32_t h = 0; h < 4; ++h) {
                copy_tile(cb_w, h, 4 + h);
            }
            relu_tile_init();
            for (uint32_t h = 0; h < 4; ++h) {
                relu_tile(h);
            }
            mul_binary_tile_init();
            for (uint32_t h = 0; h < 4; ++h) {
                mul_binary_tile(h, 4 + h, h);
            }
#if defined(SCORE_DEBUG) && SCORE_DEBUG == 2
            copy_init(cb_w);
            copy_tile(cb_w, 0, 0);
#elif defined(SCORE_DEBUG) && SCORE_DEBUG == 1
            copy_init(cb_raw);
            copy_tile(cb_raw, j * 4, 0);
#elif !defined(SCORE_DEBUG)
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(0, 2, 0);
            add_binary_tile(0, 3, 0);
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_s, j);
            tile_regs_release();
        }
        cb_push_back(cb_s, kb);
        cb_pop_front(cb_raw, kb * 4);
    }
}
