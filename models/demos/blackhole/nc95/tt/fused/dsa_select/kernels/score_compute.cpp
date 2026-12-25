// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_score compute. Per key tile (32 keys) of this core's share:
//   A. q_h k^T for the 4 index heads: 4 dim-tile matmuls each (bf16 in, HiFi4, fp32 Dest: exact products, fp32
//      accumulation -- the composed ttnn.matmul(..., fp32) arithmetic), packed fp32 to cb_raw;
//   B. score = sum_h relu(raw_h) * w_h on the SFPU in fp32 Dest (raw and w unpacked to Dest as exact fp32), heads
//      added in order 0, 1, 2, 3; packed fp32 to cb_s.
// Batches of kb key tiles per phase (one matmul <-> SFPU switch per batch). Dest full-sync: 8 fp32 tiles.
// SCORE_LIVE (DS3 A, NC95_DSA_SCORE_LIVE): per key tile, the 4 head matmuls stay in Dest 0..3 (no cb_raw round trip:
//   the fp32 pack and the fp32 unpack-to-Dest are exact, so Dest holds the same raw values), the weights go to Dest
//   4..7, and relu / mul / add run over the vectors of rows 0 .. rows-1 only (score_live.h) in the same order. Bit for
//   bit the full path on every row the writer reads.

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
#if defined(SCORE_LIVE) && !defined(SCORE_DEBUG)
#include "score_live.h"
#endif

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
#if defined(SCORE_LIVE) && !defined(SCORE_DEBUG)
    constexpr int nv = 2 * ((get_named_compile_time_arg_val("rows") + 3) / 4);  // live vectors per face (faces 0, 1)
    static_assert(nv >= 2 && nv <= 8, "rows 1 .. 16");
    pack_reconfig_data_format(cb_s);
    for (uint32_t b0 = 0; b0 < nc; b0 += kb) {
        const uint32_t kk = nc - b0 < kb ? nc - b0 : kb;
        cb_wait_front(cb_k, kb * 4);
        cb_reserve_back(cb_s, kb);
        for (uint32_t j = 0; j < kk; ++j) {
            tile_regs_acquire();
            reconfig_data_format(cb_k, cb_q);
            matmul_init(cb_q, cb_k, 1 /*transpose k*/);
            for (uint32_t h = 0; h < 4; ++h) {
                for (uint32_t d = 0; d < 4; ++d) {
                    matmul_tiles(cb_q, cb_k, h * 4 + d, d, h);
                }
            }
            cb_pop_front(cb_k, 4);  // the key tile's slots go back to the reader now
            reconfig_data_format_srca(cb_w);
            copy_init(cb_w);
            for (uint32_t h = 0; h < 4; ++h) {
                copy_tile(cb_w, h, 4 + h);
            }
            relu_tile_init();
            for (uint32_t h = 0; h < 4; ++h) {
                score_relu_live<nv>(h);
            }
            mul_binary_tile_init();
            for (uint32_t h = 0; h < 4; ++h) {
                score_mul_live<nv>(h, 4 + h, h);
            }
            add_binary_tile_init();
            score_add_live<nv>(0, 1, 0);
            score_add_live<nv>(0, 2, 0);
            score_add_live<nv>(0, 3, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_s, j);
            tile_regs_release();
        }
        cb_push_back(cb_s, kb);
        if (kk < kb) {
            cb_pop_front(cb_k, (kb - kk) * 4);  // the reader pushes whole batches
        }
    }
    return;
#endif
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
