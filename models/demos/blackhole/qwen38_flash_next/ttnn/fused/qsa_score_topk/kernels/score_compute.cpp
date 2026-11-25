// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_score_topk score compute (TP2, T5 / P10a). Per (query tile, k tile) the masked block score of
// _sparse_indices_slab's TP2 form, in the same tile operations:
//
//  1. per head pair (A: index heads 0-1, B: heads 2-3), indexer_score_dsa's default-config (QC = KC = 1,
//     head_group_size 1 so HP = 1 and head streaming, 16-bit dest, HiFi4) per-column path accumulate_heads, per head:
//     matmul_relu_pass (q k^T over the 4 dim tiles, packed bf16 with the packer ReLU) then mul_accum_chunk (w[h]
//     bcast-col MUL, ELWMUL acc_to_dest init), head 0 packed over the slot, head 1 packer-L1-accumulated onto it --
//     the indexer's output tile of that call (bitwise only in this order: one dest MAC of both heads rounds
//     differently);
//  2. qsa_slab.score_merge_slab's compute (qsa_block/score_merge_compute.cpp, SCORE_MERGE_PAIR_ADD): A + B with
//     add_binary_tile<NearestEven>, packed bf16, then + the block mask tile the same way.
//
// Batched per (query tile, k batch): the matmuls of every (pair, k), then the muls, then the merges, then one
// untilize of the batch (the indexer untilizes each 32 x 32 unit; row-major copies of the same bits).
// The mask tile: visible / hidden constant tiles, or the reader's partial tile (same classification as the reader).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

#include "qsa_score_cbs.h"

namespace {
using namespace qsa_score;
constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
constexpr uint32_t heads = 4, dims = 4, hp = 1;  // indexer default head_group_size 1: HP 1

inline void set_matmul_mode() {
    reconfig_data_format(cb_qk, cb_k, cb_w, cb_q);
    pack_reconfig_data_format(cb_out, cb_qk);
    pack_reconfig_l1_acc(0);
    matmul_block_init(cb_q, cb_k, 1 /*transpose k*/, 1 /*ct_dim*/, hp /*rt_dim*/, dims /*kt_dim*/);
    pack_relu_config(ReluConfig::zero());
}

inline void set_mul_mode() {
    pack_relu_config(ReluConfig::none());
    reconfig_data_format(cb_k, cb_qk, cb_q, cb_w);
    pack_reconfig_data_format(cb_qk, cb_ab);
    mul_bcast_cols_init(cb_qk, cb_w);
    MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::COL, MATH_FIDELITY>(
        cb_qk, cb_w, 1 /*acc_to_dest*/)));
}

// 0 visible, 1 hidden, 2 partial (the reader's classification)
inline uint32_t mask_kind(uint32_t row0, uint32_t c) {
    const uint32_t first = (row0 + 1) >> 2, last = (row0 + 32) >> 2;
    const uint32_t col0 = 32 * c;
    if (col0 + 32 <= first) {
        return 0;
    }
    if (col0 >= last) {
        return 1;
    }
    return 2;
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_qk);

    CircularBuffer meta(cb_meta_compute);
    meta.wait_front(1);
    const uint32_t pb = read_tile_value(cb_meta_compute, 0, 0);
    const uint32_t q0 = read_tile_value(cb_meta_compute, 0, 1);
    const uint32_t c0 = read_tile_value(cb_meta_compute, 0, 2);
    const uint32_t nc = read_tile_value(cb_meta_compute, 0, 3);
    meta.pop_front(1);

    matmul_block_init(cb_q, cb_k, 1, 1, hp, dims);
    CircularBuffer q(cb_q), k(cb_k), w(cb_w), qk(cb_qk), ab(cb_ab), sum(cb_sum), merged(cb_merged);
    CircularBuffer mconst(cb_mask_const), mpart(cb_mask_part), out(cb_out);
    w.wait_front(2);
    q.wait_front(group_tiles * heads * dims);
    mconst.wait_front(2);

    for (uint32_t b0 = 0; b0 < nc; b0 += kb) {
        k.wait_front(kb * dims);
        for (uint32_t qt = 0; qt < group_tiles; ++qt) {
            const uint32_t row0 = pb + 32 * (q0 + qt);
            // 1a. relu(q k^T): per (pair, k, head) one dest pass (HP = 1), packed [pair][k][head]
            set_matmul_mode();
            for (uint32_t pair = 0; pair < 2; ++pair) {
                for (uint32_t j = 0; j < kb; ++j) {
                    for (uint32_t h = 0; h < 2; ++h) {
                        const uint32_t q_base = (qt * heads + pair * 2 + h) * dims;
                        tile_regs_acquire();
                        for (uint32_t d = 0; d < dims; ++d) {
                            matmul_block(cb_q, cb_k, q_base + d, j * dims + d, 0, 1, 1, hp, dims);
                        }
                        tile_regs_commit();
                        qk.reserve_back(1);
                        tile_regs_wait();
                        pack_block(0, cb_qk, hp);
                        tile_regs_release();
                        qk.push_back(1);
                    }
                }
            }
            // 1b. the gate per (pair, k, head): w[h] qk[h] in its own dest pass, head 0 packed over the slot,
            // head 1 packer-L1-accumulated onto it (the indexer's head-streaming mul_accum_chunk, first / later)
            set_mul_mode();
            qk.wait_front(4 * kb);
            ab.reserve_back(2 * kb);
            for (uint32_t pair = 0; pair < 2; ++pair) {
                for (uint32_t j = 0; j < kb; ++j) {
                    for (uint32_t h = 0; h < 2; ++h) {
                        tile_regs_acquire();
                        mul_tiles_bcast_cols(cb_qk, cb_w, (pair * kb + j) * 2 + h, h, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(h);
                        pack_tile<true>(0, cb_ab, pair * kb + j);
                        tile_regs_release();
                    }
                }
            }
            ab.push_back(2 * kb);
            qk.pop_front(4 * kb);
            pack_reconfig_l1_acc(0);
            // 2. A + B, then + mask (score_merge_compute's SCORE_MERGE_PAIR_ADD sequence)
            ab.wait_front(2 * kb);
            for (uint32_t j = 0; j < kb; ++j) {
                sum.reserve_back(1);
                reconfig_data_format(cb_ab, cb_ab);
                pack_reconfig_data_format(cb_sum);
                tile_regs_acquire();
                copy_init(cb_ab);
                copy_tile(cb_ab, j, 0);
                copy_tile(cb_ab, kb + j, 1);
                add_binary_tile_init();
                add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_sum);
                tile_regs_release();
                sum.push_back(1);

#ifdef SCORE_DEBUG_PAIR
                sum.wait_front(1);
                merged.reserve_back(1);
                pack_reconfig_data_format(cb_merged);
                tile_regs_acquire();
                copy_init(cb_ab);
                copy_tile(cb_ab, SCORE_DEBUG_PAIR * kb + j, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_merged);
                tile_regs_release();
                merged.push_back(1);
                sum.pop_front(1);
                {
                    const uint32_t kind = mask_kind(row0, c0 + b0 + j);
                    if (kind == 2) {
                        mpart.wait_front(1);
                        mpart.pop_front(1);
                    }
                }
                continue;
#endif
                const uint32_t kind = mask_kind(row0, c0 + b0 + j);
                const uint32_t mask_cb = kind == 2 ? cb_mask_part : cb_mask_const;
                const uint32_t mask_tile = kind == 2 ? 0 : kind;
                if (kind == 2) {
                    mpart.wait_front(1);
                }
                sum.wait_front(1);
                merged.reserve_back(1);
                pack_reconfig_data_format(cb_merged);
                tile_regs_acquire();
                copy_init(cb_sum);
                copy_tile(cb_sum, 0, 0);
                copy_init(mask_cb);
                copy_tile(mask_cb, mask_tile, 1);
                add_binary_tile_init();
                add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_merged);
                tile_regs_release();
                merged.push_back(1);
                sum.pop_front(1);
                if (kind == 2) {
                    mpart.pop_front(1);
                }
            }
            ab.pop_front(2 * kb);
            // 3. the batch's row-major rows
            compute_kernel_lib::untilize<kb, cb_merged, cb_out>(1);
        }
        k.pop_front(kb * dims);
    }
    q.pop_front(group_tiles * heads * dims);
    w.pop_front(2);
    mconst.pop_front(2);
}
