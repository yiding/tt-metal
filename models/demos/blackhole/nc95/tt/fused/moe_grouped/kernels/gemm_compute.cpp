// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped GEMM, compute. One core runs its column's jobs (one local expert each) in order; a job's row
// tiles go in sub-jobs of at most `rmax` row tiles:
//   x:     the sub-job's gathered ROW_MAJOR rows (cb_xrm, one row tile at a time) tilized into cb_x (exact copy);
//   gate:  per hidden block of nb1 tiles (w1 block = 24 K tiles x nb1, K-major), per row tile: x @ w1 into fp32 Dest
//          (K ascending), packed bf16 to cb_hpre (the composed path's bf16 matmul output), unpacked again (exact) and
//          the clamped relu^2 relu(c tanh(x / c))^2 on the SFPU in fp32 (Ops.relu2's op sequence), rounded to bf16
//          (round to nearest even, typecast_tile) and packed to the sub-job's h rows (cb_h, row tile r at r * 128);
//   down:  per output block of nb2 tiles (w2 block = 128 K tiles x nb2, K-major), per row tile: h @ w2 into fp32 Dest
//          (K ascending, one Dest accumulation: no partial spills), times the row's routing weight (cb_wt, a fp32
//          tile whose row i is the weight of sorted row i; SFPU fp32 multiply), packed fp32 to cb_out.
// Fidelity from the compute config (HiFi4 default), fp32 Dest, half sync (4 fp32 tiles: nb1 <= 4, nb2 + 1 <= 4).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/typecast.h"

#include "gemm_cbs.h"

using namespace nc95_moe_grouped;

namespace {
constexpr uint32_t inv_clamp_bits = get_named_compile_time_arg_val("inv_clamp_bits");
constexpr uint32_t clamp_bits = get_named_compile_time_arg_val("clamp_bits");
constexpr uint32_t f32_fmt = 0;   // tt::DataFormat::Float32
constexpr uint32_t bf16_fmt = 5;  // tt::DataFormat::Float16_b

FORCE_INLINE void tilize_row_tile(uint32_t r) {
    reconfig_data_format_srca(cb_xrm);
    pack_reconfig_data_format(cb_x);
    tilize_init(cb_xrm, latent_tiles, cb_x);
    cb_wait_front(cb_xrm, latent_tiles);
    tilize_block(cb_xrm, latent_tiles, cb_x, 0, r * latent_tiles);
    cb_pop_front(cb_xrm, latent_tiles);
    tilize_uninit(cb_xrm, cb_x);
}

// relu(c tanh(v / c))^2 then bf16 rounding on Dest tiles 0..n-1 (fp32)
FORCE_INLINE void activation(uint32_t n) {
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        mul_unary_tile(i, inv_clamp_bits);
    }
    tanh_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        tanh_tile(i);
    }
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        mul_unary_tile(i, clamp_bits);
    }
    relu_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        relu_tile(i);
    }
    square_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        square_tile(i);
    }
    typecast_tile_init<f32_fmt, bf16_fmt>();
    for (uint32_t i = 0; i < n; ++i) {
        typecast_tile<f32_fmt, bf16_fmt>(i);
    }
}

FORCE_INLINE void gate_block(uint32_t b1, uint32_t r) {
    if constexpr (probe == 2) {
        return;
    }
    // x @ w1 block -> bf16 (packer) -> cb_hpre
    reconfig_data_format(cb_w1, cb_x);
    pack_reconfig_data_format(cb_hpre);
    matmul_block_init(cb_x, cb_w1, 0, nb1, 1, 1);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < latent_tiles; ++kt) {
        matmul_block(cb_x, cb_w1, r * latent_tiles + kt, kt * nb1, 0, false, nb1, 1, 1);
    }
    tile_regs_commit();
    cb_reserve_back(cb_hpre, nb1);
    tile_regs_wait();
    for (uint32_t i = 0; i < nb1; ++i) {
        pack_tile(i, cb_hpre);
    }
    tile_regs_release();
    cb_push_back(cb_hpre, nb1);
    // activation in fp32 -> bf16 h
    cb_wait_front(cb_hpre, nb1);
    reconfig_data_format_srca(cb_hpre);
    pack_reconfig_data_format(cb_h);
    copy_init(cb_hpre);
    tile_regs_acquire();
    for (uint32_t i = 0; i < nb1; ++i) {
        copy_tile(cb_hpre, i, i);
    }
    if constexpr (probe != 3) {
        activation(nb1);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < nb1; ++i) {
        pack_tile<true>(i, cb_h, r * hidden_tiles + b1 * nb1 + i);
    }
    tile_regs_release();
    cb_pop_front(cb_hpre, nb1);
}

FORCE_INLINE void down_block(uint32_t r) {
    if constexpr (probe == 2) {
        cb_reserve_back(cb_out, nb2);
        cb_push_back(cb_out, nb2);
        return;
    }
    reconfig_data_format(cb_w2, cb_h);
    pack_reconfig_data_format(cb_out);
    matmul_block_init(cb_h, cb_w2, 0, nb2, 1, 1);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < hidden_tiles; ++kt) {
        matmul_block(cb_h, cb_w2, r * hidden_tiles + kt, kt * nb2, 0, false, nb2, 1, 1);
    }
    reconfig_data_format_srca(cb_wt);
    copy_init(cb_wt);
    copy_tile(cb_wt, r, nb2);
    mul_binary_tile_init();
    for (uint32_t j = 0; j < nb2; ++j) {
        mul_binary_tile(j, nb2, j);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, nb2);
    tile_regs_wait();
    for (uint32_t j = 0; j < nb2; ++j) {
        pack_tile(j, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, nb2);
}
}  // namespace

void kernel_main() {
    const uint32_t rot = get_arg_val<uint32_t>(0);  // the reader's block order rotation
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w1, cb_hpre);
    cb_wait_front(cb_ctl, 1);
    const uint32_t jobs = read_tile_value(cb_ctl, 0, 0);
    if (jobs == 0) {
        return;
    }
    MATH((ckernel::zeroacc()));
    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t n = read_tile_value(cb_ctl, 0, 2 + 3 * j + 2);
        const uint32_t tiles = (n + 31) / 32;
        for (uint32_t s0 = 0; s0 < tiles; s0 += rmax) {
            const uint32_t rc = tiles - s0 < rmax ? tiles - s0 : rmax;
            cb_reserve_back(cb_x, rmax * latent_tiles);
            for (uint32_t r = 0; r < rc; ++r) {
                if constexpr (probe == 2) {
                    cb_wait_front(cb_xrm, latent_tiles);
                    cb_pop_front(cb_xrm, latent_tiles);
                } else {
                    tilize_row_tile(r);
                }
            }
            cb_push_back(cb_x, rmax * latent_tiles);
            cb_wait_front(cb_x, rmax * latent_tiles);
            cb_reserve_back(cb_h, rmax * hidden_tiles);
            for (uint32_t i1 = 0; i1 < hidden_tiles / nb1; ++i1) {
                const uint32_t b1 = (i1 + rot) % (hidden_tiles / nb1);
                cb_wait_front(cb_w1, latent_tiles * nb1);
                for (uint32_t r = 0; r < rc; ++r) {
                    gate_block(b1, r);
                }
                cb_pop_front(cb_w1, latent_tiles * nb1);
            }
            cb_push_back(cb_h, rmax * hidden_tiles);
            cb_pop_front(cb_x, rmax * latent_tiles);
            cb_wait_front(cb_h, rmax * hidden_tiles);
            cb_wait_front(cb_wt, rmax);
            for (uint32_t b2 = 0; b2 < latent_tiles / nb2; ++b2) {
                cb_wait_front(cb_w2, hidden_tiles * nb2);
                for (uint32_t r = 0; r < rc; ++r) {
                    down_block(r);
                }
                cb_pop_front(cb_w2, hidden_tiles * nb2);
            }
            cb_pop_front(cb_wt, rmax);
            cb_pop_front(cb_h, rmax * hidden_tiles);
        }
    }
    cb_pop_front(cb_ctl, 1);
}
