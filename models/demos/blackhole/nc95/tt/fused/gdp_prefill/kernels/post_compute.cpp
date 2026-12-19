// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill post rows, compute. Per unit (32 tokens, one head), the gated RMS norm of the composed path:
//   g = o * silu(z); out = g * rsqrt(sum(g * g) / 64 + 1e-5) * o_norm, rounded to bf16 (nearest even).
// The row statistic stays on the SFPU in fp32 and is broadcast as hi + lo (the gdp_step gated_norm, full tiles).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "../../kernels/gdp_split.h"
#include "cbs.h"

using namespace gdp_post;

namespace {
constexpr uint32_t eps_rms_bits = 0x3727C5AC;  // 1e-5f (ops.rms)
constexpr uint32_t inv_dv_bits = 0x3C800000;   // 1/64

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void row_stat() {
    cb_wait_front(cb_g, dv_tiles);
    cb_reserve_back(cb_sqh, 1);
    cb_reserve_back(cb_sql, 1);
    pack_reconfig_data_format(cb_sqh);
    tile_regs_acquire();
    for (uint32_t t = 0; t < dv_tiles; ++t) {
        const uint32_t d = t == 0 ? 0 : 1;
        copy_in(cb_g, t, d);
        copy_tile(cb_g, t, d + 1);
        mul_binary_tile_init();
        mul_binary_tile(d, d + 1, d);
        if (t > 0) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_dv_bits);
    add_unary_tile(0, eps_rms_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    gdp_split_tile_init();
    gdp_split_tile(0, 1, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, cb_sqh);
    pack_tile(2, cb_sql);
    tile_regs_release();
    cb_push_back(cb_sqh, 1);
    cb_push_back(cb_sql, 1);

    cb_wait_front(cb_sqh, 1);
    cb_wait_front(cb_sql, 1);
    cb_reserve_back(cb_rsf, 1);
    pack_reconfig_data_format(cb_rsf);
    tile_regs_acquire();
    reconfig_data_format(cb_one, cb_sqh);
    mul_bcast_cols_init(cb_one, cb_sqh);
    mul_tiles_bcast_cols(cb_one, cb_sqh, 0, 0, 0);
    mul_tiles_bcast_cols(cb_one, cb_sql, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsf);
    tile_regs_release();
    cb_push_back(cb_rsf, 1);
    cb_pop_front(cb_sqh, 1);
    cb_pop_front(cb_sql, 1);
}

ALWI void gated_norm() {
    cb_wait_front(cb_o, dv_tiles);
    cb_wait_front(cb_z, dv_tiles);
    cb_wait_front(cb_w, dv_tiles);
    cb_reserve_back(cb_g, dv_tiles);
    pack_reconfig_data_format(cb_g);
    for (uint32_t j = 0; j < dv_tiles; ++j) {
        tile_regs_acquire();
        copy_in(cb_z, j, 0);
        silu_tile_init();
        silu_tile(0);
        copy_in(cb_o, j, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_g);
        tile_regs_release();
    }
    cb_push_back(cb_g, dv_tiles);
    cb_pop_front(cb_z, dv_tiles);
    cb_pop_front(cb_o, dv_tiles);

    // o_norm over every row (1.0 * w, exact)
    cb_reserve_back(cb_wf, dv_tiles);
    pack_reconfig_data_format(cb_wf);
    for (uint32_t j = 0; j < dv_tiles; ++j) {
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_w);
        mul_bcast_rows_init(cb_one, cb_w);
        mul_tiles_bcast_rows(cb_one, cb_w, 0, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_wf);
        tile_regs_release();
    }
    cb_push_back(cb_wf, dv_tiles);
    cb_pop_front(cb_w, dv_tiles);

    row_stat();

    cb_wait_front(cb_rsf, 1);
    cb_wait_front(cb_wf, dv_tiles);
    cb_reserve_back(cb_out, dv_tiles);
    pack_reconfig_data_format(cb_out);
    for (uint32_t j = 0; j < dv_tiles; ++j) {
        tile_regs_acquire();
        copy_in(cb_g, j, 0);
        copy_in(cb_rsf, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_in(cb_wf, j, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        typecast_tile_init<0, 5>();
        typecast_tile<0, 5>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, dv_tiles);
    cb_pop_front(cb_rsf, 1);
    cb_pop_front(cb_wf, dv_tiles);
    cb_pop_front(cb_g, dv_tiles);
}
}  // namespace

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t ncores = get_arg_val<uint32_t>(1);
    const uint32_t nunits = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(cb_o, cb_z, cb_out);
    cb_wait_front(cb_one, 1);
    for (uint32_t u = me; u < nunits; u += ncores) {
        gated_norm();
    }
}
