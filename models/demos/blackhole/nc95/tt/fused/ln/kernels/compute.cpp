// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused LayerNorm, compute (N11 item 3; the exchange of tt/fused/resid): K hidden tiles of x per core, rows <= 16.
//   partials: row sums of x and of x^2 over this core's tiles (fp32 SFPU), exchanged; every core sums all N partials
//   in core order (the same statistic everywhere): mu = S1 / D, var = S2 / D - mu^2, r = rsqrt(var + eps);
//   out = bf16(((x - mu) * r) * w + b) (RNE), the composed Ops.layer_norm up to the variance form (one pass) and the
//   summation order. mu and r are broadcast over the columns as hi + lo bcast_cols products (~2^-20).
// Compile-time args: 0 K, 1 N. Runtime args: 1/D, eps (fp32 bits).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../../kernels/gdp_split.h"
#include "../../resid/kernels/resid_sfpu.h"
#include "../../resid/kernels/live_rows.h"
#include "../../kernels/row_sum.h"
#include "cbs.h"

using namespace ckernel;
using namespace ln;

namespace {
constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr uint32_t G = (N + 3) / 4;
#ifndef LN_ROWS
#define LN_ROWS 16
#endif
constexpr uint32_t ROWS = LN_ROWS;  // live rows (N17: the row sums are row-position invariant for rows > 4)
#ifndef LN_LIVE
#define LN_LIVE 0
#endif
// N41: the element-wise SFPU ops of the squares, the partial sums and the normalize over rows [0, ROWS) only
// (live_rows.h; bitwise there, the other rows keep their inputs: the output's padding = x's padding)
constexpr bool LIVE = LN_LIVE != 0;

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// face 0 of DST 0 = sum of the N gathered partials (tiles of 4 faces from g_base), in core order
template <uint32_t T>
ALWI void sum_tile(uint32_t g_base) {
    if constexpr (T < G) {
        constexpr uint32_t left = N - 4 * T;
        constexpr int nf = left >= 4 ? 4 : static_cast<int>(left);
        if constexpr (T == 0) {
            copy_in(cb_gat, g_base, 0);
            if constexpr (nf > 1) {
                resid_face_acc_tile<0, 1, nf - 1>(0);
            }
        } else {
            copy_in(cb_gat, g_base + T, 1);
            resid_face_acc_tile<1, 0, nf>(0);
        }
        sum_tile<T + 1>(g_base);
    }
}

// this core's partial row sums of the K tiles of `cb` -> cb_part (one tile, column 0)
ALWI void partial(uint32_t cb) {
    CircularBuffer(cb).wait_front(K);
    CircularBuffer(cb_part).reserve_back(1);
    tile_regs_acquire();
    copy_in(cb, 0, 0);
    for (uint32_t k = 1; k < K; ++k) {
        copy_tile(cb, k, 1);
        add_binary_tile_init();
        live_rows::add<LIVE, ROWS>(0, 1, 0);
        copy_init(cb);
    }
    row_sum<ROWS, 2>(0);  // row-position invariant (N17; DST 2 scratch)
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_part);
    pack_tile(0, cb_part);
    tile_regs_release();
    CircularBuffer(cb_part).push_back(1);
}

// column 0 of the tile in `cb` broadcast over the columns (hi + lo products with 1.0) -> `dst_cb`
ALWI void bcast(uint32_t cb, uint32_t dst_cb) {
    CircularBuffer(cb).wait_front(1);
    CircularBuffer(cb_rh).reserve_back(1);
    CircularBuffer(cb_rl).reserve_back(1);
    tile_regs_acquire();
    copy_in(cb, 0, 0);
    gdp_split_tile_init();
    gdp_split_tile(0, 1, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_rh);
    pack_tile(1, cb_rh);
    pack_tile(2, cb_rl);
    tile_regs_release();
    CircularBuffer(cb_rh).push_back(1);
    CircularBuffer(cb_rl).push_back(1);
    CircularBuffer(cb).pop_front(1);

    CircularBuffer(cb_rh).wait_front(1);
    CircularBuffer(cb_rl).wait_front(1);
    CircularBuffer(dst_cb).reserve_back(1);
    tile_regs_acquire();
    reconfig_data_format(cb_one, cb_rh);
    mul_bcast_cols_init(cb_one, cb_rh);
    mul_tiles_bcast_cols(cb_one, cb_rh, 0, 0, 0);
    mul_tiles_bcast_cols(cb_one, cb_rl, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    pack_tile(0, dst_cb);
    tile_regs_release();
    CircularBuffer(dst_cb).push_back(1);
    CircularBuffer(cb_rh).pop_front(1);
    CircularBuffer(cb_rl).pop_front(1);
}
}  // namespace

void kernel_main() {
    const uint32_t inv_d = get_arg_val<uint32_t>(0);
    const uint32_t eps = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_x, cb_x, cb_mix);
    CircularBuffer(cb_x).wait_front(K);
    CircularBuffer(cb_mix).reserve_back(K);
    CircularBuffer(cb_sq).reserve_back(K);
    for (uint32_t k = 0; k < K; ++k) {
        tile_regs_acquire();
        copy_in(cb_x, k, 0);
        mul_binary_tile_init();
        live_rows::mul<LIVE, ROWS>(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_mix);
        pack_tile(0, cb_mix);
        pack_tile(1, cb_sq);
        tile_regs_release();
    }
    CircularBuffer(cb_mix).push_back(K);
    CircularBuffer(cb_sq).push_back(K);
    CircularBuffer(cb_x).pop_front(K);
    partial(cb_mix);
    partial(cb_sq);
    CircularBuffer(cb_sq).pop_front(K);

    // statistics: S1 (packed), then S2 with S1 -> mu, var, r
    CircularBuffer(cb_gat).wait_front(2 * G);
    CircularBuffer(cb_s1).reserve_back(1);
    tile_regs_acquire();
    sum_tile<0>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_s1);
    pack_tile(0, cb_s1);
    tile_regs_release();
    CircularBuffer(cb_s1).push_back(1);
    CircularBuffer(cb_s1).wait_front(1);
    CircularBuffer(cb_r).reserve_back(1);
    CircularBuffer(cb_mu).reserve_back(1);
    tile_regs_acquire();
    sum_tile<0>(G);
    copy_in(cb_s1, 0, 1);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_d);  // E[x^2]
    mul_unary_tile(1, inv_d);  // mu
    mul_binary_tile_init();
    mul_binary_tile(1, 1, 2);  // mu^2
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0);  // var
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_r);
    pack_tile(0, cb_r);
    pack_tile(1, cb_mu);
    tile_regs_release();
    CircularBuffer(cb_r).push_back(1);
    CircularBuffer(cb_mu).push_back(1);
    CircularBuffer(cb_s1).pop_front(1);
    CircularBuffer(cb_gat).pop_front(2 * G);

    CircularBuffer(cb_one).wait_front(1);
    bcast(cb_r, cb_rsf);
    bcast(cb_mu, cb_mub);

    CircularBuffer(cb_rsf).wait_front(1);
    CircularBuffer(cb_mub).wait_front(1);
    CircularBuffer(cb_nw).wait_front(2 * K);
    CircularBuffer(cb_out).reserve_back(K);
    for (uint32_t k = 0; k < K; ++k) {
        tile_regs_acquire();
        copy_in(cb_mix, k, 0);
        copy_in(cb_mub, 0, 1);
        sub_binary_tile_init();
        live_rows::sub<LIVE, ROWS>(0, 1, 0);
        copy_in(cb_rsf, 0, 1);
        mul_binary_tile_init();
        live_rows::mul<LIVE, ROWS>(0, 1, 0);
        copy_in(cb_nw, k, 1);
        mul_binary_tile_init();
        live_rows::mul<LIVE, ROWS>(0, 1, 0);
        copy_in(cb_nw, K + k, 1);
        add_binary_tile_init();
        live_rows::add<LIVE, ROWS>(0, 1, 0);
        resid_rne_init();
        live_rows::rne<LIVE, ROWS>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    CircularBuffer(cb_out).push_back(K);
    CircularBuffer(cb_rsf).pop_front(1);
    CircularBuffer(cb_mub).pop_front(1);
    CircularBuffer(cb_nw).pop_front(2 * K);
    CircularBuffer(cb_mix).pop_front(K);
    CircularBuffer(cb_one).pop_front(1);
}
