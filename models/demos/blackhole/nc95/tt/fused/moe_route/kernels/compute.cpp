// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused MoE router tail, compute (rows 0..T-1 of one tile row; fp32 SFPU throughout):
//   scores = sigmoid(logits); keys = scores + bias            -> keys to the writer (top-k on the RISC-V)
//   w = scores * mask; w = w * (1 / sum_row(w)) * scale   mask = gez(keys - thr): keys >= the 10th key (the writer's
//   thr tile; the sign of an fp32 difference is exact), keys recomputed from the kept scores and bias
// The chain's ops (MoELayer.route) in its order; the row sum is the SFPU reduce (order differs from ttnn.sum; each row
// in the order of tile rows 0..3 whatever its position, kernels/row_sum.h), and
// 1 / sum is broadcast over the columns as hi + lo bcast_cols products (~2^-20).
// Compile-time args: 0 T, 1 ET. Runtime args: scale (float bits).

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
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/comp.h"
#include "../../kernels/gdp_rows.h"
#include "../../kernels/gdp_split.h"
#include "../../kernels/row_sum.h"
#include "cbs.h"

using namespace ckernel;
using namespace mroute;

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t ET = get_compile_time_arg_val(1);
#ifdef ROUTE_EH
constexpr bool split = ROUTE_EH < ET;  // N18: keys also to the reader's half of the top-k scan
#else
constexpr bool split = false;
#endif

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
}  // namespace

void kernel_main() {
    const uint32_t scale_bits = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_lg, cb_lg, cb_sc);
    CircularBuffer(cb_lg).wait_front(ET);
    CircularBuffer(cb_bias).wait_front(ET);
    CircularBuffer(cb_sc).reserve_back(ET);
    CircularBuffer(cb_keys).reserve_back(ET);
    CircularBuffer(cb_keys2).reserve_back(ET);
    if constexpr (split) {
        CircularBuffer(cb_keys3).reserve_back(ET);
    }
    for (uint32_t i = 0; i < ET; ++i) {
        tile_regs_acquire();
        copy_in(cb_lg, i, 0);
        sigmoid_tile_init<false>();
        sigmoid_tile<gdp_rows::mode<T>, false, DST_ACCUM_MODE, gdp_rows::iterations<T>>(0);
        copy_in(cb_bias, i, 1);
        add_binary_tile_init();
        gdp_rows::add<T>(0, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sc);
        pack_tile(0, cb_sc);
        pack_tile(1, cb_keys);
        pack_tile(1, cb_keys2);
        if constexpr (split) {
            pack_tile(1, cb_keys3);
        }
        tile_regs_release();
    }
    if constexpr (split) {
        CircularBuffer(cb_keys3).push_back(ET);
    }
    CircularBuffer(cb_sc).push_back(ET);
    CircularBuffer(cb_keys).push_back(ET);
    CircularBuffer(cb_keys2).push_back(ET);
    CircularBuffer(cb_lg).pop_front(ET);
    CircularBuffer(cb_bias).pop_front(ET);

    // 1 / sum_row(scores * mask), broadcast
    // wu = scores * mask, mask = gez(keys - thr) (exact sign of the fp32 difference)
    CircularBuffer(cb_mask).wait_front(1);
    CircularBuffer(cb_sc).wait_front(ET);
    CircularBuffer(cb_keys2).wait_front(ET);
    CircularBuffer(cb_wu).reserve_back(ET);
    for (uint32_t i = 0; i < ET; ++i) {
        tile_regs_acquire();
        copy_in(cb_sc, i, 0);
        copy_in(cb_keys2, i, 1);
        copy_in(cb_mask, 0, 2);
        sub_binary_tile_init();
        gdp_rows::sub<T>(1, 2, 1);
        gez_tile_init();
        gez_tile(1);
        mul_binary_tile_init();
        gdp_rows::mul<T>(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_wu);
        pack_tile(0, cb_wu);
        tile_regs_release();
    }
    CircularBuffer(cb_wu).push_back(ET);
    CircularBuffer(cb_mask).pop_front(1);
    CircularBuffer(cb_sc).pop_front(ET);
    CircularBuffer(cb_keys2).pop_front(ET);

    CircularBuffer(cb_wu).wait_front(ET);
    CircularBuffer(cb_rh).reserve_back(1);
    CircularBuffer(cb_rl).reserve_back(1);
    tile_regs_acquire();
    copy_in(cb_wu, 0, 0);
    for (uint32_t i = 1; i < ET; ++i) {
        copy_tile(cb_wu, i, 1);
        add_binary_tile_init();
        gdp_rows::add<T>(0, 1, 0);
        copy_init(cb_wu);
    }
    row_sum<T, 3>(0);  // row-position invariant (N17; DST 3 scratch)
    recip_tile_init();
    recip_tile(0);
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

    CircularBuffer(cb_rh).wait_front(1);
    CircularBuffer(cb_rl).wait_front(1);
    CircularBuffer(cb_one).wait_front(1);
    CircularBuffer(cb_rsf).reserve_back(1);
    tile_regs_acquire();
    reconfig_data_format(cb_one, cb_rh);
    mul_bcast_cols_init(cb_one, cb_rh);
    mul_tiles_bcast_cols(cb_one, cb_rh, 0, 0, 0);
    mul_tiles_bcast_cols(cb_one, cb_rl, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_rsf);
    pack_tile(0, cb_rsf);
    tile_regs_release();
    CircularBuffer(cb_rsf).push_back(1);
    CircularBuffer(cb_rh).pop_front(1);
    CircularBuffer(cb_rl).pop_front(1);

    CircularBuffer(cb_rsf).wait_front(1);
    CircularBuffer(cb_w).reserve_back(ET);
    for (uint32_t i = 0; i < ET; ++i) {
        tile_regs_acquire();
        copy_in(cb_wu, i, 0);
        copy_in(cb_rsf, 0, 1);
        mul_binary_tile_init();
        gdp_rows::mul<T>(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_w);
        pack_tile(0, cb_w);
        tile_regs_release();
    }
    CircularBuffer(cb_w).push_back(ET);
    CircularBuffer(cb_rsf).pop_front(1);
    CircularBuffer(cb_one).pop_front(1);
    CircularBuffer(cb_wu).pop_front(ET);
}
