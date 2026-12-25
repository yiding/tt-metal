// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused MoE router tail, multi-core form (N40), compute. Every op and its order per element is compute.cpp's
// (the single-core form); only the tiles a core runs them on differ:
//   every core, its G tiles:  scores = sigmoid(logits); keys = scores + bias            -> keys to the writer
//                             wu = scores * gez(keys - thr)                             -> wu rows to the merge core
//   merge core:  1 / sum_row(wu) from all ET tiles in tile order 0..ET-1 (cb_wall), hi / lo, bcast over the columns;
//                the selected experts' weights gw = (g * 1/sum) * scale on the gathered tile g (cb_g: wu of rank j of
//                row t at row t, column j; the SFPU ops are per element, so the position does not change a bit);
//                with ROUTE_DENSE also the dense weights w of all ET tiles (as compute.cpp's last pass)
// Compile-time args: 0 T, 1 G, 2 ET. Runtime args: scale (float bits), merge.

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
#include "route_zone.h"

using namespace ckernel;
using namespace mroute;

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t G = get_compile_time_arg_val(1);
constexpr uint32_t ET = get_compile_time_arg_val(2);

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// x (cb, tile) * rsf * scale -> out (compute.cpp's last pass, one tile)
ALWI void scaled(uint32_t cb, uint32_t tile, uint32_t out, uint32_t scale_bits) {
    tile_regs_acquire();
    copy_in(cb, tile, 0);
    copy_in(cb_rsf, 0, 1);
    mul_binary_tile_init();
    gdp_rows::mul<T>(0, 1, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, scale_bits);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out);
    pack_tile(0, out);
    tile_regs_release();
}
}  // namespace

void kernel_main() {
    const uint32_t scale_bits = get_arg_val<uint32_t>(0);
    const uint32_t merge = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_lg, cb_lg, cb_sc);
    RZONE("r-cp-all")
    RZB("r-cp-inwait")
    CircularBuffer(cb_lg).wait_front(G);
    CircularBuffer(cb_bias).wait_front(G);
    CircularBuffer(cb_sc).reserve_back(G);
    CircularBuffer(cb_keys).reserve_back(G);
    CircularBuffer(cb_keys2).reserve_back(G);
    RZE
    RZB("r-cp-keys")
    for (uint32_t i = 0; i < G; ++i) {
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
        tile_regs_release();
    }
    CircularBuffer(cb_keys).push_back(G);
    CircularBuffer(cb_sc).push_back(G);
    CircularBuffer(cb_keys2).push_back(G);
    CircularBuffer(cb_lg).pop_front(G);
    CircularBuffer(cb_bias).pop_front(G);
    RZE

    // wu = scores * mask, mask = gez(keys - thr) (exact sign of the fp32 difference)
    RZB("r-cp-mwait")
    CircularBuffer(cb_mask).wait_front(1);
    RZE
    RZB("r-cp-wu")
    CircularBuffer(cb_sc).wait_front(G);
    CircularBuffer(cb_keys2).wait_front(G);
    CircularBuffer(cb_wu).reserve_back(G);
    for (uint32_t i = 0; i < G; ++i) {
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
    CircularBuffer(cb_wu).push_back(G);
    CircularBuffer(cb_mask).pop_front(1);
    CircularBuffer(cb_sc).pop_front(G);
    CircularBuffer(cb_keys2).pop_front(G);
    RZE
    if (!merge) {
        return;
    }

    // 1 / sum_row(wu) over all ET tiles (the merge core's writer gathered every core's rows), broadcast
    RZB("r-cp-wallwait")
    CircularBuffer(cb_wall).wait_front(ET);
    RZE
    RZB("r-cp-chain")
    CircularBuffer(cb_rh).reserve_back(1);
    CircularBuffer(cb_rl).reserve_back(1);
    tile_regs_acquire();
    copy_in(cb_wall, 0, 0);
    for (uint32_t i = 1; i < ET; ++i) {
        copy_tile(cb_wall, i, 1);
        add_binary_tile_init();
        gdp_rows::add<T>(0, 1, 0);
        copy_init(cb_wall);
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
    RZE

    RZB("r-cp-rsf")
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
    RZE

    RZB("r-cp-gw")
    CircularBuffer(cb_rsf).wait_front(1);
    CircularBuffer(cb_g).wait_front(1);
    CircularBuffer(cb_gw).reserve_back(1);
    scaled(cb_g, 0, cb_gw, scale_bits);
    CircularBuffer(cb_gw).push_back(1);
    CircularBuffer(cb_g).pop_front(1);
    RZE
#ifdef ROUTE_DENSE
    CircularBuffer(cb_w).reserve_back(ET);
    for (uint32_t i = 0; i < ET; ++i) {
        scaled(cb_wall, i, cb_w, scale_bits);
    }
    CircularBuffer(cb_w).push_back(ET);
#endif
    CircularBuffer(cb_rsf).pop_front(1);
    CircularBuffer(cb_one).pop_front(1);
    CircularBuffer(cb_wall).pop_front(ET);
}
