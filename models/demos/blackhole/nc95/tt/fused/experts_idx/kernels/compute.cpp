// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 indexed experts, compute (HiFi4, fp32 DST: the indexed sparse_matmul pair's fidelity and accumulation).
//   A role: per hidden column and expert group (N20): h = lat @ w1[e] over the LT k tiles (one DST accumulation), packed bf16
//           (the sparse_matmul output rounding); the compact column -> relu(16 tanh(h/16))^2 -> RNE bf16 (Ops.relu2 +
//           Ops.bf16 on the bf16 h, as the composed chain).
//   B role: per expert group and compact h tile of its slots: o_q = h @ w2[e] over this core's KQ k tiles (fp32); then sum_j P_j * W_j (rows < T, fp32
//           SFPU) -> the quarter's weighted partial; the owner adds the other quarters' partials in quarter order.
// Not bitwise against the composed experts: the second product sums its k quarters as weighted partials.
// Compile-time args: 0 T, 1 KK, 2 LT, 3 KQ, 4 Q, 5 CT, 6 clamp bits, 7 1/clamp bits. Runtime args: is_a, nA, q.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../../kernels/gdp_rows.h"
#include "../../resid/kernels/resid_sfpu.h"
#include "cbs.h"
#include "xidx_zone.h"

using namespace ckernel;
using namespace xidx;

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t KK = get_compile_time_arg_val(1);
constexpr uint32_t LT = get_compile_time_arg_val(2);
constexpr uint32_t KQ = get_compile_time_arg_val(3);
constexpr uint32_t Q = get_compile_time_arg_val(4);
constexpr uint32_t CT = get_compile_time_arg_val(5);
constexpr uint32_t clamp_bits = get_compile_time_arg_val(6);
constexpr uint32_t inv_clamp = get_compile_time_arg_val(7);

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
}  // namespace

void kernel_main() {
    XZONE("x-cp-all")
    const uint32_t is_a = get_arg_val<uint32_t>(0);
    const uint32_t nA = get_arg_val<uint32_t>(1);
    const uint32_t q = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_lat, cb_w1, cb_hs);
    CircularBuffer(cb_ctl).wait_front(1);
    const uint32_t nv = read_tile_value(cb_ctl, 0, 0);
    const uint32_t nu = read_tile_value(cb_ctl, 0, 1);  // N20: expert groups (cb_ctl layout: reader.cpp)

    if (is_a) {
        CircularBuffer(cb_lat).wait_front(LT);
        for (uint32_t c = 0; c < nA; ++c) {
            for (uint32_t v = 0; v < nu; ++v) {  // one h tile per group: row t = lat row t @ w1[e]
                XZB("x-cp-w1w")
                CircularBuffer(cb_w1).wait_front(LT);
                XZE
                CircularBuffer(cb_hs).reserve_back(1);
                tile_regs_acquire();
                reconfig_data_format<SrcOrder::Reverse>(cb_lat, cb_w1);
                matmul_init(cb_lat, cb_w1);
                for (uint32_t k = 0; k < LT; ++k) {
                    matmul_tiles(cb_lat, cb_w1, k, k, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_hs);
                pack_tile(0, cb_hs);
                tile_regs_release();
                CircularBuffer(cb_hs).push_back(1);
                CircularBuffer(cb_w1).pop_front(LT);
            }
            XZB("x-cp-hcw")
            CircularBuffer(cb_hc).wait_front(CT);
            XZE
            XZB("x-cp-relu")
            CircularBuffer(cb_hr).reserve_back(CT);
            for (uint32_t g = 0; g < CT; ++g) {
                tile_regs_acquire();
                copy_in(cb_hc, g, 0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, inv_clamp);
                tanh_tile_init<false>();
                tanh_tile<false>(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, clamp_bits);
                relu_tile_init();
                relu_tile(0);
                mul_binary_tile_init();
                mul_binary_tile(0, 0, 0);
                resid_rne_init();
                resid_rne_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_hr);
                pack_tile(0, cb_hr);
                tile_regs_release();
            }
            XZE
            CircularBuffer(cb_hr).push_back(CT);
            CircularBuffer(cb_hc).pop_front(CT);
        }
        CircularBuffer(cb_lat).pop_front(LT);
    }

    // B role
    XZB("x-cp-hw")
    CircularBuffer(cb_h).wait_front(KQ * CT);
    XZE
    // per group: its w2 quarter once; one o tile per compact h tile its slots fall in (slots ascending in a group)
    for (uint32_t u = 0; u < nu; ++u) {
        const uint32_t i1 = read_tile_value(cb_ctl, 0, 2 + nv + u + 1);
        uint32_t i = read_tile_value(cb_ctl, 0, 2 + nv + u);
        XZB("x-cp-w2w")
        CircularBuffer(cb_w2).wait_front(KQ);
        XZE
        while (i < i1) {
            const uint32_t g = read_tile_value(cb_ctl, 0, 2 + i) >> 5;
            while (i < i1 && (read_tile_value(cb_ctl, 0, 2 + i) >> 5) == g) {
                ++i;
            }
            CircularBuffer(cb_os).reserve_back(1);
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_h, cb_w2);
            matmul_init(cb_h, cb_w2);
            for (uint32_t kk = 0; kk < KQ; ++kk) {
                matmul_tiles(cb_h, cb_w2, kk * CT + g, kk, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_os);
            pack_tile(0, cb_os);
            tile_regs_release();
            CircularBuffer(cb_os).push_back(1);
        }
        CircularBuffer(cb_w2).pop_front(KQ);
    }
    XZB("x-cp-pw")
    CircularBuffer(cb_w).wait_front(KK);
    CircularBuffer(cb_p).wait_front(KK);
    XZE
    const uint32_t out = q == 0 ? cb_out : cb_part;
    CircularBuffer(out).reserve_back(1);
    tile_regs_acquire();
    for (uint32_t j = 0; j < KK; ++j) {
        const uint32_t d = j == 0 ? 0 : 1;
        copy_in(cb_p, j, d);
        copy_in(cb_w, j, 2);
        mul_binary_tile_init();
        gdp_rows::mul<T>(d, 2, d);
        if (j > 0) {
            add_binary_tile_init();
            gdp_rows::add<T>(0, 1, 0);
        }
    }
    if (q == 0 && Q > 1) {
        XZB("x-cp-rcvw")
        CircularBuffer(cb_rcv).wait_front(Q - 1);
        XZE
        for (uint32_t p = 0; p < Q - 1; ++p) {
            copy_in(cb_rcv, p, 1);
            add_binary_tile_init();
            gdp_rows::add<T>(0, 1, 0);
        }
        CircularBuffer(cb_rcv).pop_front(Q - 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out);
    pack_tile(0, out);
    tile_regs_release();
    CircularBuffer(out).push_back(1);
    CircularBuffer(cb_p).pop_front(KK);
    CircularBuffer(cb_w).pop_front(KK);
    CircularBuffer(cb_h).pop_front(KQ * CT);
}
