// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused residual-stream program, prefill rows (N9), compute. The decode form's math (compute.cpp) on whole row
// tiles, one core per row tile (no cross-core exchange):
//   write (optional): S'_s = S_s * ret_s + (y_0 + y_1 ...) * w_s           (ops.write after ops.all_reduce's sum)
//   read r (0..2):    x = bf16(sum_s f_s S'_s) (stream order, as ops.read's prefill adds)
//                     out = bf16(x * rsqrt(sum_D(x^2) / D + eps) * norm_w)
// Pass 1 streams the column chunks: the write, the mixes (kept in L1 as bf16, exact after the RNE), and the running
// sum of squares per read; then the statistic (SFPU row sum, broadcast as hi + lo); pass 2 normalizes from L1.
// Named compile-time: ns, yp, kc, dt, rt, write, reads, inv_d_bits. Runtime: me, ncores, ret[3], w[3], f_r[ns] per read.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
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
#include "resid_sfpu.h"
#include "rows_cbs.h"

using namespace ckernel;
using namespace resid_rows;

namespace {
constexpr uint32_t NS = get_named_compile_time_arg_val("ns");
constexpr uint32_t YP = get_named_compile_time_arg_val("yp");
constexpr uint32_t KC = get_named_compile_time_arg_val("kc");
constexpr uint32_t DT = get_named_compile_time_arg_val("dt");
constexpr uint32_t RT = get_named_compile_time_arg_val("rt");
constexpr bool do_write = get_named_compile_time_arg_val("write") != 0;
constexpr uint32_t reads = get_named_compile_time_arg_val("reads");
constexpr uint32_t inv_d_bits = get_named_compile_time_arg_val("inv_d_bits");
constexpr uint32_t eps_bits = 0x3727C5AC;  // 1e-5f (ops.rms)
static_assert(NS == 3 || (NS == 1 && !do_write), "streams");
static_assert(reads <= 2 && (do_write || reads > 0) && DT % KC == 0, "geometry");

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void pack_to(uint32_t dst, uint32_t cb) {
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
}

ALWI uint32_t acc_cb(uint32_t r) { return r == 0 ? cb_acc0 : cb_acc1; }
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t ncores = get_arg_val<uint32_t>(a++);
    uint32_t ret[3], wr[3], fr[2][3];
    for (uint32_t s = 0; s < 3; ++s) ret[s] = get_arg_val<uint32_t>(a++);
    for (uint32_t s = 0; s < 3; ++s) wr[s] = get_arg_val<uint32_t>(a++);
    for (uint32_t r = 0; r < reads; ++r)
        for (uint32_t s = 0; s < NS; ++s) fr[r][s] = get_arg_val<uint32_t>(a++);

    compute_kernel_hw_startup(cb_s, cb_s, cb_sn);
    if constexpr (reads > 0) {
        cb_wait_front(cb_nw, reads * DT);
        cb_wait_front(cb_one, 1);
    }

    for (uint32_t rt = me; rt < RT; rt += ncores) {
        // pass 1: column chunks
        for (uint32_t c0 = 0; c0 < DT; c0 += KC) {
            cb_wait_front(cb_s, NS * KC);
            uint32_t src = cb_s;
            if constexpr (do_write) {
                cb_wait_front(cb_y, YP * KC);
                cb_reserve_back(cb_sn, 3 * KC);
                cb_reserve_back(cb_snc, 3 * KC);
                for (uint32_t s = 0; s < 3; ++s) {
                    for (uint32_t k = 0; k < KC; ++k) {
                        tile_regs_acquire();
                        copy_in(cb_s, s * KC + k, 0);
                        copy_in(cb_y, k, 1);
                        for (uint32_t p = 1; p < YP; ++p) {
                            copy_tile(cb_y, p * KC + k, 2);
                            add_binary_tile_init();
                            add_binary_tile(1, 2, 1);
                            copy_init(cb_y);
                        }
                        binop_with_scalar_tile_init();
                        mul_unary_tile(0, ret[s]);
                        mul_unary_tile(1, wr[s]);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_to(0, cb_sn);
                        pack_to(0, cb_snc);
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_sn, 3 * KC);
                cb_push_back(cb_snc, 3 * KC);
                cb_pop_front(cb_y, YP * KC);
                cb_wait_front(cb_snc, 3 * KC);
                src = cb_snc;
            }
            for (uint32_t r = 0; r < reads; ++r) {
                cb_reserve_back(cb_mix, KC);
                cb_reserve_back(cb_sq, KC);
                for (uint32_t k = 0; k < KC; ++k) {
                    tile_regs_acquire();
                    if constexpr (NS == 3) {
                        copy_in(src, k, 0);
                        copy_in(src, KC + k, 1);
                        copy_tile(src, 2 * KC + k, 2);
                        binop_with_scalar_tile_init();
                        mul_unary_tile(0, fr[r][0]);
                        mul_unary_tile(1, fr[r][1]);
                        mul_unary_tile(2, fr[r][2]);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                        add_binary_tile(0, 2, 0);
                    } else {
                        copy_in(src, k, 0);
                        binop_with_scalar_tile_init();
                        mul_unary_tile(0, fr[r][0]);
                    }
                    resid_rne_init();
                    resid_rne_tile(0);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 0, 1);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_to(0, cb_mix);
                    pack_to(1, cb_sq);
                    tile_regs_release();
                }
                cb_push_back(cb_mix, KC);
                cb_push_back(cb_sq, KC);
                // running sum of squares (elementwise; the row sum comes once per row tile)
                const uint32_t acc = acc_cb(r);
                cb_wait_front(cb_sq, KC);
                tile_regs_acquire();
                uint32_t k1 = 0;
                if (c0 == 0) {
                    copy_in(cb_sq, 0, 0);
                    k1 = 1;
                } else {
                    cb_wait_front(acc, 1);
                    copy_in(acc, 0, 0);
                    cb_pop_front(acc, 1);
                }
                copy_init(cb_sq);
                for (uint32_t k = k1; k < KC; ++k) {
                    copy_in(cb_sq, k, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(acc, 1);
                pack_to(0, acc);
                cb_push_back(acc, 1);
                tile_regs_release();
                cb_pop_front(cb_sq, KC);
            }
            cb_pop_front(cb_s, NS * KC);
            if constexpr (do_write) {
                cb_pop_front(cb_snc, 3 * KC);
            }
        }

        // statistic and pass 2 per read
        if constexpr (reads > 0) {
            cb_wait_front(cb_mix, reads * DT);
        }
        for (uint32_t r = 0; r < reads; ++r) {
            const uint32_t acc = acc_cb(r);
            cb_wait_front(acc, 1);
            cb_reserve_back(cb_rh, 1);
            cb_reserve_back(cb_rl, 1);
            tile_regs_acquire();
            copy_in(acc, 0, 0);
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_d_bits);
            add_unary_tile(0, eps_bits);
            rsqrt_tile_init();
            rsqrt_tile(0);
            gdp_split_tile_init();
            gdp_split_tile(0, 1, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(1, cb_rh);
            pack_to(2, cb_rl);
            tile_regs_release();
            cb_push_back(cb_rh, 1);
            cb_push_back(cb_rl, 1);
            cb_pop_front(acc, 1);

            cb_wait_front(cb_rh, 1);
            cb_wait_front(cb_rl, 1);
            cb_reserve_back(cb_rsf, 1);
            tile_regs_acquire();
            reconfig_data_format(cb_one, cb_rh);
            mul_bcast_cols_init(cb_one, cb_rh);
            mul_tiles_bcast_cols(cb_one, cb_rh, 0, 0, 0);
            mul_tiles_bcast_cols(cb_one, cb_rl, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_rsf);
            tile_regs_release();
            cb_push_back(cb_rsf, 1);
            cb_pop_front(cb_rh, 1);
            cb_pop_front(cb_rl, 1);

            cb_wait_front(cb_rsf, 1);
            for (uint32_t c0 = 0; c0 < DT; c0 += KC) {
                cb_reserve_back(cb_out, KC);
                for (uint32_t k = 0; k < KC; ++k) {
                    tile_regs_acquire();
                    copy_in(cb_mix, c0 * reads + r * KC + k, 0);
                    copy_in(cb_rsf, 0, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    copy_in(cb_nw, r * DT + c0 + k, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    resid_rne_init();
                    resid_rne_tile(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_to(0, cb_out);
                    tile_regs_release();
                }
                cb_push_back(cb_out, KC);
            }
            cb_pop_front(cb_rsf, 1);
        }
        if constexpr (reads > 0) {
            cb_pop_front(cb_mix, reads * DT);
        }
    }
}
