// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused residual-stream program, compute (K hidden tiles of the 3 streams per core; one tile row = 1..16 rows).
//   write (optional): S'_s = S_s * ret_s + y * w_s                         (fp32 SFPU, the chain's ops.write)
//   read r (0..2):    x = bf16(sum_s f_s S'_s); out = bf16(x * rsqrt(mean_D(x^2) + eps) * norm_w)   (ops.read)
// The mean over the whole hidden needs every core's partial: each core packs its partial row sums (column 0, SFPU
// fp32 sums) to the writer, which sends face 0 to every core; the gathered partials are summed in core order on every
// core (bitwise the same statistic everywhere). Scalars (ret, w, f) are fp32 runtime args applied with the exact SFPU
// scalar multiply. The statistic is broadcast over the columns as hi + lo bcast_cols products (~2^-20).
// RESID_LIVE (N41): the element-wise SFPU ops of the write, the mixes, the squares and the normalize run over rows
// [0, RESID_ROWS) only (2 * ceil(rows / 4) SFPU iterations of faces 0-1, live_rows.h): those rows are bitwise the
// whole-tile ops'; the other rows keep their inputs (S' padding = S padding, an output's padding = the first mixed
// term's padding) and nothing computed on them reaches a live row (row sums, statistic and broadcasts are per row).
// Compile-time args: 0 K (tiles per core), 1 N (cores), 2 write, 3 reads, 4 D tiles (whole hidden).
// Runtime args: ret[3], w[3], f_r[3] for each read (float bits).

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
#include "resid_sfpu.h"
#include "live_rows.h"
#include "../../kernels/row_sum.h"
#include "cbs.h"
#include "resid_zone.h"  // NX1 measurement zones (off by default)

using namespace ckernel;
using namespace resid;

namespace {
constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr bool do_write = get_compile_time_arg_val(2) != 0;
constexpr uint32_t reads = get_compile_time_arg_val(3);
constexpr uint32_t DT = get_compile_time_arg_val(4);
constexpr uint32_t G = (N + 3) / 4;
#ifndef RESID_NS
#define RESID_NS 3
#endif
constexpr uint32_t NS = RESID_NS;
#ifndef RESID_YP
#define RESID_YP 1
#endif
constexpr uint32_t YP = RESID_YP;
#ifndef RESID_ROWS
#define RESID_ROWS 16
#endif
constexpr uint32_t ROWS = RESID_ROWS;  // live rows (N17: the row sums are row-position invariant for rows > 4)
#ifndef RESID_LIVE
#define RESID_LIVE 0
#endif
// N41: the element-wise SFPU ops (write, mixes, squares, normalize) over rows [0, ROWS) only (live_rows.h)
constexpr bool LIVE = RESID_LIVE != 0;
using live_rows::add;
using live_rows::mul;
using live_rows::mul_s;
using live_rows::rne;
#ifndef RESID_SP
#define RESID_SP 1
#endif
constexpr uint32_t SP = RESID_SP;  // one-stream reads of gathered partials: x = x_0 + x_1 + ... (N18; ops.all_reduce's order)
#ifndef RESID_Z
#define RESID_Z 0
#endif
constexpr bool has_z = RESID_Z != 0;  // y = sum_p (y_p + zs * z) (N18: MoE tail part_c + routed / tp, folded)
// y = y_0 + y_1 + ... (ops.all_reduce's local sum, same order; fp32 exact add)
#ifndef RESID_A
#define RESID_A 0
#endif
// N49 one-stream fold (the MTP layer's ARs): v = sum_p (S_p [+ zs * z]) + a, packed to cb_sn (the writer stores it as
// a one-stream S' when kept), then the reads mix v. The composed order: ops.all_reduce's card-order sum (with the MoE
// tail's per-card + routed / tp first), then ttnn.add(., a).
constexpr bool fold1 = RESID_A != 0;
static_assert(YP == 1 || do_write, "y parts");
static_assert(SP == 1 || NS == 1, "S parts: one stream only");
static_assert(!has_z || do_write || fold1, "z: a write or a one-stream fold");  // streams: 3 (the residual) or 1
static_assert(NS == 3 || (NS == 1 && !do_write), "streams");
static_assert(!fold1 || (NS == 1 && !do_write), "fold: one stream");
constexpr uint32_t SPR = fold1 ? 1 : SP;  // parts the reads sum (a fold sums them first)
#ifndef RESID_ZS
#define RESID_ZS 0x3F000000u
#endif
constexpr uint32_t zs_bits = RESID_ZS;  // z's factor (1 / tp)
constexpr uint32_t eps_bits = 0x3727C5AC;  // 1e-5f (ops.rms)
static_assert(reads <= max_reads && K * 3 <= 64, "geometry");

constexpr uint32_t inv_d_bits() {
    // 1/(32*DT) as fp32 bits (96 -> 1/3072, 24 -> 1/768)
    return DT == 96 ? 0x39AAAAABu : (DT == 24 ? 0x3AAAAAABu : 0u);
}
static_assert(inv_d_bits() != 0, "hidden size: add its 1/D");

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// face 0 of DST 0 = sum of the N gathered partials of read r, in core order (tiles of 4 faces)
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
}  // namespace

void kernel_main() {
    uint32_t ret[3], wr[3], fr[max_reads][3];
    uint32_t a = 0;
    for (uint32_t s = 0; s < 3; ++s) ret[s] = get_arg_val<uint32_t>(a++);
    for (uint32_t s = 0; s < 3; ++s) wr[s] = get_arg_val<uint32_t>(a++);
    for (uint32_t r = 0; r < reads; ++r)
        for (uint32_t s = 0; s < NS; ++s) fr[r][s] = get_arg_val<uint32_t>(a++);

    QZONE("rs-c-all")
    compute_kernel_hw_startup(cb_s, cb_s, cb_sn);
    // the reader pushes S, y, z and the weights after one read barrier: this wait is for all of them together
    QZB("rs-c-in") CircularBuffer(cb_s).wait_front(NS * SP * K); QZE
    uint32_t src = cb_s;
    if constexpr (do_write) {
        QZONE("rs-c-write")
        CircularBuffer(cb_y).wait_front(YP * K);
        if constexpr (has_z) {
            CircularBuffer(cb_z).wait_front(K);
        }
        CircularBuffer(cb_sn).reserve_back(3 * K);
        pack_reconfig_data_format(cb_sn);
        for (uint32_t s = 0; s < 3; ++s) {
            for (uint32_t k = 0; k < K; ++k) {
                tile_regs_acquire();
                copy_in(cb_s, s * K + k, 0);
                copy_in(cb_y, k, 1);
                if constexpr (has_z) {
                    // y_p + zs * z per part (ttnn.multiply then ttnn.add on each card), then the parts in order
                    copy_in(cb_z, k, 2);
                    binop_with_scalar_tile_init();
                    mul_s<LIVE, ROWS>(2, zs_bits);
                    add_binary_tile_init();
                    add<LIVE, ROWS>(1, 2, 1);
                    reconfig_data_format_srca(cb_y);
                    copy_init(cb_y);
                    for (uint32_t p = 1; p < YP; ++p) {
                        copy_tile(cb_y, p * K + k, 3);
                        add_binary_tile_init();
                        add<LIVE, ROWS>(3, 2, 3);
                        add<LIVE, ROWS>(1, 3, 1);
                        copy_init(cb_y);
                    }
                } else {
                    for (uint32_t p = 1; p < YP; ++p) {
                        copy_tile(cb_y, p * K + k, 2);
                        add_binary_tile_init();
                        add<LIVE, ROWS>(1, 2, 1);
                        copy_init(cb_y);
                    }
                }
                binop_with_scalar_tile_init();
                mul_s<LIVE, ROWS>(0, ret[s]);
                mul_s<LIVE, ROWS>(1, wr[s]);
                add_binary_tile_init();
                add<LIVE, ROWS>(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_sn);
                tile_regs_release();
            }
        }
        CircularBuffer(cb_sn).push_back(3 * K);
        CircularBuffer(cb_y).pop_front(YP * K);
        if constexpr (has_z) {
            CircularBuffer(cb_z).pop_front(K);
        }
        CircularBuffer(cb_sn).wait_front(3 * K);
        src = cb_sn;
    }

    if constexpr (fold1) {
        QZONE("rs-c-fold")
        CircularBuffer(cb_y).wait_front(K);
        if constexpr (has_z) {
            CircularBuffer(cb_z).wait_front(K);
        }
        CircularBuffer(cb_sn).reserve_back(K);
        pack_reconfig_data_format(cb_sn);
        for (uint32_t k = 0; k < K; ++k) {
            tile_regs_acquire();
            copy_in(cb_s, k, 0);
            if constexpr (has_z) {
                copy_in(cb_z, k, 2);
                binop_with_scalar_tile_init();
                mul_s<LIVE, ROWS>(2, zs_bits);
                add_binary_tile_init();
                add<LIVE, ROWS>(0, 2, 0);
            }
            for (uint32_t p = 1; p < SP; ++p) {
                copy_in(cb_s, p * K + k, 1);
                add_binary_tile_init();
                if constexpr (has_z) {
                    add<LIVE, ROWS>(1, 2, 1);
                }
                add<LIVE, ROWS>(0, 1, 0);
            }
            copy_in(cb_y, k, 1);
            add_binary_tile_init();
            add<LIVE, ROWS>(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sn);
            tile_regs_release();
        }
        CircularBuffer(cb_sn).push_back(K);
        CircularBuffer(cb_y).pop_front(K);
        if constexpr (has_z) {
            CircularBuffer(cb_z).pop_front(K);
        }
        CircularBuffer(cb_sn).wait_front(K);
        src = cb_sn;
    }

    // mixes and partial sums of squares of every read, then (after the exchange) the normed outputs
    for (uint32_t r = 0; r < reads; ++r) {
        QZONE("rs-c-mix")  // read r's mix, squares and partial row sums
        CircularBuffer(cb_mix).reserve_back(K);
        CircularBuffer(cb_sq).reserve_back(K);
        for (uint32_t k = 0; k < K; ++k) {
            tile_regs_acquire();
            if constexpr (NS == 3) {
                copy_in(src, k, 0);
                copy_in(src, K + k, 1);
                copy_tile(src, 2 * K + k, 2);
                binop_with_scalar_tile_init();
                mul_s<LIVE, ROWS>(0, fr[r][0]);
                mul_s<LIVE, ROWS>(1, fr[r][1]);
                mul_s<LIVE, ROWS>(2, fr[r][2]);
                add_binary_tile_init();
                add<LIVE, ROWS>(0, 1, 0);
                add<LIVE, ROWS>(0, 2, 0);
            } else {
                copy_in(src, k, 0);
                for (uint32_t p = 1; p < SPR; ++p) {
                    copy_tile(src, p * K + k, 1);
                    add_binary_tile_init();
                    add<LIVE, ROWS>(0, 1, 0);
                    copy_init(src);
                }
                binop_with_scalar_tile_init();
                mul_s<LIVE, ROWS>(0, fr[r][0]);
            }
            resid_rne_init();
            rne<LIVE, ROWS>(0);
            mul_binary_tile_init();
            mul<LIVE, ROWS>(0, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_mix);
            pack_tile(0, cb_mix);
            pack_tile(1, cb_sq);
            tile_regs_release();
        }
        CircularBuffer(cb_mix).push_back(K);
        CircularBuffer(cb_sq).push_back(K);

        CircularBuffer(cb_sq).wait_front(K);
        CircularBuffer(cb_part).reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_sq, 0, 0);
        for (uint32_t k = 1; k < K; ++k) {
            copy_tile(cb_sq, k, 1);
            add_binary_tile_init();
            add<LIVE, ROWS>(0, 1, 0);
            copy_init(cb_sq);
        }
        row_sum<ROWS, 2>(0);  // row-position invariant (N17; DST 2 scratch)
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_part);
        pack_tile(0, cb_part);
        tile_regs_release();
        CircularBuffer(cb_part).push_back(1);
        CircularBuffer(cb_sq).pop_front(K);
    }

    for (uint32_t r = 0; r < reads; ++r) {
        // the statistic: sum of every core's partial, / D, + eps, rsqrt, split; broadcast over the columns
        QZB("rs-c-gwait") CircularBuffer(cb_gat).wait_front((r + 1) * G); QZE
        QZB("rs-c-stat")
        CircularBuffer(cb_rh).reserve_back(1);
        CircularBuffer(cb_rl).reserve_back(1);
        tile_regs_acquire();
        sum_tile<0>(r * G);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_d_bits());
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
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
        QZE

        QZONE("rs-c-norm")
        CircularBuffer(cb_rsf).wait_front(1);
        CircularBuffer(cb_mix).wait_front((r + 1) * K);
        CircularBuffer(cb_nw).wait_front((r + 1) * K);
        CircularBuffer(cb_out).reserve_back(K);
        for (uint32_t k = 0; k < K; ++k) {
            tile_regs_acquire();
            copy_in(cb_mix, r * K + k, 0);
            copy_in(cb_rsf, 0, 1);
            mul_binary_tile_init();
            mul<LIVE, ROWS>(0, 1, 0);
            copy_in(cb_nw, r * K + k, 1);
            mul_binary_tile_init();
            mul<LIVE, ROWS>(0, 1, 0);
            resid_rne_init();
            rne<LIVE, ROWS>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        CircularBuffer(cb_out).push_back(K);
        CircularBuffer(cb_rsf).pop_front(1);
    }
    CircularBuffer(cb_gat).pop_front(reads * G);
    CircularBuffer(cb_mix).pop_front(reads * K);
    CircularBuffer(cb_nw).pop_front(reads * K);
    CircularBuffer(cb_one).pop_front(1);
    CircularBuffer(cb_s).pop_front(NS * SP * K);
    if constexpr (do_write) {
        CircularBuffer(cb_sn).pop_front(3 * K);
    }
    if constexpr (fold1) {
        CircularBuffer(cb_sn).pop_front(K);
    }
}
