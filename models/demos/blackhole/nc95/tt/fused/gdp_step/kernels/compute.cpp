// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused GDP (gated delta product, 3 householders) step over `rows` tile rows, one value head per core. Adapted
// from q38fn gdn_rows_scan's compute (conv / l2 norm / k columns / gates / row recurrence / gated norm), with:
//   - 3 householders per row, the decay on the first only, o read after the third;
//   - state S^T [dk=128, dv=64] (4 x 2 fp32 tiles) carried row to row in L1;
//   - gate scalars read from the gate tiles (read_tile_value) and applied with the exact fp32 SFPU scalar multiply;
//   - every fp32 FPU operand split hi + lo (gdp_split.h): a matmul runs as hi*hi + lo*hi + hi*lo, so the recurrence
//     keeps ~fp32 accuracy (the composed chain is fp32 exact; plain TF32 operands cost ~1e-3 relative per step);
//   - element-wise products on the SFPU in fp32 (as the composed chain); the conv's bf16 products are exact on the FPU;
//   - the gated RMS norm of nc95 (norm after gating: o * silu(z), rms over dv, * o_norm), bf16 out (wo's input).
// Per row t:  S^T *= eg_t;  for i in 0..2:  vread = k_ti S^T;  delta = ((v_ti - vread) * M_t) * beta_ti;
//             S^T += k_ti^T delta;   o_t = (q_t S^T) * dk^-0.5, masked into the o rows.
// Compile-time args: 0 rows, 1 dbt (db tiles), 2 heads (H per card), 3 dvs (N19 dv split: this core computes dv
// tiles d*dvl.. of the head; the gated norm's row statistic over both halves' g tiles). Runtime args: 0 head, 1 d.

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
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#ifdef GDP_POISON_GALL
#include "api/compute/eltwise_unary/fill.h"
#endif
#include "../../kernels/gdp_rows.h"
#include "../../kernels/gdp_split.h"
#include "../../kernels/gdp_prologue_rows.h"  // N44
#include "cbs.h"
#include "../../kernels/gdp_qk_once.h"  // N47 probe (off unless GDP_QKW)
#include "../../kernels/gdp_zone.h"  // DP12 measurement zones (off by default)

using namespace ckernel;
using namespace gdp;

namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t dbt = get_compile_time_arg_val(1);
constexpr uint32_t heads = get_compile_time_arg_val(2);
constexpr uint32_t dvs = get_compile_time_arg_val(3);  // N19 dv split (cbs.h Split)
using SP = Split<dvs>;
constexpr uint32_t ct = SP::ct, dvl = SP::dvl, stl = SP::stl, vl = SP::vl;
constexpr uint32_t eps_l2_bits = 0x358637BD;    // 1e-6f (ops.l2norm)
constexpr uint32_t eps_rms_bits = 0x3727C5AC;   // 1e-5f (ops.rms)
constexpr uint32_t inv_dv_bits = 0x3C800000;    // 1/64
constexpr uint32_t qk_scale_bits = 0x3DB504F3;  // 128^-0.5
constexpr uint32_t one_bits = 0x3F800000, twenty_bits = 0x41A00000;
static_assert(rows >= 1 && rows <= 8, "verify rows of one tile");

constexpr uint32_t elem(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// N44 live rows: the prologue's SFPU work (gates, l2 norms) runs over rows [0, lr) only (gdp_rows.h; rows up to
// 4 * ceil(lr / 4) get the whole-tile arithmetic, so every valid row is bitwise the whole-tile result). Diagnostics
// (GDP_DEBUG) dump whole gate / k tiles, so they keep whole tiles.
#ifdef GDP_DEBUG
constexpr uint32_t lr = 32;
#else
constexpr uint32_t lr = rows;
#endif

// exp(-A softplus(a + dt_bias)) over db tile 0 (decay columns) -> cb_gall tile 0; sigmoid(db tile k) -> tile 1 + k.
// Readers: the recurrence reads cb_gall only at (row t < rows, column head) of tile 0 and (t, heads + 3 head + i,
// i < 3) of tiles 1 + k (read_tile_value), so only rows [0, lr) of tile 0 and of this head's one or two beta tiles
// are computed; the other gate tiles are left unwritten (GDP_POISON_GALL, a check build: NaN-filled).
ALWI void gates(uint32_t head) {
    CircularBuffer(cb_db).wait_front(dbt);
    CircularBuffer(cb_gc).wait_front(2);
    CircularBuffer(cb_gall).reserve_back(1 + dbt);
    pack_reconfig_data_format(cb_gall);
    tile_regs_acquire();
    copy_in(cb_db, 0, 0);
    copy_in(cb_gc, 0, 1);
    add_binary_tile_init();
    gdp_rows::add<lr>(0, 1, 0);
    softplus_tile_init();
    gdp_rows::softplus<lr>(0, one_bits, one_bits, twenty_bits);
    copy_in(cb_gc, 1, 1);
    mul_binary_tile_init();
    gdp_rows::mul<lr>(0, 1, 0);
    exp_tile_init<false>();
    gdp_rows::exp<lr>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_gall, 0);
    tile_regs_release();
#ifdef GDP_DEBUG
    const uint32_t k0 = 0, k1 = dbt - 1;
#else
    const uint32_t k0 = (heads + 3 * head) / 32, k1 = (heads + 3 * head + 2) / 32;
#endif
#ifdef GDP_POISON_GALL
    for (uint32_t k = 0; k < dbt; ++k) {
        if (k >= k0 && k <= k1) {
            continue;
        }
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, __builtin_nanf(""));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_gall, 1 + k);
        tile_regs_release();
    }
#endif
    for (uint32_t k = k0; k <= k1; ++k) {
        tile_regs_acquire();
        copy_in(cb_db, k, 0);
        sigmoid_tile_init<false>();
        gdp_rows::sigmoid<lr>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_gall, 1 + k);
        tile_regs_release();
    }
    CircularBuffer(cb_gall).push_back(1 + dbt);
    CircularBuffer(cb_db).pop_front(dbt);
    CircularBuffer(cb_gc).pop_front(2);
}

// silu(sum_j slot_j * tap_j + P * tap_3) per column tile (taps broadcast from row 0; bf16 x bf16 products are exact
// in the fp32 DST, accumulated in the composed chain's order)
ALWI void conv(uint32_t d) {
    for (uint32_t g = 0; g < ct; ++g) {
        CircularBuffer(cb_p).wait_front(g + 1);
        CircularBuffer(cb_slot).wait_front(3 * (g + 1));
        CircularBuffer(cb_tap).wait_front(4 * (g + 1));
        const uint32_t out = g < q_tiles ? cb_qc : (g < q_tiles + k_tiles ? cb_kc : cb_v);
        if (!gdp_qk::owns_tile(g, d)) {  // N47 probe: the other half's tile (slot pushed, never read)
            CircularBuffer(out).reserve_back(1);
            CircularBuffer(out).push_back(1);
            continue;
        }
        tile_regs_acquire();
        reconfig_data_format(cb_slot, cb_tap);
        mul_bcast_rows_init(cb_slot, cb_tap);
        for (uint32_t j = 0; j < 3; ++j) {
            mul_tiles_bcast_rows(cb_slot, cb_tap, 3 * g + j, 4 * g + j, 0);
        }
        reconfig_data_format(cb_p, cb_tap);
        mul_bcast_rows_init(cb_p, cb_tap);
        mul_tiles_bcast_rows(cb_p, cb_tap, g, 4 * g + 3, 0);
        silu_tile_init();
        gdp_rows::silu<rows>(0);
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(out).reserve_back(1);
        pack_reconfig_data_format(out);
        pack_tile(0, out);
        CircularBuffer(out).push_back(1);
        tile_regs_release();
    }
    CircularBuffer(cb_p).pop_front(ct);
    CircularBuffer(cb_slot).pop_front(3 * ct);
    CircularBuffer(cb_tap).pop_front(4 * ct);
}

// rsqrt(sum_row(x * x) * scale + eps) over `n` tiles of the copy CB src from `base`, broadcast over the columns ->
// cb_rsf. The squares and their sum stay on the SFPU in fp32 (an FPU matmul against an all-ones tile loses ~2^-12 of
// the row sum once the terms' exponents spread, and reduce_tile keeps ~14 bits: n5a_fpu_probe). The column-0 result
// is broadcast as hi + lo (two bcast_cols products accumulating keep ~20 bits). The element-wise SFPU steps run over
// rows [0, R) (N44: R = lr for the l2 norms, 32 = whole tiles for the gated norm); the row reduce is per row.
template <uint32_t R>
ALWI void row_stat(uint32_t src, uint32_t base, uint32_t n, bool scale, uint32_t eps_bits) {
    CircularBuffer(src).wait_front(base + n);
    CircularBuffer(cb_sqh).reserve_back(1);
    CircularBuffer(cb_sql).reserve_back(1);
    pack_reconfig_data_format(cb_sqh);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t d = t == 0 ? 0 : 1;
        copy_in(src, base + t, d);
        copy_tile(src, base + t, d + 1);
        mul_binary_tile_init();
        gdp_rows::mul<R>(d, d + 1, d);
        if (t > 0) {
            add_binary_tile_init();
            gdp_rows::add<R>(0, 1, 0);
        }
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    binop_with_scalar_tile_init();
    if (scale) {
        gdp_rows::binop_scalar<R, MUL_UNARY>(0, inv_dv_bits);
    }
    gdp_rows::binop_scalar<R, ADD_UNARY>(0, eps_bits);
    rsqrt_tile_init();
    gdp_rows::rsqrt<R>(0);
    gdp_split_tile_init();
    gdp_rows::split<R>(0, 1, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, cb_sqh);
    pack_tile(2, cb_sql);
    tile_regs_release();
    CircularBuffer(cb_sqh).push_back(1);
    CircularBuffer(cb_sql).push_back(1);

    CircularBuffer(cb_sqh).wait_front(1);
    CircularBuffer(cb_sql).wait_front(1);
    pack_reconfig_data_format(cb_rsf);
    tile_regs_acquire();
    reconfig_data_format(cb_one, cb_sqh);
    mul_bcast_cols_init(cb_one, cb_sqh);
    mul_tiles_bcast_cols(cb_one, cb_sqh, 0, 0, 0);
    mul_tiles_bcast_cols(cb_one, cb_sql, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_rsf).reserve_back(1);
    pack_tile(0, cb_rsf);
    CircularBuffer(cb_rsf).push_back(1);
    tile_regs_release();
    CircularBuffer(cb_sqh).pop_front(1);
    CircularBuffer(cb_sql).pop_front(1);
}

// out = x * rsqrt(sum(x * x) + 1e-6) for the head's 4 tiles of src from `base`, as hi / lo. N44: over rows
// [0, lr) only. The padding rows' hi / lo stay finite (hi: the row statistic's padding (2 x the last tile's column 0),
// lo: the released DST's zeros, as the matmuls' empty-DST accumulation relies on): q / k padding rows reach only
// padding rows of vread / o (vread's are not read: the row-limited sub keeps v there; o's are masked to 0) and, as k
// columns, the k^T delta contraction against delta's padding rows, which the one-hot mask makes exact zeros.
ALWI void l2_norm(uint32_t src, uint32_t base, uint32_t out_h, uint32_t out_l) {
    CircularBuffer(src).wait_front(base + head_tiles);
    row_stat<lr>(src, base, head_tiles, false, eps_l2_bits);
    CircularBuffer(cb_rsf).wait_front(1);
    CircularBuffer(out_h).reserve_back(head_tiles);
    CircularBuffer(out_l).reserve_back(head_tiles);
    pack_reconfig_data_format(out_h);
    for (uint32_t t = 0; t < head_tiles; ++t) {
        tile_regs_acquire();
        copy_in(src, base + t, 0);
        copy_in(cb_rsf, 0, 1);
        mul_binary_tile_init();
        gdp_rows::mul<lr>(0, 1, 0);
        gdp_split_tile_init();
        gdp_rows::split<lr>(0, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, out_h);
        pack_tile(2, out_l);
        tile_regs_release();
    }
    CircularBuffer(out_h).push_back(head_tiles);
    CircularBuffer(out_l).push_back(head_tiles);
    CircularBuffer(cb_rsf).pop_front(1);
}

// k columns: transposes of the k rows (column t = k_t); hi stays exact through the TF32 source, lo loses < 2^-21
ALWI void k_columns(uint32_t src, uint32_t out, uint32_t d) {
    CircularBuffer(src).wait_front(k_tiles);
    reconfig_data_format_srca(src);
    transpose_init(src);
    pack_reconfig_data_format(out);
    CircularBuffer(out).reserve_back(k_tiles);
    for (uint32_t i = 0; i < k_tiles; ++i) {
        tile_regs_acquire();
        transpose_tile(src, gdp_qk::kmap(i / head_tiles, d) * head_tiles + i % head_tiles, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
    }
    CircularBuffer(out).push_back(k_tiles);
}

// state pass: src (copy CB) [* scalar] -> out (copy CB, unless 0xFFFF) and its hi / lo split (cb_sh, cb_sl)
ALWI void state_pass(uint32_t src, bool scale, uint32_t scale_bits, uint32_t out, bool pop_src) {
    CircularBuffer(src).wait_front(stl);
    CircularBuffer(cb_sh).reserve_back(stl);
    CircularBuffer(cb_sl).reserve_back(stl);
    if (scale) {
        CircularBuffer(out).reserve_back(stl);
    }
    pack_reconfig_data_format(cb_sh);
    for (uint32_t t = 0; t < stl; ++t) {
        tile_regs_acquire();
        copy_in(src, t, 0);
        if (scale) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale_bits);
        }
        gdp_split_tile_init();
        gdp_split_tile(0, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        if (scale) {
            pack_tile(0, out);
        }
        pack_tile(1, cb_sh);
        pack_tile(2, cb_sl);
        tile_regs_release();
    }
    if (scale) {
        CircularBuffer(out).push_back(stl);
    }
    CircularBuffer(cb_sh).push_back(stl);
    CircularBuffer(cb_sl).push_back(stl);
    if (pop_src) {
        CircularBuffer(src).pop_front(stl);
    }
}

// DST j (j < dvl) += a b over the head's dk tiles: a = in0 rows from tile a0 (hi / lo), b = the state (hi / lo)
ALWI void row_times_state(uint32_t ah, uint32_t al, uint32_t a0) {
    const uint32_t pairs[3][2] = {{ah, cb_sh}, {al, cb_sh}, {ah, cb_sl}};
    for (uint32_t p = 0; p < 3; ++p) {
        reconfig_data_format<SrcOrder::Reverse>(pairs[p][0], pairs[p][1]);
        matmul_init(pairs[p][0], pairs[p][1]);
        for (uint32_t j = 0; j < dvl; ++j) {
            for (uint32_t kt = 0; kt < head_tiles; ++kt) {
                matmul_tiles(pairs[p][0], pairs[p][1], a0 + kt, kt * dvl + j, j);
            }
        }
    }
}

// householder i of row t: state (in_c exact, cb_sh / cb_sl split) -> out_c, then its split; cb_outs too if asked
ALWI void householder(uint32_t t, uint32_t i, uint32_t beta_bits, uint32_t in_c, uint32_t out_c, bool to_writer,
                      uint32_t ki) {  // ki: the k rows used (i; N47 probe "none": an owned k)
    // vread = k_ti S^T (row t valid)
    GZB("g-vread")
    CircularBuffer(cb_sh).wait_front(stl);
    CircularBuffer(cb_sl).wait_front(stl);
    pack_reconfig_data_format(cb_vread);
    tile_regs_acquire();
    row_times_state(cb_kh, cb_kl, ki * head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_vread).reserve_back(dvl);
    for (uint32_t j = 0; j < dvl; ++j) {
        pack_tile(j, cb_vread);
    }
    CircularBuffer(cb_vread).push_back(dvl);
    tile_regs_release();
    CircularBuffer(cb_sh).pop_front(stl);
    CircularBuffer(cb_sl).pop_front(stl);
    GZE

    // delta = ((v_ti - vread) * M_t) * beta_ti, split
    GZB("g-delta")
    CircularBuffer(cb_vread).wait_front(dvl);
    pack_reconfig_data_format(cb_dh);
    CircularBuffer(cb_dh).reserve_back(dvl);
    CircularBuffer(cb_dl).reserve_back(dvl);
    for (uint32_t j = 0; j < dvl; ++j) {
        tile_regs_acquire();
        copy_in(cb_v, i * dvl + j, 0);
        copy_in(cb_vread, j, 1);
        sub_binary_tile_init();
        gdp_rows::sub<rows>(0, 1, 0);
        copy_in(cb_mask, t, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, beta_bits);
        gdp_split_tile_init();
        gdp_split_tile(0, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, cb_dh);
        pack_tile(2, cb_dl);
        tile_regs_release();
    }
    CircularBuffer(cb_dh).push_back(dvl);
    CircularBuffer(cb_dl).push_back(dvl);
    CircularBuffer(cb_vread).pop_front(dvl);
    GZE

    // S^T += k_ti^T delta: the increment from an empty DST (kt_hi d_hi + kt_lo d_hi + kt_hi d_lo), then the exact
    // state added on the SFPU (an FPU matmul accumulating onto a copied DST value keeps only ~15 bits: n5a_fpu_probe)
    GZB("g-upd")
    CircularBuffer(cb_dh).wait_front(dvl);
    CircularBuffer(cb_dl).wait_front(dvl);
    CircularBuffer(in_c).wait_front(stl);
    CircularBuffer(out_c).reserve_back(stl);
    if (to_writer) {
        CircularBuffer(cb_outs).reserve_back(stl);
    }
    pack_reconfig_data_format(out_c);
    const uint32_t pairs[3][2] = {{cb_kth, cb_dh}, {cb_ktl, cb_dh}, {cb_kth, cb_dl}};
    for (uint32_t kt = 0; kt < head_tiles; ++kt) {
        tile_regs_acquire();
        for (uint32_t p = 0; p < 3; ++p) {
            reconfig_data_format<SrcOrder::Reverse>(pairs[p][0], pairs[p][1]);
            matmul_init(pairs[p][0], pairs[p][1]);
            for (uint32_t j = 0; j < dvl; ++j) {
                matmul_tiles(pairs[p][0], pairs[p][1], i * head_tiles + kt, j, j);
            }
        }
        reconfig_data_format_srca(in_c);
        copy_init(in_c);
        for (uint32_t j = 0; j < dvl; ++j) {
            copy_tile(in_c, kt * dvl + j, dvl + j);
        }
        add_binary_tile_init();
        for (uint32_t j = 0; j < dvl; ++j) {
            add_binary_tile(dvl + j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < dvl; ++j) {
            pack_tile(j, out_c);
        }
        if (to_writer) {
            for (uint32_t j = 0; j < dvl; ++j) {
                pack_tile(j, cb_outs);
            }
        }
        tile_regs_release();
    }
    CircularBuffer(out_c).push_back(stl);
    if (to_writer) {
        CircularBuffer(cb_outs).push_back(stl);
    }
    CircularBuffer(in_c).pop_front(stl);
    CircularBuffer(cb_dh).pop_front(dvl);
    CircularBuffer(cb_dl).pop_front(dvl);
    GZE
    GZONE("g-hsplit")
    state_pass(out_c, false, 0, out_c, false);
}

// o_t = (q S^T) * scale masked to row t, added into the o rows (cb_oacc)
ALWI void read_out(uint32_t t, uint32_t d) {
    GZONE("g-out")
    CircularBuffer(cb_sh).wait_front(stl);
    CircularBuffer(cb_sl).wait_front(stl);
    pack_reconfig_data_format(cb_oacc);
    tile_regs_acquire();
    if (gdp_qk::q_from_k(d)) {  // N47 probe "none": half 1 has no q rows; k_1's stand in
        row_times_state(cb_kh, cb_kl, head_tiles);
    } else {
        row_times_state(cb_qh, cb_ql, 0);
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < dvl; ++j) {
        mul_unary_tile(j, qk_scale_bits);
    }
    copy_in(cb_mask, t, 2);
    mul_binary_tile_init();
    for (uint32_t j = 0; j < dvl; ++j) {
        mul_binary_tile(j, 2, j);
    }
    if (t > 0) {
        CircularBuffer(cb_oacc).wait_front(dvl);
        copy_in(cb_oacc, 0, 2);
        for (uint32_t j = 1; j < dvl; ++j) {
            copy_tile(cb_oacc, j, 2 + j);
        }
        add_binary_tile_init();
        for (uint32_t j = 0; j < dvl; ++j) {
            gdp_rows::add<rows>(j, 2 + j, j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_oacc).reserve_back(dvl);
    for (uint32_t j = 0; j < dvl; ++j) {
        pack_tile(j, cb_oacc);
    }
    CircularBuffer(cb_oacc).push_back(dvl);
    tile_regs_release();
    if (t > 0) {
        CircularBuffer(cb_oacc).pop_front(dvl);
    }
    CircularBuffer(cb_sh).pop_front(stl);
    CircularBuffer(cb_sl).pop_front(stl);
}

// out = bf16((g * rsqrt(sum(g^2) / 64 + 1e-5)) * o_norm), g = o * silu(z)
ALWI void gated_norm(uint32_t d) {
    // dv split: this half's g tiles go to cb_gx; the writer hands them to both halves' cb_g (slots d*dvl..)
    constexpr uint32_t g_cb = dvs == 1 ? cb_g : cb_gx;
    GZB("g-gn-g")
    CircularBuffer(cb_oacc).wait_front(dvl);
    CircularBuffer(cb_z).wait_front(dvl);
    CircularBuffer(cb_w).wait_front(dvl);
    pack_reconfig_data_format(g_cb);
    CircularBuffer(g_cb).reserve_back(dvl);
    for (uint32_t j = 0; j < dvl; ++j) {
        tile_regs_acquire();
        copy_in(cb_z, j, 0);
        silu_tile_init();
        gdp_rows::silu<rows>(0);
        copy_in(cb_oacc, j, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, g_cb);
        tile_regs_release();
    }
    CircularBuffer(g_cb).push_back(dvl);
    CircularBuffer(cb_z).pop_front(dvl);
    CircularBuffer(cb_oacc).pop_front(dvl);

    // o_norm over every row (1.0 * w, exact)
    pack_reconfig_data_format(cb_wf);
    CircularBuffer(cb_wf).reserve_back(dvl);
    for (uint32_t j = 0; j < dvl; ++j) {
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_w);
        mul_bcast_rows_init(cb_one, cb_w);
        mul_tiles_bcast_rows(cb_one, cb_w, 0, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_wf);
        tile_regs_release();
    }
    CircularBuffer(cb_wf).push_back(dvl);
    CircularBuffer(cb_w).pop_front(dvl);
    GZE

    // both halves' g tiles in dv order (dv split: assembled by the writers), the row statistic over all of them
    GZB("g-gn-wait")  // the other dv half's g tiles (N19 hand-off)
    CircularBuffer(cb_g).wait_front(dv_tiles);
    GZE
    GZB("g-gn-stat")
    row_stat<32>(cb_g, 0, dv_tiles, true, eps_rms_bits);
    GZE
    GZONE("g-gn-out")

    CircularBuffer(cb_rsf).wait_front(1);
    CircularBuffer(cb_wf).wait_front(dvl);
    pack_reconfig_data_format(cb_out);
    CircularBuffer(cb_out).reserve_back(dvl);
    for (uint32_t j = 0; j < dvl; ++j) {
        tile_regs_acquire();
        copy_in(cb_g, d * dvl + j, 0);
        copy_in(cb_rsf, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_in(cb_wf, j, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    CircularBuffer(cb_out).push_back(dvl);
    CircularBuffer(cb_rsf).pop_front(1);
    CircularBuffer(cb_wf).pop_front(dvl);
    CircularBuffer(cb_g).pop_front(dv_tiles);
}
}  // namespace

void kernel_main() {
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t d = get_arg_val<uint32_t>(1);  // dv half
    GZONE("g-all")
    compute_kernel_hw_startup(cb_slot, cb_tap, cb_qc);
    CircularBuffer(cb_one).wait_front(1);

    GZB("g-gates") gates(head); GZE
    GZB("g-conv") conv(d); GZE
    GZB("g-l2")
    for (uint32_t n = 0; n < 4; ++n) {  // q, k_0..k_2
        const uint32_t oh = n == 0 ? cb_qh : cb_kh, ol = n == 0 ? cb_ql : cb_kl;
        if (!gdp_qk::on || gdp_qk::owns_norm(n, d)) {
            l2_norm(n == 0 ? cb_qc : cb_kc, n == 0 ? 0 : (n - 1) * head_tiles, oh, ol);
        } else {  // N47 probe: the other half's norm (its rows land there in "xfer"; unread in "none")
            CircularBuffer(oh).reserve_back(head_tiles);
            CircularBuffer(ol).reserve_back(head_tiles);
            CircularBuffer(oh).push_back(head_tiles);
            CircularBuffer(ol).push_back(head_tiles);
        }
    }
    GZE
    if constexpr (gdp_qk::mode == 2) {  // the other half's q / k rows have landed (writer token)
        CircularBuffer(gdp_qk::cb_qkx).wait_front(1);
        CircularBuffer(gdp_qk::cb_qkx).pop_front(1);
    }
    CircularBuffer(cb_qc).pop_front(q_tiles);
    CircularBuffer(cb_kc).pop_front(k_tiles);
    GZB("g-kcol")
    k_columns(cb_kh, cb_kth, d);
    k_columns(cb_kl, cb_ktl, d);
    GZE

    CircularBuffer(cb_gall).wait_front(1 + dbt);
    CircularBuffer(cb_mask).wait_front(rows);
    CircularBuffer(cb_v).wait_front(vl);
    CircularBuffer(cb_qh).wait_front(q_tiles);
    CircularBuffer(cb_ql).wait_front(q_tiles);
    CircularBuffer(cb_kl).wait_front(k_tiles);
    CircularBuffer(cb_kth).wait_front(k_tiles);
    CircularBuffer(cb_ktl).wait_front(k_tiles);

    for (uint32_t t = 0; t < rows; ++t) {
        const uint32_t eg_bits = read_tile_value(cb_gall, 0, elem(t, head));
        GZB("g-decay") state_pass(t == 0 ? cb_state : cb_sb, true, eg_bits, cb_sa, true); GZE
        for (uint32_t i = 0; i < 3; ++i) {
            const uint32_t c = heads + 3 * head + i;
            const uint32_t beta_bits = read_tile_value(cb_gall, 1 + c / 32, elem(t, c % 32));
            const bool even = (i % 2) == 0;
#ifdef GDP_DEBUG
            householder(t, i, beta_bits, even ? cb_sa : cb_sb, even ? cb_sb : cb_sa, false, i);
#else
            householder(t, i, beta_bits, even ? cb_sa : cb_sb, even ? cb_sb : cb_sa, i == 2, gdp_qk::kmap(i, d));
#endif
        }
        read_out(t, d);
    }
    CircularBuffer(cb_sb).wait_front(stl);
    CircularBuffer(cb_sb).pop_front(stl);
#ifdef GDP_DEBUG
    static_assert(dvs == 1, "GDP_DEBUG diagnostics: no dv split");
    // diagnostics (rows 1): S <- [k_0 (hi + lo) 4 tiles | v_0 2 tiles | gall tiles 0, 1]
    CircularBuffer(cb_kh).wait_front(k_tiles);
    pack_reconfig_data_format(cb_outs);
    CircularBuffer(cb_outs).reserve_back(state_tiles);
    for (uint32_t t = 0; t < state_tiles; ++t) {
        tile_regs_acquire();
        if (t < 4) {
            copy_in(cb_kh, t, 0);
            copy_in(cb_kl, t, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        } else if (t < 6) {
            copy_in(cb_v, t - 4, 0);
        } else {
            copy_in(cb_gall, t - 6, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_outs);
        tile_regs_release();
    }
    CircularBuffer(cb_outs).push_back(state_tiles);
#endif

    GZB("g-gnorm") gated_norm(d); GZE

    CircularBuffer(cb_gall).pop_front(1 + dbt);
    CircularBuffer(cb_mask).pop_front(rows);
    CircularBuffer(cb_v).pop_front(vl);
    CircularBuffer(cb_qh).pop_front(q_tiles);
    CircularBuffer(cb_ql).pop_front(q_tiles);
    CircularBuffer(cb_kh).pop_front(k_tiles);
    CircularBuffer(cb_kl).pop_front(k_tiles);
    CircularBuffer(cb_kth).pop_front(k_tiles);
    CircularBuffer(cb_ktl).pop_front(k_tiles);
    CircularBuffer(cb_one).pop_front(1);
}
