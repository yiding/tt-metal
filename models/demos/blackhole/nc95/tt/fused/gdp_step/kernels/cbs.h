// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CB indices of the nc95 fused GDP step (tt/fused/gdp_step/__init__.py cb_table mirrors them). "copy" CBs are
// unpacked to DST as exact fp32 (copy_tile only); "hi" / "lo" are the TF32 split of an fp32 FPU operand (gdp_split.h).
#pragma once

#include <cstdint>

namespace gdp {
// reader -> compute
constexpr uint32_t cb_p = 0;        // bf16 [22]: projection q|k|v column tiles of the head (conv tap 3)
constexpr uint32_t cb_slot = 1;     // bf16 [66]: conv slots 0..2 per column tile (row t <- conv input t + j)
constexpr uint32_t cb_tap = 2;      // bf16 [88]: taps 0..3 per column tile (row 0)
constexpr uint32_t cb_z = 3;        // bf16 [2]: z
constexpr uint32_t cb_db = 4;       // bf16 [dbt]: decay | beta logits, every head
constexpr uint32_t cb_gc = 5;       // fp32 [2] copy: dt_bias, -A (full tiles, decay columns)
constexpr uint32_t cb_w = 6;        // fp32 [2]: o_norm weight (row 0; bf16-exact)
constexpr uint32_t cb_state = 7;    // fp32 [8] copy: S^T [dk 4 x dv 2 tiles] at entry
constexpr uint32_t cb_mask = 8;     // bf16 [rows]: one-hot row masks
constexpr uint32_t cb_one = 9;      // fp32 [1]: 1.0 everywhere (broadcast operand)
constexpr uint32_t cb_zero = 16;    // bf16 [1]: zero bytes (the padding-row source, reader-internal)
// reader -> writer
constexpr uint32_t cb_x3 = 10;      // bf16 [22]: [window rows 0..2 | new rows] per column tile
// compute internal
constexpr uint32_t cb_qc = 11;      // fp32 [4] copy: silu(conv) q
constexpr uint32_t cb_kc = 12;      // fp32 [12] copy: silu(conv) k_0..k_2
constexpr uint32_t cb_v = 13;       // fp32 [6] copy: silu(conv) v_0..v_2
constexpr uint32_t cb_sqh = 14;     // fp32 [1]: row statistic (column 0) hi
constexpr uint32_t cb_sql = 15;     // fp32 [1]: lo
constexpr uint32_t cb_rsf = 18;     // fp32 [1] copy: row statistic broadcast over the columns
constexpr uint32_t cb_qh = 19;      // fp32 [4]: l2-normed q rows hi
constexpr uint32_t cb_ql = 20;      // fp32 [4]: lo
constexpr uint32_t cb_kh = 21;      // fp32 [12]: l2-normed k rows hi
constexpr uint32_t cb_kl = 22;      // fp32 [12]: lo
constexpr uint32_t cb_kth = 23;     // fp32 [12]: k columns hi (transposes)
constexpr uint32_t cb_ktl = 24;     // fp32 [12]: lo
constexpr uint32_t cb_gall = 25;    // fp32 [1 + dbt] copy (diagnostics only): exp(g) (tile 0), sigmoid(db tile k) (tile 1 + k)
constexpr uint32_t cb_sa = 26;      // fp32 [8] copy: state ping
constexpr uint32_t cb_sb = 27;      // fp32 [8] copy: state pong
constexpr uint32_t cb_sh = 28;      // fp32 [8]: current state hi
constexpr uint32_t cb_sl = 29;      // fp32 [8]: current state lo
constexpr uint32_t cb_vread = 30;   // fp32 [2] copy: k S
constexpr uint32_t cb_dh = 31;      // fp32 [2]: delta hi
constexpr uint32_t cb_dl = 32;      // fp32 [2]: delta lo
constexpr uint32_t cb_oacc = 33;    // fp32 [4] copy: o rows
constexpr uint32_t cb_g = 34;       // fp32 [2] copy: o * silu(z)
constexpr uint32_t cb_wf = 35;      // fp32 [2] copy: o_norm broadcast over the rows
// compute -> writer
constexpr uint32_t cb_outs = 36;    // fp32 [16]: state after each row
constexpr uint32_t cb_out = 37;     // bf16 [2]: gated-norm output
// writer internal
constexpr uint32_t cb_wscr = 38;    // bf16 [22]: new window tiles
constexpr uint32_t cb_rx = 39;      // bf16 [dvl] (N13 lanes mode only): the other lanes' output rows (lane-0 cores)
// compute -> writer (N19 dv split only)
constexpr uint32_t cb_gx = 40;      // fp32 [dvl]: this core's g = o * silu(z) tile(s), handed to both cores' cb_g

constexpr uint32_t conv_tiles = 22, q_tiles = 4, k_tiles = 12, v_tiles = 6, head_tiles = 4, dv_tiles = 2;
constexpr uint32_t state_tiles = head_tiles * dv_tiles;  // 8: S^T (dk rows, dv columns), tile (kt, vt) at kt*2 + vt

// N19 dv split (compile-time arg 3 of every kernel, `dvs` 1 or 2): a head's dv tiles over dvs cores, core half d owns
// dv tiles d*dvl .. d*dvl+dvl-1. The delta rule is column-independent over dv (k S^T, delta and k^T delta per dv
// column, the dk sums inside one core in the B=1 order), so each half computes its columns bitwise; only the gated
// RMS norm needs both halves' g tiles (exchanged L1 to L1, summed in tile order 0, 1 on both cores).
template <uint32_t dvs>
struct Split {
    static_assert(dvs == 1 || dvs == 2, "dv split 1 or 2");
    static constexpr uint32_t dvl = dv_tiles / dvs;                     // dv tiles per core
    static constexpr uint32_t vl = 3 * dvl;                             // v tiles per core (householder-major)
    static constexpr uint32_t ct = q_tiles + k_tiles + vl;              // conv column tiles per core
    static constexpr uint32_t stl = head_tiles * dvl;                   // state tiles per core: (kt, jl) at kt*dvl + jl
    // global column tile of local conv tile g (q0, k0, v0: the head's first q / k / v tiles; d: the half)
    static constexpr uint32_t col(uint32_t g, uint32_t q0, uint32_t k0, uint32_t v0, uint32_t d) {
        return g < q_tiles ? q0 + g
                           : (g < q_tiles + k_tiles ? k0 + g - q_tiles
                                                    : v0 + ((g - q_tiles - k_tiles) / dvl) * dv_tiles + d * dvl +
                                                          (g - q_tiles - k_tiles) % dvl);
    }
    // global state tile (within the head) of local state tile t
    static constexpr uint32_t state_tile(uint32_t t, uint32_t d) { return (t / dvl) * dv_tiles + d * dvl + t % dvl; }
};
}  // namespace gdp
