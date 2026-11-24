// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_slab gate compute: fused/ple's gate_compute.cpp (the decode body's proof of bitwise equality with the chain's
// `_gate` after its all_gathers) once per unit (one branch-major tile row of the slab, see gate_reader.cpp), the same
// LLK calls in the same order on the same CBs. The value tile is the token rows' value projection (the chain's
// repeat over the branches); the scale tile and the reduce scaler stay resident for the core's run and are popped
// once at the end. Named compile-time args: global_tiles, local_tiles. Runtime args: 0 units.
//
// One stage differs from the decode body: the in-tile row sum. The chain's ttnn.sum (the SFPU Accurate fp32 row
// reduce, ckernel_sfpu_reduce.h perform_reduce_row_face_pair) sums a row's 32 column partials in an order that depends
// on the row's 4-row group within its face (A rows 0-3, B 4-7, C 8-11, D 12-15: the merged butterfly). The chain's
// token-major tiles hold branch b of a token at row b, always group A; a branch-major slab tile holds 32 tokens in all
// four groups, so its B / C / D rows rounded differently (W33: 13 of 10.5M elements, one ulp). ple_row_sum_a_order
// sums every row in group A's order: after the cross-tile fold, per lane column j (columns 2j, 2j+1 of the left
// face, 16+2j, 17+2j of the right) V_j = x[2j] + (x[2j+1] + (x[16+2j] + x[17+2j])) (the recorded tree-add), then
// ((V0 + V7) + (V6 + V5)) + ((V4 + V3) + (V2 + V1)) (A's merge by 1, by 2, fold by 4), into column 0 of the row.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/reduce.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// The SFPU row sum of one fp32 tile in dest, every row in group A's order (see the header). ADDR_MOD_7 and the
// load / store mode as the library's row reduce (sfpu_reduce_init<SUM, Float32> runs first).
inline void ple_row_sum_a_order() {
    constexpr InstrModLoadStore mode = GetSfpLoadStoreInstrMod<DataFormat::Float32, DST_ACCUM_MODE>();
#pragma GCC unroll 1
    for (std::uint32_t face_pair = 0; face_pair < 2; ++face_pair) {
#pragma GCC unroll 1
        for (std::uint32_t group = 0; group < 4; ++group) {
            const std::uint32_t addr = face_pair * 2 * ROWS_PER_FACE + group * ROWS_PER_LOAD;
            TT_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_7, addr);
            TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_7, addr + ROW_ODD_COLUMNS);
            TT_SFPLOAD(p_sfpu::LREG2, mode, ADDR_MOD_7, addr + ROWS_PER_FACE);
            TT_SFPLOAD(p_sfpu::LREG3, mode, ADDR_MOD_7, addr + ROWS_PER_FACE + ROW_ODD_COLUMNS);
            // the vertical tree-add (the recorded replay [0, 6) for A)
            TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
            TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG1, 0);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPNOP;  // an SFPSHFT2 reading an SFPADD result on the next cycle is not stalled
            // W = V + ror1(V): W0 = V0 + V7, W2 = V2 + V1, W4 = V4 + V3, W6 = V6 + V5
            TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPNOP;
            // X = W + ror2(W): X0 = W0 + W6, X4 = W4 + W2
            TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPNOP;
            // Y = X + ror4(X): Y0 = X0 + X4
            TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPNOP;
            TT_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_7, addr);  // column 0 of each row: its sum
        }
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t global_tiles = get_named_compile_time_arg_val("global_tiles");
    constexpr uint32_t local_tiles = get_named_compile_time_arg_val("local_tiles");
    constexpr uint32_t debug = 0;
    const uint32_t units = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_key = 0, cb_query = 1, cb_products = 2, cb_scaler = 3, cb_sum = 4, cb_scale = 5, cb_gate = 6,
                       cb_coefficient = 7, cb_broadcast = 8, cb_value = 9, cb_out = 16, cb_debug_sum = 17,
                       cb_debug_coefficient = 18;
    constexpr uint32_t clamp_min_bits = 0x358637bdu;  // 1e-6f
    constexpr uint32_t clamp_max_bits = 0x7f7fffffu;  // FLT_MAX
    compute_kernel_hw_startup(cb_key, cb_query, cb_products);
    DataflowBuffer key(cb_key), query(cb_query), products(cb_products), scaler(cb_scaler), sum(cb_sum), scale(cb_scale),
        gate(cb_gate), coefficient(cb_coefficient), broadcast(cb_broadcast), value(cb_value), out(cb_out);

    scaler.wait_front(1);  // the reduce scaler (prepared by the reader; the in-tile sum does not read it)
    for (uint32_t u = 0; u < units; ++u) {
        {
            // 1. products: fp32(key) * fp32(query), packed fp32
            key.wait_front(global_tiles);
            query.wait_front(global_tiles);
            reconfig_data_format(cb_key, cb_query);
            pack_reconfig_data_format(cb_products);
            copy_init(cb_key);
            mul_binary_tile_init();
            for (uint32_t t = 0; t < global_tiles; ++t) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_query, cb_key);
                copy_init(cb_key);
                copy_tile(cb_key, t, 0);
                reconfig_data_format_srca(cb_key, cb_query);
                copy_init(cb_query);
                copy_tile(cb_query, t, 1);
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                products.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_products);
                tile_regs_release();
                products.push_back(1);
            }
            key.pop_front(global_tiles);
            query.pop_front(global_tiles);
        }

        {
            // 2. the chain's ttnn.sum over W: the library's Accurate fp32 REDUCE_ROW (copy tile 0, fold tiles 1.. with
            // the SFPU add), its in-tile row sum in group A's order for every row (ple_row_sum_a_order)
            products.wait_front(global_tiles);
            reconfig_data_format_srca(cb_products);
            pack_reconfig_data_format(cb_sum);
            copy_init(cb_products);
            tile_regs_acquire();
            add_binary_tile_init();
            copy_tile(cb_products, 0, 0);
            for (uint32_t t = 1; t < global_tiles; ++t) {
                copy_tile(cb_products, t, 1);
                add_binary_tile(0, 1, 0);
            }
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                DST_SYNC_MODE, DST_ACCUM_MODE, ple_row_sum_a_order, 0, VectorMode::RC_custom));
            tile_regs_commit();
            sum.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_sum);
            tile_regs_release();
            sum.push_back(1);
            products.pop_front(global_tiles);
        }

        {
            // 3. the scalar chain on the sum tile: gate = sum * scale; |gate|, clamp, sqrt; sign(gate); product; sigmoid
            sum.wait_front(1);
            scale.wait_front(1);
            reconfig_data_format(cb_sum, cb_scale);
            pack_reconfig_data_format(cb_gate);
            tile_regs_acquire();
            copy_init(cb_sum);
            copy_tile(cb_sum, 0, 0);
            reconfig_data_format_srca(cb_sum, cb_scale);
            copy_init(cb_scale);
            copy_tile(cb_scale, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // gate (fp32)
            tile_regs_commit();
            gate.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_gate);
            if constexpr (debug) {
                DataflowBuffer debug_sum(cb_debug_sum);
                debug_sum.reserve_back(1);
                pack_reconfig_data_format(cb_debug_sum);
                pack_tile(0, cb_debug_sum);
                debug_sum.push_back(1);
                pack_reconfig_data_format(cb_gate);
            }
            tile_regs_release();
            gate.push_back(1);
            sum.pop_front(1);

            gate.wait_front(1);
            reconfig_data_format_srca(cb_scale, cb_gate);
            pack_reconfig_data_format(cb_coefficient);
            tile_regs_acquire();
            copy_init(cb_gate);
            copy_tile(cb_gate, 0, 0);  // magnitude chain on dst 0
            abs_tile_init();
            abs_tile(0);
            clamp_tile_init();
            clamp_tile(0, clamp_min_bits, clamp_max_bits);
            sqrt_tile_init();
            sqrt_tile<false>(0);
            copy_tile(cb_gate, 0, 1);  // direction on dst 1
            sign_tile_init();
            sign_tile(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // transformed
            sigmoid_tile_init<0u>();
            sigmoid_tile<VectorMode::RC, 0u>(0);  // coefficient
            tile_regs_commit();
            coefficient.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_coefficient);
            if constexpr (debug) {
                DataflowBuffer debug_coefficient(cb_debug_coefficient);
                debug_coefficient.reserve_back(1);
                pack_reconfig_data_format(cb_debug_coefficient);
                pack_tile(0, cb_debug_coefficient);
                debug_coefficient.push_back(1);
                pack_reconfig_data_format(cb_coefficient);
            }
            tile_regs_release();
            coefficient.push_back(1);
            gate.pop_front(1);
        }

        {
            // 4. gated = value branches * coefficient (column broadcast), bf16 out: binary_ng's SFPU col-bcast kernel
            coefficient.wait_front(1);
            reconfig_data_format_srca(cb_gate, cb_coefficient);
            pack_reconfig_data_format(cb_broadcast);
            unary_bcast_init<BroadcastType::COL>(cb_coefficient);
            tile_regs_acquire();
            unary_bcast<BroadcastType::COL>(cb_coefficient, 0, 0);
            tile_regs_commit();
            broadcast.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_broadcast);
            tile_regs_release();
            broadcast.push_back(1);
            coefficient.pop_front(1);

            broadcast.wait_front(1);
            value.wait_front(local_tiles);
            pack_reconfig_data_format(cb_out);
            for (uint32_t t = 0; t < local_tiles; ++t) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_broadcast, cb_value);
                copy_init(cb_value);
                copy_tile(cb_value, t, 0);
                reconfig_data_format_srca(cb_value, cb_broadcast);
                copy_init(cb_broadcast);
                copy_tile(cb_broadcast, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                out.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
            }
            value.pop_front(local_tiles);
            broadcast.pop_front(1);
        }
    }
    scaler.pop_front(1);
    scale.pop_front(1);
}
