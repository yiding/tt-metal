// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GR read stage 3a, low_rank_tiles low-rank column tiles per core: the gathered fp32 partials of the `devices` devices
// summed with the zero tile in device order (reduce_nc.cpp), RNE typecast to bf16 in the dest, staged bf16, then the
// bf16-dest silu of each tile (unary silu on a bf16 tensor) and, for the injection tile, the bf16-dest sigmoid times 2.
// CBs: 0 partials (fp32, low_rank_tiles x devices, device-minor), 1 zero (fp32, 1), 2 staged bf16 (low_rank_tiles),
// 16 low rank (bf16, low_rank_tiles), 17 injection (bf16, 1).  Compile-time args: 0 low_rank_tiles, 1 devices, 2 the
// local index of the injection tile (>= low_rank_tiles: none), 3 the low-rank cb, 4 the injection cb.
// GR_EXACT_FP32_SUM (defined off TP4): the device sum as fast_reduce_nc's fp32 path now does it (tt-metal #62664): the
// partials unpacked to the 32-bit dest (CB 0 UnpackToDest), the first copied, the rest added on the SFPU, so the sum is
// exact fp32 instead of the FPU's TF32 source registers; TP4 keeps the validated FPU sum with the zero tile.

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#ifdef GR_EXACT_FP32_SUM
#include "api/compute/eltwise_binary_sfpu.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#ifdef GR_LIVE_ROWS
#include "../../kernels/gr_live_rows.h"
#ifdef GR_EXACT_FP32_SUM
// The device sum and the fp32 -> bf16 typecast over rows [0, R) only (faces 0 and 1, VectorMode::R, the full-tile
// calls' exact template arguments: rows [0, R) bitwise those calls). The padding rows keep device 0's fp32 partial
// (packed to bf16 by the packer): zero wherever the partials' padding rows are zero (the hinted passes).
namespace gr_lowrank_rows {
template <uint32_t R>
ALWI void add(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    static_assert(R >= 1 && R <= 16, "row-limited SFPU covers faces 0 and 1 only");
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::ADD, gr_rows::iterations<R>, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        idst0,
        idst1,
        odst,
        ckernel::VectorMode::R)));
}

template <uint32_t R>
ALWI void typecast_fp32_bf16(uint32_t idst) {
    static_assert(R >= 1 && R <= 16, "row-limited SFPU covers faces 0 and 1 only");
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_typecast_fp32_to_fp16b,
        (APPROX, gr_rows::iterations<R>),
        idst,
        ckernel::VectorMode::R));
}
}  // namespace gr_lowrank_rows
#define GR_LOWRANK_ROWS 1
#endif
#endif

void kernel_main() {
    constexpr uint32_t low_rank_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t devices = get_compile_time_arg_val(1);
    constexpr uint32_t inject = get_compile_time_arg_val(2);
    constexpr uint32_t c_pg = 0;
    constexpr uint32_t c_zero = 1;
    constexpr uint32_t c_q = 2;
    constexpr uint32_t c_lr = get_compile_time_arg_val(3);
    constexpr uint32_t c_inj = get_compile_time_arg_val(4);
    constexpr uint32_t fp32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

    compute_kernel_hw_startup(c_pg, c_zero, c_q);
    DataflowBuffer pg(c_pg);
    DataflowBuffer zero(c_zero);
    DataflowBuffer staged(c_q);
    DataflowBuffer lr(c_lr);
    DataflowBuffer inj(c_inj);

    {
        zero.wait_front(1);
        pg.wait_front(low_rank_tiles * devices);
        for (uint32_t t = 0; t < low_rank_tiles; ++t) {
#ifdef GR_EXACT_FP32_SUM
            copy_init(c_pg);
            add_binary_tile_init();
            tile_regs_acquire();
            copy_tile(c_pg, t * devices, 0);
            for (uint32_t d = 1; d < devices; ++d) {
                copy_tile(c_pg, t * devices + d, 1);
#ifdef GR_LOWRANK_ROWS
                gr_lowrank_rows::add<GR_LIVE_ROWS>(0, 1, 0);
#else
                add_binary_tile(0, 1, 0);
#endif
            }
#else
            add_init(c_pg, c_zero, true);
            reconfig_data_format(c_pg, c_zero);
            tile_regs_acquire();
            for (uint32_t d = 0; d < devices; ++d) {
                add_tiles(c_pg, c_zero, t * devices + d, 0, 0);
            }
#endif
            typecast_tile_init<fp32, bf16>();
#ifdef GR_LOWRANK_ROWS
            gr_lowrank_rows::typecast_fp32_bf16<GR_LIVE_ROWS>(0);
#else
            typecast_tile<fp32, bf16>(0);
#endif
            tile_regs_commit();
            staged.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_q);
            pack_tile(0, c_q);
            tile_regs_release();
            staged.push_back(1);
        }
        pg.pop_front(low_rank_tiles * devices);
        zero.pop_front(1);
    }

    {
        staged.wait_front(low_rank_tiles);
        reconfig_data_format_srca(c_pg, c_q);
        copy_init(c_q);
        silu_tile_init();
        for (uint32_t t = 0; t < low_rank_tiles; ++t) {
            tile_regs_acquire();
            copy_tile(c_q, t, 0);
#ifdef GR_LIVE_ROWS
            gr_rows::silu<GR_LIVE_ROWS, false>(0);
#else
            silu_tile<false>(0);
#endif
            tile_regs_commit();
            lr.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_lr);
            pack_tile(0, c_lr);
            tile_regs_release();
            lr.push_back(1);
        }
        if constexpr (inject < low_rank_tiles) {
            tile_regs_acquire();
            copy_tile(c_q, inject, 0);
            sigmoid_tile_init<false>();
#ifdef GR_LIVE_ROWS
            gr_rows::sigmoid<GR_LIVE_ROWS, false>(0);
#else
            sigmoid_tile<VectorMode::RC, false, false>(0);
#endif
            binop_with_scalar_tile_init();
            mul_unary_tile<true>(0, 0x40000000u);
            tile_regs_commit();
            inj.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_inj);
            pack_tile(0, c_inj);
            tile_regs_release();
            inj.push_back(1);
        }
        staged.pop_front(low_rank_tiles);
    }
}
