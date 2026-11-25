// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows write_stats compute (P1), per unit (row tile) and branch: gr_write's tile arithmetic on each of the branch's
// hidden_tiles tiles (update = bf16(block x coefficient column) on the SFPU with RNE, new = residual + update on the
// FPU, packed bf16), the new tile packed twice (to the writer and to cb_new), then rmsnorm_pre_allgather's statistics
// on the bf16 new tiles: x * x on the FPU packed fp32, the row reduce of the branch's hidden_tiles squares against the
// 1.0 scaler (PoolType::AVG, Fast), one bf16 rounding by the packer. Compiled with a 32-bit dest (the statistics'
// precision); the write's SFPU product rounds to bf16 itself (mul_binary_tile<false>), as in a 16-bit dest.
// CBs (named): cb_block (hidden_tiles), cb_res, cb_coef, cb_scaler (fp32), cb_upd, cb_new, cb_x2 (fp32,
// hidden_tiles), cb_out, cb_stats. Runtime args: 0 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

using namespace ckernel;

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_upd = get_named_compile_time_arg_val("cb_upd");
    constexpr uint32_t cb_new = get_named_compile_time_arg_val("cb_new");
    constexpr uint32_t cb_x2 = get_named_compile_time_arg_val("cb_x2");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_stats = get_named_compile_time_arg_val("cb_stats");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");

    compute_kernel_hw_startup(cb_block, cb_coef, cb_out);
    DataflowBuffer block(cb_block);
    DataflowBuffer res(cb_res);
    DataflowBuffer coef(cb_coef);
    DataflowBuffer scaler(cb_scaler);
    DataflowBuffer upd(cb_upd);
    DataflowBuffer nw(cb_new);
    DataflowBuffer x2(cb_x2);
    DataflowBuffer out(cb_out);

    scaler.wait_front(1);
    for (uint32_t u = 0; u < units; ++u) {
        block.wait_front(hidden_tiles);
        for (uint32_t b = 0; b < branches; ++b) {
            coef.wait_front(1);
            for (uint32_t c = 0; c < hidden_tiles; ++c) {
                // update = bf16(block * coefficient): gr_write's SFPU product
                upd.reserve_back(1);
                reconfig_data_format(cb_block, cb_coef);  // both sources: the row reduce left them fp32
                pack_reconfig_data_format(cb_upd);
                mul_binary_tile_init();
                tile_regs_acquire();
                copy_init(cb_block);
                copy_tile(cb_block, c, 0);
                reconfig_data_format_srca(cb_coef);
                unary_bcast_init<BroadcastType::COL>(cb_coef);
                unary_bcast<BroadcastType::COL>(cb_coef, 0, 1);
                mul_binary_tile<false>(0, 1, 0);  // RNE to bf16 in the SFPU, as in gr_write's 16-bit dest
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_upd);
                tile_regs_release();
                upd.push_back(1);

                // new = residual + update (FPU), packed to the writer and to cb_new
                res.wait_front(1);
                upd.wait_front(1);
                out.reserve_back(1);
                nw.reserve_back(1);
                reconfig_data_format(cb_res, cb_upd);
                binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_res, cb_upd);
                tile_regs_acquire();
                add_tiles(cb_res, cb_upd, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                pack_reconfig_data_format(cb_new);
                pack_tile(0, cb_new);
                tile_regs_release();
                out.push_back(1);
                nw.push_back(1);
                res.pop_front(1);
                upd.pop_front(1);

                // x * x (FPU) packed fp32
                nw.wait_front(1);
                x2.reserve_back(1);
                reconfig_data_format(cb_new, cb_new);
                pack_reconfig_data_format(cb_x2);
                mul_init(cb_new, cb_new);
                tile_regs_acquire();
                mul_tiles(cb_new, cb_new, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_x2);
                tile_regs_release();
                x2.push_back(1);
                nw.pop_front(1);
            }
            coef.pop_front(1);
            compute_kernel_lib::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_x2,
                cb_scaler,
                cb_stats,
                compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
                compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Fast>(compute_kernel_lib::ReduceInputBlockShape::row(hidden_tiles));
        }
        block.pop_front(hidden_tiles);
    }
    scaler.pop_front(1);
}
