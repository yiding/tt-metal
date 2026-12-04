// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P1, one RMS chunk per core (gr_read's stats_compute.cpp): sum of squares of the chunk's width_tiles tiles
// as the fp32 statistics tile, the op sequence of rmsnorm_pre_allgather.cpp for a bf16 input under a 32-bit dest (the
// mixer's rms_norm_pre_all_gather(dtype=float32)): x*x on the FPU packed to a Float32 CB, then the AVG row reduce
// (Fast) against the fp32 1.0 scaler, the tiles in order on one core.
// CBs: 0 input (bf16, width_tiles), 1 scaler (fp32, 1), 2 x^2 (fp32, width_tiles), 16 stats (fp32, 1).
// Compile-time arg 0: width_tiles.

#include <cstdint>

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

void kernel_main() {
    constexpr uint32_t width_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t c_res = 0;
    constexpr uint32_t c_scaler = 1;
    constexpr uint32_t c_x2 = 2;
    constexpr uint32_t c_out = 16;

    compute_kernel_hw_startup(c_res, c_scaler, c_x2);
    DataflowBuffer res(c_res);
    DataflowBuffer x2(c_x2);
    DataflowBuffer scaler(c_scaler);

    reconfig_data_format(c_res, c_res);
    pack_reconfig_data_format(c_x2);
    mul_init(c_res, c_res);
    for (uint32_t wt = 0; wt < width_tiles; ++wt) {
        res.wait_front(wt + 1);
        x2.reserve_back(1);
        tile_regs_acquire();
        mul_tiles(c_res, c_res, wt, wt, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_x2);
        tile_regs_release();
        x2.push_back(1);
    }
    compute_kernel_lib::reduce<
        PoolType::AVG,
        ReduceDim::REDUCE_ROW,
        c_x2,
        c_scaler,
        c_out,
        compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ReduceFp32Mode::Fast>(compute_kernel_lib::ReduceInputBlockShape::row(width_tiles));
    res.pop_front(width_tiles);
    scaler.pop_front(1);
}
