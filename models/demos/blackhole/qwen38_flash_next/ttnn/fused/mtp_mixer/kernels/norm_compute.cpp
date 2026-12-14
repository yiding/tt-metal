// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 norm core: rmsnorm_post_allgather_metal2.cpp (FUSE_GAMMA, 32-bit dest, HiFi4) for one RMS group's
// `count` tiles: the AVG row reduce of the group's statistics tiles into var, var + eps, rsqrt, then per block of tiles
// x * rsqrt (column broadcast) packed fp32 and * gamma (row broadcast) packed bf16.  Each core's tiles are the post's
// tiles (the same per-tile ops; the statistics and so the reciprocal are the group's), so the results are bitwise.
// CBs: 0 x (bf16), 1 stats (fp32, stats_tiles), 2 scaler (bf16), 3 eps (bf16), 4 gamma (fp32), 5 var (fp32),
// 6 recip (fp32), 7 x_normed (fp32), 16 out (bf16).
// MTP_PK_ELTWISE (the packed rows form's hidden group, MT1): * gamma as an eltwise product with a packed gamma tile
// whose rows hold each branch's gamma row (row b * 8 + r = gamma_b); the FPU product of each row equals the row-broadcast
// product bitwise (checked on device: validation/mt1, 256 tiles x 4 branches, bf16 and fp32 packs).
// Compile-time args: 0 stats_tiles, 1 blk (the reader's batch; the last block may be shorter).  Runtime arg 0: count.

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

ALWI void ACQ() {
    tile_regs_acquire();
    tile_regs_wait();
}
ALWI void REL() {
    tile_regs_commit();
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t stats_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t blk = get_compile_time_arg_val(1);
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t c_x = 0, c_stats = 1, c_scaler = 2, c_eps = 3, c_gamma = 4, c_var = 5, c_recip = 6,
                       c_normed = 7, c_out = 16;

    compute_kernel_hw_startup(c_x, c_x, c_var);
    DataflowBuffer scaler(c_scaler);
    DataflowBuffer eps(c_eps);
    DataflowBuffer var(c_var);
    DataflowBuffer recip(c_recip);
    DataflowBuffer x(c_x);
    DataflowBuffer normed(c_normed);
    DataflowBuffer gamma(c_gamma);
    DataflowBuffer out(c_out);

    scaler.wait_front(1);
    eps.wait_front(1);

    compute_kernel_lib::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, c_stats, c_scaler, c_var>(
        compute_kernel_lib::ReduceInputBlockShape::row(stats_tiles));

    var.wait_front(1);
    recip.reserve_back(1);
    reconfig_data_format(c_var, c_eps);
    pack_reconfig_data_format(c_recip);
    add_init(c_var, c_eps);
    ACQ();
    add_tiles(c_var, c_eps, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    pack_tile(0, c_recip);
    REL();
    recip.push_back(1);
    var.pop_front(1);
    recip.wait_front(1);

    for (uint32_t done = 0; done < count; done += blk) {
        const uint32_t n = count - done < blk ? count - done : blk;
        // x * 1/sqrt(E[x^2] + eps)
        reconfig_data_format(c_x, c_recip);
        pack_reconfig_data_format(c_normed);
        mul_bcast_cols_init(c_x, c_recip);
        x.wait_front(n);
        normed.reserve_back(n);
        ACQ();
        for (uint32_t i = 0; i < n; ++i) {
            mul_tiles_bcast_cols(c_x, c_recip, i, 0, i);
            pack_tile(i, c_normed);
        }
        REL();
        normed.push_back(n);
        x.pop_front(n);
        // * gamma
        reconfig_data_format(c_normed, c_gamma);
        pack_reconfig_data_format(c_out);
#ifdef MTP_PK_ELTWISE
        binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(c_normed, c_gamma, false);
#else
        mul_bcast_rows_init(c_normed, c_gamma);
#endif
        normed.wait_front(n);
        gamma.wait_front(n);
        out.reserve_back(n);
        ACQ();
        for (uint32_t i = 0; i < n; ++i) {
#ifdef MTP_PK_ELTWISE
            mul_tiles(c_normed, c_gamma, i, i, i);
#else
            mul_tiles_bcast_rows(c_normed, c_gamma, i, i, i);
#endif
            pack_tile(i, c_out);
        }
        REL();
        out.push_back(n);
        normed.pop_front(n);
        gamma.pop_front(n);
    }
    recip.pop_front(1);
    eps.pop_front(1);
    scaler.pop_front(1);
}
