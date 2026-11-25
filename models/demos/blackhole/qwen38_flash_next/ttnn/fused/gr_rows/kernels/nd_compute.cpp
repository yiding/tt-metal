// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows norm_down compute (P2). Per sub-block of m <= mb row tiles (see nd_reader.cpp):
// 1. per (row, branch): gr_slab.norm's reciprocal (the gathered stats reduced against the 1/H scaler, + eps, rsqrt,
//    fp32), kept for the sub-block (cb_recip, m * branches tiles);
// 2. per K block kb (k_block tiles of branch b): each row's residual tiles normalized as gr_slab.norm does
//    (x * rsqrt packed bf16 in blocks of `nblock`, then the SFPU product with the fp32 gamma/4, packed bf16) into
//    cb_in0 (the matmul's activation block) and cb_nrm (the normalized rows, to the writer);
// 3. the down + injection matmul of the block: per row and N subblock (sub_w tiles), the fp32 partial of the previous
//    K blocks reloaded exactly (cb_acc unpacked to the 32-bit dest), k_block matmul_block steps in K order, packed fp32
//    to cb_acc (or, at the last K block, to cb_out): the 2D-multicast matmul's accumulation (fp32 dest, HiFi4, K
//    ascending; its exact reloads make the K blocking immaterial).
// CBs (named): cb_res, cb_stats, cb_scaler, cb_eps, cb_gamma (fp32), cb_var, cb_recip (fp32), cb_unit, cb_in0, cb_nrm,
// cb_w, cb_acc (fp32), cb_out (fp32). Unpacked to the 32-bit dest as fp32: cb_gamma, cb_unit, cb_acc.
// Runtime args: 0 row tiles.

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compile_time_args.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/layernorm.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_stats = get_named_compile_time_arg_val("cb_stats");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("cb_gamma");
    constexpr uint32_t cb_var = get_named_compile_time_arg_val("cb_var");
    constexpr uint32_t cb_recip = get_named_compile_time_arg_val("cb_recip");
    constexpr uint32_t cb_unit = get_named_compile_time_arg_val("cb_unit");
    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t cb_nrm = get_named_compile_time_arg_val("cb_nrm");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_acc = get_named_compile_time_arg_val("cb_acc");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t stats_tiles = get_named_compile_time_arg_val("stats_tiles");
    constexpr uint32_t k_block = get_named_compile_time_arg_val("k_block");
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t mb = get_named_compile_time_arg_val("mb");
    constexpr uint32_t sub_blocks = get_named_compile_time_arg_val("sub_blocks");
    constexpr uint32_t nblock = get_named_compile_time_arg_val("nblock");
    constexpr uint32_t sub_w = get_named_compile_time_arg_val("sub_w");
    constexpr uint32_t blocks_per_branch = hidden_tiles / k_block;
    constexpr uint32_t k_blocks = branches * blocks_per_branch;
    static_assert(nblock % 2 == 0 && k_block % nblock == 0, "pairs of tiles in normalize blocks dividing the K block");
    static_assert(n_tiles % sub_w == 0 && sub_w <= 4, "N subblocks of at most four fp32 dest tiles");

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w, cb_acc);
    DataflowBuffer res(cb_res);
    DataflowBuffer scaler(cb_scaler);
    DataflowBuffer eps(cb_eps);
    DataflowBuffer gamma(cb_gamma);
    DataflowBuffer var(cb_var);
    DataflowBuffer recip(cb_recip);
    DataflowBuffer unit(cb_unit);
    DataflowBuffer in0(cb_in0);
    DataflowBuffer nrm(cb_nrm);
    DataflowBuffer w(cb_w);
    DataflowBuffer acc(cb_acc);
    DataflowBuffer out(cb_out);

    scaler.wait_front(1);
    eps.wait_front(1);
    for (uint32_t s = 0; s < sub_blocks; ++s) {
        const uint32_t m = s * mb >= rows ? 0 : (rows - s * mb < mb ? rows - s * mb : mb);

        // 1. reciprocals, (row, branch) order
        for (uint32_t i = 0; i < m * branches; ++i) {
            compute_kernel_lib::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, cb_stats, cb_scaler, cb_var>(
                compute_kernel_lib::ReduceInputBlockShape::row(stats_tiles));
            var.wait_front(1);
            recip.reserve_back(1);
            reconfig_data_format(cb_var, cb_eps);
            pack_reconfig_data_format(cb_recip);
            add_init(cb_var, cb_eps);
            tile_regs_acquire();
            tile_regs_wait();
            add_tiles(cb_var, cb_eps, 0, 0, 0);
            rsqrt_tile_init();
            rsqrt_tile(0);
            pack_tile(0, cb_recip);
            tile_regs_commit();
            tile_regs_release();
            recip.push_back(1);
            var.pop_front(1);
        }
        // a short sub-block pads its pushes to the full block: every ring position stays a multiple of the block
        recip.reserve_back((mb - m) * branches);
        recip.push_back((mb - m) * branches);
        recip.wait_front(mb * branches);

        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            const uint32_t b = kb / blocks_per_branch;
            // 2. normalize the K block of every row
            gamma.wait_front(k_block);
            in0.reserve_back(mb * k_block);
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t ri = i * branches + b;
                for (uint32_t wt = 0; wt < k_block; wt += nblock) {
                    reconfig_data_format(cb_res, cb_recip);
                    pack_reconfig_data_format(cb_unit);
                    mul_bcast_cols_init(cb_res, cb_recip);
                    res.wait_front(nblock);
                    unit.reserve_back(nblock);
                    tile_regs_acquire();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < nblock; ++t) {
                        mul_tiles_bcast_cols(cb_res, cb_recip, t, ri, t);
                        pack_tile(t, cb_unit);
                    }
                    tile_regs_commit();
                    tile_regs_release();
                    unit.push_back(nblock);
                    res.pop_front(nblock);

                    unit.wait_front(nblock);
                    mul_binary_tile_init();
                    for (uint32_t t = 0; t < nblock; t += 2) {
                        nrm.reserve_back(2);
                        tile_regs_acquire();
                        reconfig_data_format_srca(cb_unit);
                        copy_init(cb_unit);
                        copy_tile(cb_unit, t, 0);
                        copy_tile(cb_unit, t + 1, 2);
                        reconfig_data_format_srca(cb_gamma);
                        copy_init(cb_gamma);
                        copy_tile(cb_gamma, wt + t, 1);
                        mul_binary_tile<true>(0, 1, 0);
                        copy_tile(cb_gamma, wt + t + 1, 3);
                        mul_binary_tile<true>(2, 3, 2);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_data_format(cb_nrm);
                        pack_tile(0, cb_nrm);
                        pack_tile(2, cb_nrm);
                        pack_reconfig_data_format(cb_in0);
                        pack_tile<true>(0, cb_in0, i * k_block + wt + t);
                        pack_tile<true>(2, cb_in0, i * k_block + wt + t + 1);
                        tile_regs_release();
                        nrm.push_back(2);
                    }
                    unit.pop_front(nblock);
                }
            }
            in0.push_back(mb * k_block);
            gamma.pop_front(k_block);
            res.wait_front((mb - m) * k_block);  // the residual push's padding rows
            res.pop_front((mb - m) * k_block);

            // 3. the matmul of the K block
            const bool reload = kb > 0;
            const bool last = kb == k_blocks - 1;
            in0.wait_front(mb * k_block);
            w.wait_front(k_block * n_tiles);
            reconfig_data_format(cb_w, cb_in0);
            matmul_block_init(cb_in0, cb_w, 0, sub_w, 1, k_block);
            for (uint32_t i = 0; i < m; ++i) {
                for (uint32_t n0 = 0; n0 < n_tiles; n0 += sub_w) {
                    tile_regs_acquire();
                    if (reload) {
                        reconfig_data_format_srca(cb_w, cb_acc);
                        copy_init(cb_acc);
                        acc.wait_front(sub_w);
                        copy_block(cb_acc, 0, 0, sub_w);
                        acc.pop_front(sub_w);
                        reconfig_data_format_srca(cb_acc, cb_w);
                        matmul_block_init(cb_in0, cb_w, 0, sub_w, 1, k_block);
                    }
                    for (uint32_t k = 0; k < k_block; ++k) {
                        matmul_block(cb_in0, cb_w, i * k_block + k, k * n_tiles + n0, 0, 0, sub_w, 1, k_block);
                    }
                    tile_regs_commit();
                    if (last) {
                        out.reserve_back(sub_w);
                        tile_regs_wait();
                        pack_reconfig_data_format(cb_out);
                        pack_block(0, cb_out, sub_w);
                        tile_regs_release();
                        out.push_back(sub_w);
                    } else {
                        acc.reserve_back(sub_w);
                        tile_regs_wait();
                        pack_reconfig_data_format(cb_acc);
                        pack_block(0, cb_acc, sub_w);
                        tile_regs_release();
                        acc.push_back(sub_w);
                    }
                }
            }
            in0.pop_front(mb * k_block);
            w.pop_front(k_block * n_tiles);
        }
        recip.pop_front(mb * branches);
    }
    scaler.pop_front(1);
    eps.pop_front(1);
}
