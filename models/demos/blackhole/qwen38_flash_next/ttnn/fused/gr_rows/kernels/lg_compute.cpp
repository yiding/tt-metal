// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows lowrank_gate compute (P3). Per sub-block of m <= mb row tiles (see lg_reader.cpp):
// 1. per row: gr_read's low-rank stage (lowrank_compute.cpp, GR_EXACT_FP32_SUM): the devices' fp32 partials summed
//    exactly in the 32-bit dest in device order, RNE typecast to bf16, staged bf16; the SiLU of each staged tile
//    (packed bf16, the up matmul's activation row) and, for the injection tile, sigmoid x 2 (to the writer);
// 2. per column group g and branch b: the up matmul of every row over the k_tiles low-rank tiles in K order in the
//    32-bit dest (HiFi4), packed bf16 (the chain's up linear: one output subblock, no reload);
// 3. per (row, column) of the group: gr_slab.gate's sequence on the four branches' up and normalized tiles: sigmoid
//    (packed bf16), the SFPU product with the normalized tile (packed bf16), the branch sum with the zero tile (FPU,
//    packed bf16).
// CBs (named): cb_pg (fp32), cb_q, cb_lr, cb_w, cb_nws, cb_up, cb_zero, cb_gate, cb_gated, cb_inj, cb_out. Unpacked to
// the 32-bit dest as fp32: cb_pg, cb_nws, cb_up, cb_gate. Runtime args: 0 row tiles.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_pg = get_named_compile_time_arg_val("cb_pg");
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_nws = get_named_compile_time_arg_val("cb_nws");
    constexpr uint32_t cb_up = get_named_compile_time_arg_val("cb_up");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
    constexpr uint32_t cb_gated = get_named_compile_time_arg_val("cb_gated");
    constexpr uint32_t cb_inj = get_named_compile_time_arg_val("cb_inj");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t mb = get_named_compile_time_arg_val("mb");
    constexpr uint32_t devices = get_named_compile_time_arg_val("devices");
    constexpr uint32_t inject = get_named_compile_time_arg_val("inject");
    constexpr uint32_t groups = hidden_tiles / group;
    constexpr uint32_t fp32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    static_assert(group <= 4 && branches == 4 && k_tiles <= n_tiles && inject < n_tiles, "gr_rows P3 shape");

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_lr, cb_w, cb_up);
    DataflowBuffer pg(cb_pg);
    DataflowBuffer staged(cb_q);
    DataflowBuffer lr(cb_lr);
    DataflowBuffer w(cb_w);
    DataflowBuffer nws(cb_nws);
    DataflowBuffer up(cb_up);
    DataflowBuffer zero(cb_zero);
    DataflowBuffer gate(cb_gate);
    DataflowBuffer gated(cb_gated);
    DataflowBuffer inj(cb_inj);
    DataflowBuffer out(cb_out);

    zero.wait_front(1);
    for (uint32_t r0 = 0; r0 < rows; r0 += mb) {
        const uint32_t m = (rows - r0) < mb ? (rows - r0) : mb;

        // 1. the low-rank rows
        lr.reserve_back(mb * k_tiles);  // short sub-blocks pad to the full block (ring positions)
        for (uint32_t i = 0; i < m; ++i) {
            pg.wait_front(devices * n_tiles);
            for (uint32_t t = 0; t < n_tiles; ++t) {
                reconfig_data_format_srca(cb_pg);
                copy_init(cb_pg);
                add_binary_tile_init();
                tile_regs_acquire();
                copy_tile(cb_pg, t * devices, 0);
                for (uint32_t d = 1; d < devices; ++d) {
                    copy_tile(cb_pg, t * devices + d, 1);
                    add_binary_tile(0, 1, 0);
                }
                typecast_tile_init<fp32, bf16>();
                typecast_tile<fp32, bf16>(0);
                tile_regs_commit();
                staged.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_q);
                pack_tile(0, cb_q);
                tile_regs_release();
                staged.push_back(1);
            }
            pg.pop_front(devices * n_tiles);

            staged.wait_front(n_tiles);
            reconfig_data_format_srca(cb_q);
            copy_init(cb_q);
            silu_tile_init();
            for (uint32_t t = 0; t < k_tiles; ++t) {
                tile_regs_acquire();
                copy_tile(cb_q, t, 0);
                silu_tile<false>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_lr);
                pack_tile<true>(0, cb_lr, i * k_tiles + t);
                tile_regs_release();
            }
            tile_regs_acquire();
            copy_tile(cb_q, inject, 0);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false, false>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile<true>(0, 0x40000000u);
            tile_regs_commit();
            inj.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(cb_inj);
            pack_tile(0, cb_inj);
            tile_regs_release();
            inj.push_back(1);
            staged.pop_front(n_tiles);
        }
        lr.push_back(mb * k_tiles);
        lr.wait_front(mb * k_tiles);

        for (uint32_t g = 0; g < groups; ++g) {
            // 2. the up tiles of the group: CB tile (i * branches + b) * group + j
            up.reserve_back(mb * branches * group);
            for (uint32_t b = 0; b < branches; ++b) {
                w.wait_front(k_tiles * group);
                reconfig_data_format(cb_w, cb_lr);
                pack_reconfig_data_format(cb_up);
                matmul_block_init(cb_lr, cb_w, 0, group, 1, k_tiles);
                for (uint32_t i = 0; i < m; ++i) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < k_tiles; ++k) {
                        matmul_block(cb_lr, cb_w, i * k_tiles + k, k * group, 0, 0, group, 1, k_tiles);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < group; ++j) {
                        pack_tile<true>(j, cb_up, (i * branches + b) * group + j);
                    }
                    tile_regs_release();
                }
                w.pop_front(k_tiles * group);
            }
            up.push_back(mb * branches * group);

            // 3. gr_slab.gate per (row, column)
            up.wait_front(mb * branches * group);
            nws.wait_front(mb * branches * group);
            for (uint32_t i = 0; i < m; ++i) {
                for (uint32_t j = 0; j < group; ++j) {
                    reconfig_data_format_srca(cb_up);
                    copy_init(cb_up);
                    pack_reconfig_data_format(cb_gate);
                    sigmoid_tile_init<false>();
                    tile_regs_acquire();
                    for (uint32_t b = 0; b < branches; ++b) {
                        copy_tile(cb_up, (i * branches + b) * group + j, b);
                        sigmoid_tile<VectorMode::RC, false, false>(b);
                    }
                    tile_regs_commit();
                    gate.reserve_back(branches);
                    tile_regs_wait();
                    for (uint32_t b = 0; b < branches; ++b) {
                        pack_tile(b, cb_gate);
                    }
                    tile_regs_release();
                    gate.push_back(branches);

                    gate.wait_front(branches);
                    pack_reconfig_data_format(cb_gated);
                    mul_binary_tile_init();
                    for (uint32_t b = 0; b < branches; b += 2) {
                        gated.reserve_back(2);
                        tile_regs_acquire();
                        reconfig_data_format_srca(cb_nws);
                        copy_init(cb_nws);
                        copy_tile(cb_nws, (i * branches + b) * group + j, 0);
                        copy_tile(cb_nws, (i * branches + b + 1) * group + j, 2);
                        reconfig_data_format_srca(cb_gate);
                        copy_init(cb_gate);
                        copy_tile(cb_gate, b, 1);
                        mul_binary_tile<false>(0, 1, 0);
                        copy_tile(cb_gate, b + 1, 3);
                        mul_binary_tile<false>(2, 3, 2);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0, cb_gated);
                        pack_tile(2, cb_gated);
                        tile_regs_release();
                        gated.push_back(2);
                    }
                    gate.pop_front(branches);

                    gated.wait_front(branches);
                    add_init(cb_gated, cb_zero, true);
                    reconfig_data_format(cb_gated, cb_zero);
                    pack_reconfig_data_format(cb_out);
                    tile_regs_acquire();
                    for (uint32_t b = 0; b < branches; ++b) {
                        add_tiles(cb_gated, cb_zero, b, 0, 0);
                    }
                    tile_regs_commit();
                    out.reserve_back(1);
                    tile_regs_wait();
                    pack_tile(0, cb_out);
                    tile_regs_release();
                    out.push_back(1);
                    gated.pop_front(branches);
                }
            }
            up.pop_front(mb * branches * group);
            nws.pop_front(mb * branches * group);
        }
        lr.pop_front(mb * k_tiles);
    }
    zero.pop_front(1);
}
