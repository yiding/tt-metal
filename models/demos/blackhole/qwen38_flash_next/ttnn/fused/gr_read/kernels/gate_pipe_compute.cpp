// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GR read stage 3b, pipelined per branch (TP2: one hidden column tile per core, the whole K in one block): for each
// branch as its weight column arrives (slot i holds branch (i + rot) % branches, the reader's order), the low-rank row
// times the column in the 32-bit dest in K order, packed bf16; the bf16-dest sigmoid; the SFPU product with the
// branch's normalized tile, packed bf16.  Then the branches' products summed with the zero tile in branch order as
// reduce_nc.cpp does; packed bf16.  Every tile sees the LLK sequence of gate_compute.cpp (its matmul into dest b,
// sigmoid and product of tile b are per-tile operations: the dest index and the order across branches do not change a
// value), so the block is bitwise gate_compute.cpp's; only the overlap with the weight stream changes.
// CBs as gate_compute.cpp: 0 low rank (bf16, k_tiles), 1 weight (bf16, k_tiles per branch, K-minor, slot order),
// 2 normalized (bf16, branches, branch order), 3 zero (bf16, 1), 4 up (bf16), 5 gate (bf16), 6 gated (bf16, branches,
// slot order), 16 block (bf16, 1).  Compile-time args: 0 k_tiles, 1 branches, 2-9 the cbs (low rank, weight,
// normalized, zero, up, gate, gated, block), 10 the fp32 cb gate_compute.cpp starts the packer on (its spill cb; unused
// here), 11 w_k_tiles: the weight's K tiles per column (<= k_tiles: the low-rank row's tiles past them meet zero weight
// rows, skipped; see GATE_K_TILES).  Runtime args: 0 rot.

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#ifdef GR_LIVE_ROWS
#include "../../kernels/gr_live_rows.h"
#endif

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t branches = get_compile_time_arg_val(1);
    constexpr uint32_t c_lr = get_compile_time_arg_val(2);
    constexpr uint32_t c_w = get_compile_time_arg_val(3);
    constexpr uint32_t c_nws = get_compile_time_arg_val(4);
    constexpr uint32_t c_zero = get_compile_time_arg_val(5);
    constexpr uint32_t c_up = get_compile_time_arg_val(6);
    constexpr uint32_t c_gate = get_compile_time_arg_val(7);
    constexpr uint32_t c_gated = get_compile_time_arg_val(8);
    constexpr uint32_t c_out = get_compile_time_arg_val(9);
    constexpr uint32_t c_interm = get_compile_time_arg_val(10);
    constexpr uint32_t w_k_tiles = get_compile_time_arg_val(11);
    static_assert(w_k_tiles >= 1 && w_k_tiles <= k_tiles, "the weight's K tiles are a prefix of the low-rank row");
    const uint32_t rot = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(c_lr, c_w, c_interm);
    DataflowBuffer lr(c_lr);
    DataflowBuffer weight(c_w);
    DataflowBuffer nws(c_nws);
    DataflowBuffer zero(c_zero);
    DataflowBuffer up(c_up);
    DataflowBuffer gate(c_gate);
    DataflowBuffer gated(c_gated);
    DataflowBuffer out(c_out);

    // the up projection of slot i's branch: K in order into one fp32 dest tile, packed bf16
    auto project = [&]() {
        reconfig_data_format(c_w, c_lr);  // srcA = in1 (the weight), srcB = in0 (SrcOrder::Reverse)
        matmul_block_init(c_lr, c_w, 0, 1, 1, 1);
        weight.wait_front(w_k_tiles);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < w_k_tiles; ++kt) {
            matmul_block(c_lr, c_w, kt, kt, 0, 0, 1, 1, 1);
        }
        tile_regs_commit();
        up.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(c_up);
        pack_tile(0, c_up);
        tile_regs_release();
        up.push_back(1);
        weight.pop_front(w_k_tiles);
    };
    // its bf16-dest sigmoid
    auto gate_of = [&]() {
        up.wait_front(1);
        reconfig_data_format_srca(c_up);
        copy_init(c_up);
        pack_reconfig_data_format(c_gate);
        sigmoid_tile_init<false>();
        tile_regs_acquire();
        copy_tile(c_up, 0, 0);
#ifdef GR_LIVE_ROWS
        gr_rows::sigmoid<GR_LIVE_ROWS, false>(0);
#else
        sigmoid_tile<VectorMode::RC, false, false>(0);
#endif
        tile_regs_commit();
        gate.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, c_gate);
        tile_regs_release();
        gate.push_back(1);
        up.pop_front(1);
    };
    // times the branch's normalized tile
    auto product = [&](uint32_t i) {
        const uint32_t b = (i + rot) % branches;
        gate.wait_front(1);
        if (i == 0) {
            nws.wait_front(branches);
        }
        pack_reconfig_data_format(c_gated);
        mul_binary_tile_init();
        gated.reserve_back(1);
        tile_regs_acquire();
        reconfig_data_format_srca(c_nws);
        copy_init(c_nws);
        copy_tile(c_nws, b, 0);
        reconfig_data_format_srca(c_nws, c_gate);
        copy_init(c_gate);
        copy_tile(c_gate, 0, 1);
#ifdef GR_LIVE_ROWS
        gr_rows::mul<GR_LIVE_ROWS, false>(0, 1, 0);
#else
        mul_binary_tile<false>(0, 1, 0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_gated);
        tile_regs_release();
        gated.push_back(1);
        gate.pop_front(1);
    };

    lr.wait_front(k_tiles);
    for (uint32_t i = 0; i < branches; ++i) {
        project();
        gate_of();
        product(i);
    }
    nws.pop_front(branches);

    // the products summed with the zero tile in branch order (slot (b - rot) mod branches holds branch b)
    {
        zero.wait_front(1);
        gated.wait_front(branches);
        add_init(c_gated, c_zero, true);
        reconfig_data_format(c_gated, c_zero);
        pack_reconfig_data_format(c_out);
        tile_regs_acquire();
        for (uint32_t b = 0; b < branches; ++b) {
            add_tiles(c_gated, c_zero, (b + branches - rot) % branches, 0, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
        gated.pop_front(branches);
    }
    lr.pop_front(k_tiles);
    zero.pop_front(1);
}
