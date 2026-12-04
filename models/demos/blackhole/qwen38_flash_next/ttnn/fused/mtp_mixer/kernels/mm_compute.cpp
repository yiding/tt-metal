// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 matmul core: m_tiles output tiles of one output column, each the whole K (k_tiles) in order accumulated
// in the 32-bit dest (matmul_block, as gr_read's down_compute.cpp without spills: the TP2 DRAM-sharded / interleaved
// linear's K order), packed bf16.  The weight column stays in its CB for every M tile.
// CBs: 24 act (bf16, m_tiles * k_tiles: tile m * k_tiles + k), 1 weight (k_tiles), 16 out (bf16, m_tiles).
// Compile-time args: 0 k_tiles, 1 m_tiles, 2 the reader's weight batch.

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t m_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t batch = get_compile_time_arg_val(2);
    constexpr uint32_t c_act = 24, c_w = 1, c_out = 16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(c_act, c_w, c_out);
    matmul_block_init(c_act, c_w, 0, 1, 1, 1);
    DataflowBuffer act(c_act);
    DataflowBuffer w(c_w);
    DataflowBuffer out(c_out);

    act.wait_front(m_tiles * k_tiles);
    for (uint32_t m = 0; m < m_tiles; ++m) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_tiles; ++k) {
            if (m == 0 && k % batch == 0) {
                w.wait_front(k + batch);
            }
            matmul_block(c_act, c_w, m * k_tiles + k, k, 0, 0, 1, 1, 1);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
    }
    w.pop_front(k_tiles);
    act.pop_front(m_tiles * k_tiles);
}
