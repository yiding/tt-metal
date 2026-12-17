// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lm_head_topk's compute: bmm_dram_sharded_multicore.cpp's one-tile-row fp32-Dest path (the whole K of a column pass
// in full-sync fp32 Dest, K blocks in the rotated order, weight blocks alternating between the two streams' CBs) over
// every chunk of the LM head; the activation stays resident. Pass q of chunk c packs into out CB q (one NCPMAX-tile
// slot per chunk, its first ncq tiles live), so every tile is the served chunk linear's bit for bit.
// Named compile-time args: KT, KB, CN, NGRP, CHUNKS, NCPMAX, cb_x, cb_w0, cb_w1, cb_out0, cb_out1.  Define: LMH_NBT.
// Runtime args: 0 wi.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {
constexpr uint32_t KT = get_named_compile_time_arg_val("KT");
constexpr uint32_t KB = get_named_compile_time_arg_val("KB");
constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
constexpr uint32_t NGRP = get_named_compile_time_arg_val("NGRP");
constexpr uint32_t CHUNKS = get_named_compile_time_arg_val("CHUNKS");
constexpr uint32_t NCPMAX = get_named_compile_time_arg_val("NCPMAX");
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_w0 = get_named_compile_time_arg_val("cb_w0");
constexpr uint32_t cb_w1 = get_named_compile_time_arg_val("cb_w1");
constexpr uint32_t cb_out0 = get_named_compile_time_arg_val("cb_out0");
constexpr uint32_t cb_out1 = get_named_compile_time_arg_val("cb_out1");
constexpr uint32_t P = 2;
constexpr uint32_t BTS = KB * NCPMAX;
constexpr uint32_t NBLK = (KT + KB - 1) / KB;
constexpr uint32_t kNbt[] = {LMH_NBT};
}  // namespace

void kernel_main() {
    const uint32_t wi = get_arg_val<uint32_t>(0);
    const uint32_t cn = wi % CN;
    const uint32_t rot = wi * NBLK / NGRP;

    DataflowBuffer dfb_x(cb_x);
    DataflowBuffer dfb_w0(cb_w0);
    DataflowBuffer dfb_w1(cb_w1);
    DataflowBuffer dfb_out0(cb_out0);
    DataflowBuffer dfb_out1(cb_out1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w0, cb_out0);
    pack_reconfig_data_format(cb_out0);
    for (uint32_t c = 0; c < CHUNKS; ++c) {
        const uint32_t Nbt = kNbt[c];
        const uint32_t nc = Nbt * (cn + 1) / CN - Nbt * cn / CN;
        for (uint32_t q = 0; q < P; q++) {
            const uint32_t ncq = nc * (q + 1) / P - nc * q / P;
            DataflowBuffer& dfb_out = q ? dfb_out1 : dfb_out0;
            const uint32_t out_id = q ? cb_out1 : cb_out0;
            dfb_out.reserve_back(NCPMAX);
            matmul_block_init(cb_x, cb_w0, false, ncq, 1, 1);
            tile_regs_acquire();
            for (uint32_t p = 0; p < NBLK; p++) {
                const uint32_t j = (p + rot) % NBLK, rb = (KT - j * KB) < KB ? (KT - j * KB) : KB;
                if (c == 0 && q == 0) {
                    dfb_x.wait_front((p + 1) * KB);
                }
                const bool odd = (p & 1) != 0;
                DataflowBuffer& dfb_w = odd ? dfb_w1 : dfb_w0;
                const uint32_t w_id = odd ? cb_w1 : cb_w0;
                dfb_w.wait_front(BTS);
                for (uint32_t r = 0; r < rb; r++) {
                    matmul_block(cb_x, w_id, p * KB + r, r * ncq, 0, false, ncq, 1, 1);
                }
                dfb_w.pop_front(BTS);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t jj = 0; jj < ncq; jj++) {
                pack_tile<true>(jj, out_id, jj);
            }
            tile_regs_release();
            dfb_out.push_back(NCPMAX);
        }
    }
    dfb_x.pop_front(NBLK * KB);
}
