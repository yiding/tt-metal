// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_score_topk score writer (TP2, T5 / P10a): the compute's row-major (query tile, k batch) blocks of masked scores
// into the score block [1, 1, 512, width] bf16 ROW_MAJOR: row 32 (q0 + qt) + r, columns 32 c .. of the batch's valid
// k tiles (the band's last batch may be short; its tail tiles are dropped).
// Compile-time args: TensorAccessorArgs out. Named: group_tiles, kb. Runtime args: 0 out address.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#include "qsa_score_cbs.h"

void kernel_main() {
    constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
    constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
    constexpr uint32_t row_bytes = kb * 64;
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, out_addr);
    const Noc noc;

    CircularBuffer meta(qsa_score::cb_meta_writer);
    meta.wait_front(1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_read_ptr());
    const uint32_t q0 = words[1], c0 = words[2], nc = words[3];
    meta.pop_front(1);

    CircularBuffer out(qsa_score::cb_out);
    for (uint32_t b0 = 0; b0 < nc; b0 += kb) {
        const uint32_t valid = nc - b0 < kb ? nc - b0 : kb;
        for (uint32_t qt = 0; qt < group_tiles; ++qt) {
            out.wait_front(kb);
            const uint32_t l1 = out.get_read_ptr();
            for (uint32_t r = 0; r < 32; ++r) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(l1 + r * row_bytes),
                    out_acc,
                    valid * 64,
                    {},
                    {.page_id = 32 * (q0 + qt) + r, .offset_bytes = 64 * (c0 + b0)});
            }
            noc.async_write_barrier();
            out.pop_front(kb);
        }
    }
}
