// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped dispatch, step 2 of 3 (one RISC per core, the chunk cores). Core i takes the local experts
// e = i, i + cores, ...: from every chunk's hist page (dispatch_count.cpp) expert e's pair count and list run offset,
// and writes expert page e: uint32 [cores + 1] the pairs of chunks before chunk j (cumulative; [cores] = the
// expert's rows), then [cores] its run offset in each chunk's list. Step 3 (dispatch_map.cpp) reads single words of
// these pages instead of every core sweeping all histograms.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
constexpr uint32_t hist_page_bytes = local_experts * 8 + 64;
constexpr uint32_t expert_page_bytes = ((2 * cores + 1) * 4 + 63) & ~63u;
FORCE_INLINE void l1_fence() { asm volatile("" ::: "memory"); }
}  // namespace

void kernel_main() {
    const uint32_t hist_addr = get_arg_val<uint32_t>(0);
    const uint32_t experts_addr = get_arg_val<uint32_t>(1);
    const uint32_t me = get_arg_val<uint32_t>(2);

    constexpr auto hist_args = TensorAccessorArgs<0>();
    constexpr auto experts_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto hist_in = TensorAccessor(hist_args, hist_addr, hist_page_bytes);
    const auto experts_out = TensorAccessor(experts_args, experts_addr, expert_page_bytes);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t stage_l1 = get_write_ptr(cb_scratch);  // [2 * cores] 64-byte windows
    const uint32_t page_l1 = stage_l1 + 2 * cores * 64;
    uint32_t* page = reinterpret_cast<uint32_t*>(page_l1);

    for (uint32_t e = me; e < local_experts; e += cores) {
        const uint32_t count_byte = e * 4, offset_byte = (local_experts + e) * 4;
        for (uint32_t j = 0; j < cores; ++j) {
            noc_async_read(hist_in.get_noc_addr(j, count_byte & ~63u), stage_l1 + j * 64, 64);
            noc_async_read(hist_in.get_noc_addr(j, offset_byte & ~63u), stage_l1 + (cores + j) * 64, 64);
        }
        noc_async_read_barrier();
        l1_fence();
        uint32_t running = 0;
        for (uint32_t j = 0; j < cores; ++j) {
            const uint32_t* count_window = reinterpret_cast<const uint32_t*>(stage_l1 + j * 64);
            const uint32_t* offset_window = reinterpret_cast<const uint32_t*>(stage_l1 + (cores + j) * 64);
            page[j] = running;
            running += count_window[(count_byte & 63) / 4];
            page[cores + 1 + j] = offset_window[(offset_byte & 63) / 4];
        }
        page[cores] = running;
        l1_fence();
        noc_async_write(page_l1, experts_out.get_noc_addr(e), expert_page_bytes);
        noc_async_write_barrier();
    }
    cb_push_back(cb_scratch, 1);
}
