// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// state_rows copy_pages (data movement only, M4 W14b): runs of whole pages between DRAM-interleaved tensors of one page
// size, several jobs per launch.  Job k copies pages [src_first, src_first + pages) of the tensor at src to pages
// [dst_first, dst_first + pages) of the tensor at dst.  Core j of n takes the pages j, j + n, ... of every job.
// The tensors' addresses are runtime values; every tensor shares the compile-time accessor (DRAM interleaved).
// Compile-time args: TensorAccessorArgs (any DRAM-interleaved tensor of the page size).
// Runtime args: 0 core index, 1 core count, 2 page bytes, 3 jobs, then 5 per job: src address, dst address, src first
// page, dst first page, pages.  CB 0: one 64-byte aligned page buffer.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t cores = get_arg_val<uint32_t>(1);
    const uint32_t page_bytes = get_arg_val<uint32_t>(2);
    const uint32_t jobs = get_arg_val<uint32_t>(3);
    constexpr auto args = TensorAccessorArgs<0>();
    const Noc noc;

    CircularBuffer(0).reserve_back(1);
    const uint32_t buffer = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    for (uint32_t k = 0; k < jobs; ++k) {
        const uint32_t base = 4 + 5 * k;
        const auto src = TensorAccessor(args, get_arg_val<uint32_t>(base), page_bytes);
        const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(base + 1), page_bytes);
        const uint32_t src_first = get_arg_val<uint32_t>(base + 2);
        const uint32_t dst_first = get_arg_val<uint32_t>(base + 3);
        const uint32_t pages = get_arg_val<uint32_t>(base + 4);
        for (uint32_t p = core; p < pages; p += cores) {
            noc.async_read(src, CoreLocalMem<uint32_t>(buffer), page_bytes, {.page_id = src_first + p}, {});
            noc.async_read_barrier();
            noc.async_write(CoreLocalMem<uint32_t>(buffer), dst, page_bytes, {}, {.page_id = dst_first + p});
            noc.async_write_barrier();
        }
    }
}
