// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N38 expert cache: per-bank DRAM -> DRAM run copies of banked expert matrices (port of q38fn
// fused/expert_cache/kernels/slot_copy_list.cpp to the N16 banked layout). An expert of a banked matrix (tt/fused/xlayout,
// U % 8 == 0) is one contiguous run of RUN bytes in each of the 8 DRAM banks, at the same bank offset in every bank, so a
// copy item is (bank, source bank address, destination bank address): plain bank addresses, no tensor accessor, so one
// program copies between any banked tensors (staging position -> cache slot, and back for the assert-mode check).
// The items come from a device work list (one row per core: [count, then per item bank, src, dst], padded), so the
// program and its runtime args never change: the host writes the list, then replays the one cached program.
// Compile-time args: 0 run bytes, 1 chunk bytes, 2 row bytes; TensorAccessorArgs of the work list.
// Runtime args: 0 work-list address, 1 row.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t run_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(2);
    constexpr auto list_args = TensorAccessorArgs<3>();
    const auto list = TensorAccessor(list_args, get_arg_val<uint32_t>(0));
    const uint32_t row = get_arg_val<uint32_t>(1);

    CircularBuffer stage(0);
    stage.reserve_back(1);
    const uint32_t list_l1 = stage.get_write_ptr();
    const uint32_t buffers[2] = {list_l1 + row_bytes, list_l1 + row_bytes + chunk_bytes};
    noc_async_read(list.get_noc_addr(row), list_l1, row_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_l1);
    const uint32_t items = words[0];
    uint32_t which = 0;
    for (uint32_t i = 0; i < items; ++i) {
        const uint32_t bank = words[1 + 3 * i];
        const uint32_t src = words[2 + 3 * i];
        const uint32_t dst = words[3 + 3 * i];
        for (uint32_t at = 0; at < run_bytes; at += chunk_bytes) {
            const uint32_t size = run_bytes - at < chunk_bytes ? run_bytes - at : chunk_bytes;
            const uint32_t l1 = buffers[which];
            noc_async_writes_flushed();  // the write out of this buffer (two chunks ago) has left L1
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src + at), l1, size);
            noc_async_read_barrier();
            noc_async_write(l1, get_noc_addr_from_bank_id<true>(bank, dst + at), size);
            which ^= 1;
        }
    }
    noc_async_write_barrier();
}
