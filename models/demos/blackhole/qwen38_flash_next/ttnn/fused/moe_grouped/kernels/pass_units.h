// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped combine: this core's units of a pass. The pass table page `pass` (64 bytes, written by the dispatch)
// holds the pass's rows [first, end); its units (row tile x band) are split evenly over the combine cores in order.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

struct PassUnits {
    uint32_t first, count;
};

// `scratch_cb`'s write pointer is used as a 64-byte landing page before the CB is reserved.
template <uint32_t bands, typename Args>
FORCE_INLINE PassUnits
pass_units(const Args& args, uint32_t passes_addr, uint32_t pass, uint32_t core, uint32_t cores, uint32_t scratch_cb) {
    const auto passes = TensorAccessor(args, passes_addr, 64);
    const uint32_t l1 = get_write_ptr(scratch_cb);
    noc_async_read(passes.get_noc_addr(pass), l1, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    const uint32_t first_row = words[0], end_row = words[1];
    const uint32_t units = (end_row - first_row) / 32 * bands;
    const uint32_t base = units / cores, extra = units % cores;
    PassUnits split;
    split.first = first_row / 32 * bands + core * base + (core < extra ? core : extra);
    split.count = base + (core < extra ? 1 : 0);
    return split;
}
