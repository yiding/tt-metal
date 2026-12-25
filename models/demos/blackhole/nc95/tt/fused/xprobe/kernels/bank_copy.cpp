// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N16 layout check (tools/n16_ds_layout_check.py): copy n tiles read bank-direct at (bank, buf + offset) into
// consecutive pages of an interleaved output. Runtime args: src buf, dst buf, n, then n x (bank, offset).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t dst = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    const auto out = TensorAccessor(TensorAccessorArgs<0>(), dst, tile_bytes);
    const uint32_t l1 = get_write_ptr(0);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t bank = get_arg_val<uint32_t>(3 + 2 * i);
        const uint32_t off = get_arg_val<uint32_t>(4 + 2 * i);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src + off), l1, tile_bytes);
        noc_async_read_barrier();
        noc_async_write(l1, out.get_noc_addr(i), tile_bytes);
        noc_async_write_barrier();
    }
}
