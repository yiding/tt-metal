// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N54: page-table lookups of the paged KV pools (data-movement kernels).
//
// The table is an int32 ROW_MAJOR DRAM tensor [1, 1, 32, W]: page r (W * 4 bytes, W a multiple of 16) holds lane r's
// pool block ids in logical order. Logical row g of the lane lives at pool row (table[g >> lbs] << lbs) | (g & (bs - 1)),
// bs = 1 << lbs (a power of two, a multiple of 32: a 32-row tile group never crosses a block). Block 0 is the null
// block. The table is read on every dispatch (its address and the lane row are runtime args), so a table rewritten in
// place between trace replays is followed.
//
// A paged program appends 4 runtime args after its own: table address, lane row, table page bytes, lbs; and gives the
// kernel one L1 scratch of the page's size (a CB the caller names).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace nc95_paged {

struct Table {
    uint32_t l1;   // the lane's ids in L1
    uint32_t lbs;  // log2(rows per block)
};

// Read lane row `row` of the table at `addr` into L1 at `l1` (`page_bytes` = W * 4). Blocking.
inline Table load(uint32_t addr, uint32_t row, uint32_t page_bytes, uint32_t l1, uint32_t lbs) {
    const InterleavedAddrGen<true> PT = {.bank_base_address = addr, .page_size = page_bytes};
    noc_async_read(PT.get_noc_addr(row), l1, page_bytes);
    noc_async_read_barrier();
    return {l1, lbs};
}

// Table from the 4 runtime args starting at `arg0` (address, lane row, page bytes, lbs) into L1 at `l1`.
inline Table load_args(uint32_t arg0, uint32_t l1) {
    return load(get_arg_val<uint32_t>(arg0), get_arg_val<uint32_t>(arg0 + 1), get_arg_val<uint32_t>(arg0 + 2), l1,
                get_arg_val<uint32_t>(arg0 + 3));
}

// Pool row of logical row g.
inline uint32_t row(const Table& t, uint32_t g) {
    const volatile tt_l1_ptr uint32_t* e = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(t.l1);
    return (e[g >> t.lbs] << t.lbs) | (g & ((1u << t.lbs) - 1));
}

// Pool tile row of logical tile row tr (32-row groups; bs >= 32).
inline uint32_t tile_row(const Table& t, uint32_t tr) { return row(t, tr << 5) >> 5; }

}  // namespace nc95_paged
