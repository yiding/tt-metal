// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_gather v2, hardware-tilize variant (N30 A/B only; the default is gather_rows.cpp): reader. For each unit
// (r, j) of this core it reads the 32 ids and the 32 selected 1 KB [V | K] rows into cb_in as one 32 x 512 row-major
// block (16 tile columns: V 0..7, K 8..15) for the compute kernel's tilize, and writes the unit's additive mask tile.
// Compile-time args: TensorAccessorArgs idx, kvp, mask. Named: cb_in, cb_aux.
// Runtime args: idx, kvp, mask addresses, first unit, unit stride, unit count.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
constexpr uint32_t cb_aux = get_named_compile_time_arg_val("cb_aux");  // 128 B ids + 4 KB mask
constexpr uint32_t units_per_row = 2048 / 32;
}  // namespace

void kernel_main() {
    const uint32_t idx_addr = get_arg_val<uint32_t>(0);
    const uint32_t kvp_addr = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t stride = get_arg_val<uint32_t>(4);
    const uint32_t total = get_arg_val<uint32_t>(5);
    constexpr auto idx_args = TensorAccessorArgs<0>();
    constexpr auto kvp_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<kvp_args.next_compile_time_args_offset()>();
    const auto idx = TensorAccessor(idx_args, idx_addr);
    const auto kvp = TensorAccessor(kvp_args, kvp_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);

    cb_reserve_back(cb_aux, 1);
    const uint32_t base = (get_write_ptr(cb_aux) + 63) & ~63u;
    const uint32_t ids_l1 = base, mask_l1 = base + 128;
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    for (uint32_t i = 0; i < 1024; ++i) {
        m[i] = 0;
    }
    for (uint32_t u = first; u < total; u += stride) {
        const uint32_t r = u / units_per_row, j = u % units_per_row;
        noc_async_write_barrier();  // the previous mask left (ids / mask L1 reused)
        noc_async_read(idx.get_noc_addr(r, j * 128), ids_l1, 128);
        noc_async_read_barrier();
        cb_reserve_back(cb_in, 16);
        const uint32_t dst = get_write_ptr(cb_in);
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t id = ids[c];
            if (id == 0xFFFFFFFFu) {  // padding audit 12-25: a sentinel's row is zeros, not cache row 0
                volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + c * 1024);
                for (uint32_t w = 0; w < 256; ++w) {
                    z[w] = 0;
                }
            } else {
                noc_async_read(kvp.get_noc_addr(id), dst + c * 1024, 1024);
            }
        }
        for (uint32_t c = 0; c < 32; ++c) {
            m[(c >> 4) * 256 + (c & 15)] = ids[c] == 0xFFFFFFFFu ? 0xFF800000u : 0u;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, 16);
        noc_async_write(mask_l1, mask.get_noc_addr(u), 4096);
    }
    noc_async_write_barrier();
}
