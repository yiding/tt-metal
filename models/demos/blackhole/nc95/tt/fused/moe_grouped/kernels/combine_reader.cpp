// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped combine, reader (RISCV_0). Pass `pass_index`'s token rows [t0, t1) (the pass table page), row
// tiles core, core + ncores, ...; per group of 4 tokens (3 fp32 pages of 1024 values = 4 rows of 768), for slot
// j = 0..top_k-1 the 4 tokens' weighted expert rows (out_sorted page row_map[t][j]) or zeros (the slot is not owned
// by this card) -> cb_slots pages 3j..3j+2. The group count goes to the compute first (cb_cctl).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t cb_slots = 0;
constexpr uint32_t cb_cctl = 2;
constexpr uint32_t cb_cscr = 3;
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t map_words = get_named_compile_time_arg_val("map_words");
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");  // latent * 4
constexpr uint32_t unowned = 0xFFFFFFFFu;
constexpr uint32_t group = 4;
constexpr uint32_t slot_bytes = group * row_bytes;
}  // namespace

void kernel_main() {
    const uint32_t sorted_addr = get_arg_val<uint32_t>(0);
    const uint32_t map_addr = get_arg_val<uint32_t>(1);
    const uint32_t passes_addr = get_arg_val<uint32_t>(2);
    const uint32_t pass_index = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t ncores = get_arg_val<uint32_t>(5);

    constexpr auto sorted_args = TensorAccessorArgs<0>();
    constexpr auto map_args = TensorAccessorArgs<sorted_args.next_compile_time_args_offset()>();
    constexpr auto passes_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    const auto sorted = TensorAccessor(sorted_args, sorted_addr, row_bytes);
    const auto rmap = TensorAccessor(map_args, map_addr, map_words * 4);
    const auto passes = TensorAccessor(passes_args, passes_addr, 64);

    cb_reserve_back(cb_cscr, 1);
    const uint32_t pass_l1 = get_write_ptr(cb_cscr);
    const uint32_t map_l1 = pass_l1 + 64;                  // 32 row map pages
    const uint32_t zero_l1 = map_l1 + 32 * map_words * 4;  // one zero row
    noc_async_read(passes.get_noc_addr(pass_index), pass_l1, 64);
    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
    for (uint32_t i = 0; i < row_bytes / 4; ++i) {
        z[i] = 0;
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pass_l1);
    const uint32_t t0 = pw[0], t1 = pw[1];
    uint32_t tiles = 0;
    for (uint32_t rt = t0 / 32 + core; rt < t1 / 32; rt += ncores) {
        ++tiles;
    }
    cb_reserve_back(cb_cctl, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cctl))[0] = tiles * (32 / group);
    cb_push_back(cb_cctl, 1);

    const uint64_t zero_noc = get_noc_addr(zero_l1);
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(map_l1);
    for (uint32_t rt = t0 / 32 + core; rt < t1 / 32; rt += ncores) {
        for (uint32_t i = 0; i < 32; ++i) {
            noc_async_read(rmap.get_noc_addr(rt * 32 + i), map_l1 + i * map_words * 4, map_words * 4);
        }
        noc_async_read_barrier();
        for (uint32_t g = 0; g < 32 / group; ++g) {
            cb_reserve_back(cb_slots, 3 * top_k);
            const uint32_t dst = get_write_ptr(cb_slots);
            for (uint32_t j = 0; j < top_k; ++j) {
                for (uint32_t q = 0; q < group; ++q) {
                    const uint32_t s = m[(g * group + q) * map_words + j];
                    const uint32_t d = dst + j * slot_bytes + q * row_bytes;
                    if (s == unowned) {
                        noc_async_read(zero_noc, d, row_bytes);
                    } else {
                        noc_async_read(sorted.get_noc_addr(s), d, row_bytes);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_slots, 3 * top_k);
        }
    }
}
