// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_slab select (data movement only, W33): the slab's sparse-attention rows [1, 1, rows, slots] uint32 ROW_MAJOR from
// its top-k block ids [1, 1, rows, block_topk] and the slab position P (uint32 [1, 1, 1, 1], the chunk inputs'
// kv_block_start: P % 128 == 0 for a slab). Row j is the 1-row selection at position P + j, the integer chain of
// derive_qsa_chunk_inputs (row_keep_bits / row_fill) and _sparse_indices_slab's expansion in one pass:
//   L = P + j + 1, C = L >> 2, S = min(C, block_topk), lo = 4 S, hi = lo + (L & 3)
//   i < lo:        ((ids[i >> 2] << 2) + (i & 3))      (the expanded block rows, kept)
//   lo <= i < hi:  i + 4 (C - S)                       (the uncompressed tail, filled)
//   i >= hi:       0xFFFFFFFF                          (the sentinel fill)
// PAGED (define): every value other than 0xFFFFFFFF becomes pt[0][v >> shift] * bs + (v & (bs - 1)) (qsa_pages'
// translate_rows, the composed chain's next program). Core k of n takes rows k, k + n, ...
// Compile-time args: TensorAccessorArgs ids, position, out (+ page table with PAGED).
// Runtime args: 0 ids, 1 position, 2 out addresses, 3 rows, 4 core index, 5 core count (+ 6 page table address,
// 7 shift, 8 bs with PAGED).
// CB 0: scratch, reserved once and never pushed: the position word, the ids row, the output row, the table row.
#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t block_topk = get_named_compile_time_arg_val("block_topk");
constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
constexpr uint32_t masked = 0xFFFFFFFFu;

void kernel_main() {
    const uint32_t ids_addr = get_arg_val<uint32_t>(0);
    const uint32_t position_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t cores = get_arg_val<uint32_t>(5);
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto position_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto position = TensorAccessor(position_args, position_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    if (core >= rows) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t base = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t position_l1 = base;
    const uint32_t ids_l1 = position_l1 + 64;
    const uint32_t out_l1 = (ids_l1 + block_topk * 4 + 63) & ~63u;
#ifdef PAGED
    constexpr auto pt_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto pt = TensorAccessor(pt_args, get_arg_val<uint32_t>(6));
    const uint32_t shift = get_arg_val<uint32_t>(7);
    const uint32_t bs = get_arg_val<uint32_t>(8);
    const uint32_t pt_l1 = (out_l1 + slots * 4 + 63) & ~63u;
    noc.async_read(pt, CoreLocalMem<uint32_t>(pt_l1), pt.get_aligned_page_size(), {.page_id = 0}, {});
    const CoreLocalMem<volatile uint32_t> table(pt_l1);
#endif
    noc.async_read(position, CoreLocalMem<uint32_t>(position_l1), position.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p = CoreLocalMem<volatile uint32_t>(position_l1)[0];
    const CoreLocalMem<volatile uint32_t> id_row(ids_l1);
    const CoreLocalMem<volatile uint32_t> row(out_l1);
    for (uint32_t r = core; r < rows; r += cores) {
        noc.async_read(ids, CoreLocalMem<uint32_t>(ids_l1), block_topk * 4, {.page_id = r, .offset_bytes = 0}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        const uint32_t length = p + r + 1;
        const uint32_t complete = length >> 2;
        const uint32_t selected = complete < block_topk ? complete : block_topk;
        const uint32_t lo = selected << 2;
        const uint32_t hi = lo + (length & 3);
        const uint32_t tail_shift = (complete - selected) << 2;
        for (uint32_t i = 0; i < slots; ++i) {
            uint32_t v;
            if (i < lo) {
                v = (id_row[i >> 2] << 2) + (i & 3);
            } else if (i < hi) {
                v = i + tail_shift;
            } else {
                v = masked;
            }
#ifdef PAGED
            if (v != masked) {
                v = table[v >> shift] * bs + (v & (bs - 1));
            }
#endif
            row[i] = v;
        }
        noc.async_write(CoreLocalMem<uint32_t>(out_l1), out, slots * 4, {}, {.page_id = r, .offset_bytes = 0});
        noc.async_write_barrier();
    }
}
