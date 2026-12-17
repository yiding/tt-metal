// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// D32, the candidate rows' merge: one core per row.  The core reads its row's `groups` sorted lists (rows_scan.cpp;
// pages row * groups .. + groups - 1, tile groups in increasing id order) and merges them into the shard's top
// `candidates` (a heap by (key desc, group asc): ties keep the lowest id, merge.cpp's candidate rule), the ids
// rebased by the shard's first global id (exact below 2^24), written as page `row` of the fp32 ROW_MAJOR shard rows
// [1,1,rows,2 * candidates] = [values | global ids] the candidate row's all_gather takes.
// Named compile-time args: cb_stage, groups, candidates.  Compile-time args: TensorAccessorArgs(lists), (vocab start
// tile), (rows).  Runtime args: 0 lists addr, 1 vocab-start addr, 2 rows addr, 3 row.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
constexpr uint32_t candidates = get_named_compile_time_arg_val("candidates");
constexpr uint32_t list_bytes = 8 * candidates;

FORCE_INLINE uint32_t key_of(uint32_t fp32_bits) {
    fp32_bits = (fp32_bits & 0x7FFFFFFFu) ? fp32_bits : 0u;
    return (fp32_bits & 0x80000000u) ? ~fp32_bits : (fp32_bits | 0x80000000u);
}

union IdFp32 {
    float value;
    uint32_t word;
};

void kernel_main() {
    constexpr auto lists_args = TensorAccessorArgs<0>();
    constexpr auto start_args = TensorAccessorArgs<lists_args.next_compile_time_args_offset()>();
    constexpr auto rows_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    const auto lists = TensorAccessor(lists_args, get_arg_val<uint32_t>(0));
    const auto start_tile = TensorAccessor(start_args, get_arg_val<uint32_t>(1));
    const auto out_rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(2));
    const uint32_t row = get_arg_val<uint32_t>(3);

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();
    constexpr uint32_t stage_lists = 0;
    constexpr uint32_t stage_start = ((groups * list_bytes) + 63) & ~63u;
    constexpr uint32_t stage_row = stage_start + 64;
    for (uint32_t g = 0; g < groups; ++g) {
        noc.async_read(
            lists,
            stage,
            list_bytes,
            {.page_id = row * groups + g, .offset_bytes = 0},
            {.offset_bytes = stage_lists + g * list_bytes});
    }
    noc.async_read(
        start_tile, stage, 64, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = stage_start});  // element (0, 0)
    noc.async_read_barrier();
    CoreLocalMem<volatile uint32_t> list_words(base + stage_lists);
    CoreLocalMem<volatile uint32_t> start_words(base + stage_start);
    CoreLocalMem<volatile uint32_t> out_row(base + stage_row);
    IdFp32 start;
    start.word = start_words[0];
    const uint32_t start_id = static_cast<uint32_t>(start.value);  // the shard's first global id
    // A binary heap of the groups by (head key desc, group asc): the merge.cpp rule (the first strict maximum in group
    // order, a group's entries in its list order), one pop per output entry.
    uint32_t next_entry[groups], head_key[groups], heap[groups];
    uint32_t size = 0;
    // GT_ID_TIES (HT3's fused LM head, whose groups interleave id ranges): equal keys by the head's id, not the group
    auto before = [&](uint32_t a, uint32_t b) {
#ifdef GT_ID_TIES
        return head_key[a] > head_key[b] ||
               (head_key[a] == head_key[b] &&
                list_words[a * 2 * candidates + candidates + next_entry[a]] <
                    list_words[b * 2 * candidates + candidates + next_entry[b]]);
#else
        return head_key[a] > head_key[b] || (head_key[a] == head_key[b] && a < b);
#endif
    };
    auto sift_down = [&](uint32_t at) {
        while (true) {
            const uint32_t left = 2 * at + 1, right = left + 1;
            uint32_t best = at;
            if (left < size && before(heap[left], heap[best])) {
                best = left;
            }
            if (right < size && before(heap[right], heap[best])) {
                best = right;
            }
            if (best == at) {
                return;
            }
            const uint32_t swap = heap[at];
            heap[at] = heap[best];
            heap[best] = swap;
            at = best;
        }
    };
    for (uint32_t g = 0; g < groups; ++g) {
        next_entry[g] = 0;
        if (list_words[g * 2 * candidates + candidates] != 0xFFFFFFFFu) {
            head_key[g] = key_of(list_words[g * 2 * candidates]);
            heap[size++] = g;
        }
    }
    for (uint32_t at = size / 2; at-- > 0;) {
        sift_down(at);
    }
    for (uint32_t i = 0; i < candidates; ++i) {
        IdFp32 global_id;
        if (size == 0) {  // fewer than `candidates` lanes in the shard: not at the vocabulary's width
            out_row[i] = 0;
            global_id.value = 0.0f;
            out_row[candidates + i] = global_id.word;
            continue;
        }
        const uint32_t g = heap[0];
        const uint32_t entry = next_entry[g]++;
        out_row[i] = list_words[g * 2 * candidates + entry];
        global_id.value = static_cast<float>(list_words[g * 2 * candidates + candidates + entry] + start_id);
        out_row[candidates + i] = global_id.word;
        const uint32_t next = entry + 1;
        if (next < candidates && list_words[g * 2 * candidates + candidates + next] != 0xFFFFFFFFu) {
            head_key[g] = key_of(list_words[g * 2 * candidates + next]);
        } else {
            heap[0] = heap[--size];
        }
        sift_down(0);
    }
    noc.async_write(stage, out_rows, list_bytes, {.offset_bytes = stage_row}, {.page_id = row, .offset_bytes = 0});
    noc.async_write_barrier();
    stage.push_back(1);
}
