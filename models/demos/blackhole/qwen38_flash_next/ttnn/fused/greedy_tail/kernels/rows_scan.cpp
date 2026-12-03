// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// D32, the candidate rows' scan: one (row, tile group) item per data-movement RISC (the program runs this source on
// both, each with its own item and staging CB).  The RISC reads row `row` of its range of bf16 TILE pages of the
// local logits (the two 64-byte grains of faces (row >> 4) * 2 and + 1, as scan.cpp's lane_split form) and keeps its
// top `candidates` (key order, lowest id first among equal keys: scan.cpp's candidate-list rule) as one fp32
// ROW_MAJOR page [values | local ids] of the lists tensor (page = `page`).  Unfilled slots carry the id 0xFFFFFFFF (an
// item under `candidates` lanes).  bf16 values compare through a sign-magnitude key with -0.0 canonicalized to +0.0,
// so the list is the scan's (value desc, id asc) order.
// The hot loop reads two lanes per 32-bit word and rejects a lane whose raw key is not above the list's last key
// (the raw key of -0.0, 0x7FFF, sits just below +0.0's 0x8000 and is never a kept key, so the raw test rejects exactly
// what the canonical one would); a lane that passes is canonicalized and inserted.
// segmented (D37 item 3a): the logits are the LM head's column chunks (scan.cpp's form): from runtime arg 6 the
// segment count, then (chunk addr, first page in the chunk, pages) per segment; tile ids stay global.
// Named compile-time args: cb_stage, lanes_per_tile, candidates, segmented.  Compile-time args:
// TensorAccessorArgs(logits), (lists).  Runtime args: 0 logits addr, 1 lists addr, 2 first tile, 3 tile count, 4 row,
// 5 list page, 6.. the segments (segmented).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t lanes_per_tile = get_named_compile_time_arg_val("lanes_per_tile");
constexpr uint32_t candidates = get_named_compile_time_arg_val("candidates");
constexpr uint32_t segmented = get_named_compile_time_arg_val("segmented");
constexpr uint32_t segments_arg = 6;
static_assert(candidates > 0, "the candidate rows keep at least one candidate per item");
static_assert(lanes_per_tile == 32, "a tile row is two 16-lane face rows");
constexpr uint32_t grain_bytes = 64;
constexpr uint32_t face_bytes = 512, face_row_bytes = 32;

// sign-magnitude order key of a bf16 bit pattern, without the -0.0 canonicalization (branch-free)
FORCE_INLINE uint32_t raw_key(uint32_t bits) { return bits ^ (0x8000u | (0x7FFFu & (0u - (bits >> 15)))); }

struct List {
    uint32_t keys[candidates];
    uint32_t ids[candidates];
    uint16_t bits[candidates];
    uint32_t kept = 0;
    int32_t floor = -1;  // the last kept key once full; -1 admits every lane before
};

// the stable insertion of one lane that passed the raw test
void __attribute__((noinline)) insert(List& list, uint32_t bits, uint32_t id) {
    if ((bits & 0x7FFFu) == 0) {
        bits = 0;  // -0.0 -> +0.0
    }
    const uint32_t key = raw_key(bits);
    if (static_cast<int32_t>(key) <= list.floor) {
        return;
    }
    uint32_t at = list.kept < candidates ? list.kept : candidates - 1;
    while (at > 0 && list.keys[at - 1] < key) {
        list.keys[at] = list.keys[at - 1];
        list.bits[at] = list.bits[at - 1];
        list.ids[at] = list.ids[at - 1];
        --at;
    }
    list.keys[at] = key;
    list.bits[at] = static_cast<uint16_t>(bits);
    list.ids[at] = id;
    if (list.kept < candidates) {
        ++list.kept;
    }
    if (list.kept == candidates) {
        list.floor = static_cast<int32_t>(list.keys[candidates - 1]);
    }
}

// read(accessor, page, t) for the item's tiles t = 0 .. count - 1 in order (scan.cpp's for_each_tile)
template <typename Args, typename Read>
FORCE_INLINE void for_each_tile(const Args& args, uint32_t logits_addr, uint32_t first, uint32_t count, Read read) {
    if constexpr (segmented) {
        const uint32_t segments = get_arg_val<uint32_t>(segments_arg);
        uint32_t t = 0;
        for (uint32_t s = 0; s < segments; ++s) {
            const auto chunk = TensorAccessor(args, get_arg_val<uint32_t>(segments_arg + 1 + 3 * s));
            const uint32_t page = get_arg_val<uint32_t>(segments_arg + 2 + 3 * s);
            const uint32_t pages = get_arg_val<uint32_t>(segments_arg + 3 + 3 * s);
            for (uint32_t i = 0; i < pages; ++i, ++t) {
                read(chunk, page + i, t);
            }
        }
    } else {
        const auto logits = TensorAccessor(args, logits_addr);
        for (uint32_t t = 0; t < count; ++t) {
            read(logits, first + t, t);
        }
    }
}

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t lists_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint32_t row = get_arg_val<uint32_t>(4);
    const uint32_t page = get_arg_val<uint32_t>(5);
    constexpr auto logits_args = TensorAccessorArgs<0>();
    constexpr auto lists_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    const auto lists = TensorAccessor(lists_args, lists_addr);

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();
    // tile t of this item: the grains holding row `row` of faces (row >> 4) * 2 and + 1 land at 128 t and 128 t + 64;
    // an odd row sits 32 bytes into its grain
    const uint32_t left_face_offset = ((row >> 4) << 1) * face_bytes;
    const uint32_t row_bytes = (row & 15) * face_row_bytes;
    const uint32_t grain_offset = row_bytes & ~(grain_bytes - 1);
    const uint32_t in_grain_words = (row_bytes & (grain_bytes - 1)) / 4;  // 32-bit words into the grain: 0 or 8
    for_each_tile(logits_args, logits_addr, first, count, [&](const auto& logits, uint32_t page, uint32_t t) {
        noc.async_read(
            logits,
            stage,
            grain_bytes,
            {.page_id = page, .offset_bytes = left_face_offset + grain_offset},
            {.offset_bytes = 128 * t});
        noc.async_read(
            logits,
            stage,
            grain_bytes,
            {.page_id = page, .offset_bytes = left_face_offset + face_bytes + grain_offset},
            {.offset_bytes = 128 * t + 64});
    });
    noc.async_read_barrier();

    List list;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(base);
    for (uint32_t t = 0; t < count; ++t) {
        const uint32_t tile_id = (first + t) * lanes_per_tile;
        // lanes 0..15: words 32 t + w0 .. + 7 (face 0's row); lanes 16..31: the same 16 words further on (face 1)
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t* p = words + 32 * t + 16 * half + in_grain_words;
            const uint32_t lane0 = tile_id + 16 * half;
            // the face row's 8 words loaded back to back (the loads' latency overlaps), then tested lane by lane
            uint32_t w[8];
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                w[j] = p[j];
            }
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t lo = w[j] & 0xFFFFu, hi = w[j] >> 16;  // lane 2 j, then 2 j + 1 (id order)
                if (static_cast<int32_t>(raw_key(lo)) > list.floor) {
                    insert(list, lo, lane0 + 2 * j);
                }
                if (static_cast<int32_t>(raw_key(hi)) > list.floor) {
                    insert(list, hi, lane0 + 2 * j + 1);
                }
            }
        }
    }
    const uint32_t list_offset = ((128 * count) + 63) & ~63u;
    CoreLocalMem<volatile uint32_t> out(base + list_offset);
    for (uint32_t i = 0; i < candidates; ++i) {
        out[i] = i < list.kept ? static_cast<uint32_t>(list.bits[i]) << 16 : 0u;  // bf16 widened to fp32 (exact)
        out[candidates + i] = i < list.kept ? list.ids[i] : 0xFFFFFFFFu;
    }
    noc.async_write(stage, lists, 8 * candidates, {.offset_bytes = list_offset}, {.page_id = page, .offset_bytes = 0});
    noc.async_write_barrier();
    stage.push_back(1);
}
