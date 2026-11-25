// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_score_topk score reader (TP2, T5 / P10a): one 512-row slab score block's index scores, both head pairs, the
// pair add and the causal block mask in one program. This core owns query tiles [q0, q0 + group_tiles) of the
// gathered index query and the column band [c0, c0 + nc) of the block's k tiles; the band is the core's even share of
// the run-time column count NT = ceil(bound / 32) (indexer_score_dsa's kv_len tiles) among its group's cores.
//
// Feeds score_compute.cpp: the gate expanded per head (the indexer reader's expand_w_group), the group's q tiles
// [qt][head 0..3][dim], the two constant mask tiles (zero, hidden), then per k batch the batch's k tiles [k][dim] and
// the partial mask tiles of the batch (tile layout, generated here in the compute's walk order: batch, q tile, k).
// A mask tile of query tile qt and k tile c is partial when (Pb + 32 qt + 1) >> 2 < 32 c + 32 and
// (Pb + 32 qt + 32) >> 2 > 32 c (Pb = P + start); element (r, x) is hidden when 32 c + x >= (Pb + 32 qt + r + 1) >> 2.
//
// Compile-time args: TensorAccessorArgs query, cache, gate, position, bound (position's when absent), page table
// (PAGED). Named: group_tiles, kb (k tiles per batch), query_row_tiles (Rt of the gathered query), width_tiles,
// has_bound, (PAGED) tpb_log2, pt_entries.
// Runtime args: 0 query, 1 cache, 2 gate, 3 position, 4 bound addresses, 5 first query tile of the block (start / 32),
// 6 group index, 7 core index within the group, 8 cores in the group, 9 zero bits, 10 hidden bits,
// (PAGED) 11 page table address.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#include "qsa_score_cbs.h"

namespace {
constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
constexpr uint32_t query_row_tiles = get_named_compile_time_arg_val("query_row_tiles");
constexpr uint32_t width_tiles = get_named_compile_time_arg_val("width_tiles");
constexpr bool has_bound = get_named_compile_time_arg_val("has_bound") != 0;
constexpr uint32_t heads = 4, dims = 4, tile_bytes = 2048;
constexpr uint32_t tile_words = tile_bytes / 4;

inline void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr);
    for (uint32_t k = 0; k < words; ++k) {
        p[k] = value;
    }
}

// Row r of a bf16 tile: face (r / 16) * 2 (+1 for columns 16..31), face row r % 16; 8 words per face row.
inline void mask_row(volatile tt_l1_ptr uint32_t* tile, uint32_t r, uint32_t visible, uint32_t zero, uint32_t hidden) {
    const uint32_t face0 = (r / 16) * 2;
    for (uint32_t half = 0; half < 2; ++half) {
        volatile tt_l1_ptr uint32_t* row = tile + (face0 + half) * 128 + (r % 16) * 8;
        for (uint32_t w = 0; w < 8; ++w) {
            const uint32_t x = half * 16 + 2 * w;
            const uint32_t lo = x < visible ? zero : hidden;
            const uint32_t hi = x + 1 < visible ? zero : hidden;
            row[w] = lo | (hi << 16);
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t query_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t gate_addr = get_arg_val<uint32_t>(2);
    const uint32_t position_addr = get_arg_val<uint32_t>(3);
    const uint32_t bound_addr = get_arg_val<uint32_t>(4);
    const uint32_t block_q0 = get_arg_val<uint32_t>(5);
    const uint32_t group = get_arg_val<uint32_t>(6);
    const uint32_t index = get_arg_val<uint32_t>(7);
    const uint32_t group_cores = get_arg_val<uint32_t>(8);
    const uint32_t zero = get_arg_val<uint32_t>(9) & 0xFFFFu;
    const uint32_t hidden = get_arg_val<uint32_t>(10) & 0xFFFFu;

    constexpr auto query_args = TensorAccessorArgs<0>();
    constexpr auto cache_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto gate_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto position_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto bound_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto query = TensorAccessor(query_args, query_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto gate = TensorAccessor(gate_args, gate_addr);
    const auto position = TensorAccessor(position_args, position_addr);
    const auto bound_acc = TensorAccessor(bound_args, bound_addr);
    const Noc noc;

    CircularBuffer scratch_cb(qsa_score::cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t scratch = (scratch_cb.get_write_ptr() + 63) & ~63u;
    noc.async_read(position, CoreLocalMem<uint32_t>(scratch), position.get_aligned_page_size(), {.page_id = 0}, {});
    if constexpr (has_bound) {
        noc.async_read(
            bound_acc, CoreLocalMem<uint32_t>(scratch + 64), bound_acc.get_aligned_page_size(), {.page_id = 0}, {});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p = CoreLocalMem<volatile uint32_t>(scratch)[0];
    uint32_t nt = width_tiles;
    if constexpr (has_bound) {
        // indexer_score_dsa's kv_len tiles: ceil(bound / 32), at least one, at most the score width
        const uint32_t bound = CoreLocalMem<volatile uint32_t>(scratch + 64)[0];
        const uint32_t tiles = (bound + 31) / 32;
        nt = tiles == 0 ? 1 : (tiles < width_tiles ? tiles : width_tiles);
    }
    const uint32_t base = nt / group_cores, extra = nt % group_cores;
    const uint32_t c0 = index * base + (index < extra ? index : extra);
    const uint32_t nc = base + (index < extra ? 1 : 0);
    const uint32_t pb = p + block_q0 * 32;  // position of the block's row 0
    const uint32_t q0 = group * group_tiles;  // the group's first query tile within the block

    // the mailboxes: compute (pb, q0, c0, nc) and writer (c0, nc)
    for (uint32_t cb : {qsa_score::cb_meta_compute, qsa_score::cb_meta_writer}) {
        CircularBuffer meta(cb);
        meta.reserve_back(1);
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta.get_write_ptr());
        words[0] = pb;
        words[1] = q0;
        words[2] = c0;
        words[3] = nc;
        meta.push_back(1);
    }

    // the gate: the [1, 1, 32, 2] tile, expanded per head in place as the indexer reader's expand_w_group (head h of
    // the call in column 0 of tile h); both head pairs use heads 0 and 1 of the same gate.
    {
        CircularBuffer w(qsa_score::cb_w);
        w.reserve_back(2);
        const uint32_t addr = w.get_write_ptr();
        noc.async_read(gate, CoreLocalMem<uint32_t>(addr), tile_bytes, {.page_id = 0}, {});
        noc.async_read_barrier();
        auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row_offset = (r / 16) * 2 * 128 + (r % 16) * 8;
            const uint32_t pair = src[row_offset];
            src[row_offset] = pair;
            src[tile_words + row_offset] = pair >> 16;
        }
        w.push_back(2);
    }

    // the group's query tiles [qt][head][dim]: tile (head, row tile t, dim) of [1, 4, rows, 128] is (head Rt + t) 4 + dim
    {
        CircularBuffer q(qsa_score::cb_q);
        q.reserve_back(group_tiles * heads * dims);
        uint32_t ptr = q.get_write_ptr();
        for (uint32_t qt = 0; qt < group_tiles; ++qt) {
            const uint32_t t = block_q0 + q0 + qt;
            for (uint32_t h = 0; h < heads; ++h) {
                for (uint32_t d = 0; d < dims; ++d) {
                    noc.async_read(
                        query, CoreLocalMem<uint32_t>(ptr), tile_bytes, {.page_id = (h * query_row_tiles + t) * dims + d}, {});
                    ptr += tile_bytes;
                }
            }
        }
        noc.async_read_barrier();
        q.push_back(group_tiles * heads * dims);
    }

    // the constant mask tiles: visible (zero), hidden
    {
        CircularBuffer m(qsa_score::cb_mask_const);
        m.reserve_back(2);
        const uint32_t addr = m.get_write_ptr();
        fill_words(addr, tile_words, zero | (zero << 16));
        fill_words(addr + tile_bytes, tile_words, hidden | (hidden << 16));
        m.push_back(2);
    }

#ifdef PAGED
    constexpr uint32_t tpb_log2 = get_named_compile_time_arg_val("tpb_log2");
    constexpr uint32_t pt_entries = get_named_compile_time_arg_val("pt_entries");
    constexpr auto pt_args = TensorAccessorArgs<bound_args.next_compile_time_args_offset()>();
    const auto pt = TensorAccessor(pt_args, get_arg_val<uint32_t>(11));
    const uint32_t table_l1 = scratch + 128;
    noc.async_read(pt, CoreLocalMem<uint32_t>(table_l1), pt_entries * 4, {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<volatile uint32_t> table(table_l1);
#endif

    CircularBuffer k(qsa_score::cb_k);
    CircularBuffer mpart(qsa_score::cb_mask_part);
    for (uint32_t b0 = 0; b0 < nc; b0 += kb) {
        k.reserve_back(kb * dims);
        uint32_t ptr = k.get_write_ptr();
        for (uint32_t j = 0; j < kb; ++j, ptr += dims * tile_bytes) {
            if (b0 + j >= nc) {
                continue;  // past the band: computed on stale L1, never written
            }
            const uint32_t c = c0 + b0 + j;
#ifdef PAGED
            const uint32_t block = table[c >> tpb_log2];
            if (block == 0) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(ptr), dims * tile_bytes);
                noc.write_zeros_l1_barrier();
                continue;
            }
            const uint32_t tile0 = ((block << tpb_log2) + (c & ((1u << tpb_log2) - 1))) * dims;
#else
            const uint32_t tile0 = c * dims;
#endif
            for (uint32_t d = 0; d < dims; ++d) {
                noc.async_read(
                    cache, CoreLocalMem<uint32_t>(ptr + d * tile_bytes), tile_bytes, {.page_id = tile0 + d}, {});
            }
        }
        noc.async_read_barrier();
        k.push_back(kb * dims);

        // the batch's partial mask tiles, in the compute's walk order
        for (uint32_t qt = 0; qt < group_tiles; ++qt) {
            const uint32_t row0 = pb + 32 * (q0 + qt);
            const uint32_t first = (row0 + 1) >> 2, last = (row0 + 32) >> 2;
            for (uint32_t j = 0; j < kb; ++j) {
                const uint32_t col0 = 32 * (c0 + b0 + j);
                if (col0 + 32 <= first || col0 >= last) {
                    continue;
                }
                mpart.reserve_back(1);
                auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mpart.get_write_ptr());
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t complete = (row0 + r + 1) >> 2;
                    const uint32_t visible = complete <= col0 ? 0 : (complete - col0 >= 32 ? 32 : complete - col0);
                    mask_row(tile, r, visible, zero, hidden);
                }
                mpart.push_back(1);
            }
        }
    }
}
