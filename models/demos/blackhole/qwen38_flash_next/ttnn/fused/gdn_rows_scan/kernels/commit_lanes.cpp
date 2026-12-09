// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// dg11: the batch pass's GDN commit of B lanes in one data-movement program. Per lane u (each its own B=1 tensors):
//  - pick (pick.cpp's copy): recurrent_u <- prefix_u slot `accepted_u` (clamped to 0 .. rows - 1);
//  - history: history_u rows 0..2 <- window rows c .. c + 2 with c = accepted_u + 1, where window row m is history_u
//    row m (m < 3) else qkv_u row m - 3; rows 3..31 zero. This is gdn.py's `_advance_history_rows` (the concat and the
//    exact 0/1 select matmul): an accept count that is not an integer 0 .. rows - 1 selects nothing (all zeros, as the
//    one-hot select row is then zero). Elements whose bf16 exponent is zero (zeros, denormals) are written as +0, as the
//    matmul's x * 1.0 plus exact zeros gives.
// Items (runtime args, one word each): bit 31 = history item, bits 24..30 = lane, bits 0..23 = (head * 4 + col) for a
// pick item, the qkv column tile for a history item.
// Compile-time args: 0 rows; then TensorAccessorArgs of accepted, prefix, recurrent, history, qkv (lane 0's; every
// lane has the same layouts); named `lanes`, `value_heads`. Runtime args: per lane (accepted, prefix, recurrent,
// history, qkv) addresses, then the item count and the items. Each core reads only 64 B of every accept page (all
// cores read the same page: a whole 4 KiB tile from ~110 cores would queue on one DRAM bank).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/row_mask.h"

namespace {
constexpr uint32_t cb_accept = 0, cb_tiles = 1;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");
constexpr uint32_t lanes = get_named_compile_time_arg_val("lanes");
static_assert(lanes >= 1 && lanes <= 4, "1..4 lanes");
constexpr uint32_t accept_read_bytes = 64;  // element 0 of the accept count's page (a DRAM read's alignment)
constexpr uint32_t head_tiles = 4, head_state_tiles = head_tiles * head_tiles;
constexpr uint32_t fp32_tile_bytes = 4096, bf16_tile_bytes = 2048;
constexpr uint32_t history_rows = 3;
constexpr uint32_t slot_bytes = head_tiles * fp32_tile_bytes;  // one item's scratch (a pick's four fp32 tiles)
static_assert(3 * bf16_tile_bytes <= slot_bytes, "a history item's three tiles fit a slot");

// Row `dst_row` of the bf16 tile at `dst` <- row `src_row` of the tile at `src`, exponent-zero elements as +0.
inline void select_row(uint32_t dst, uint32_t dst_row, uint32_t src, uint32_t src_row) {
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t offset = fused_rows::bf16_row_offset(src_row) + half * fused_rows::face_bytes;
        CoreLocalMem<volatile uint32_t> out(dst + fused_rows::bf16_row_offset(dst_row) + half * fused_rows::face_bytes);
        CoreLocalMem<const volatile uint32_t> in(src + offset);
        for (uint32_t k = 0; k < fused_rows::half_row_bytes / 4; ++k) {
            uint32_t word = in[k];
            if ((word & 0x7F80u) == 0) {
                word &= 0xFFFF0000u;
            }
            if ((word & 0x7F800000u) == 0) {
                word &= 0x0000FFFFu;
            }
            out[k] = word;
        }
    }
}
}  // namespace

struct Item {
    bool history;
    uint32_t lane, index;
};

inline Item decode(uint32_t word) { return {(word >> 31) != 0, (word >> 24) & 0x7F, word & 0xFFFFFF}; }

void kernel_main() {
    constexpr auto accept_args = TensorAccessorArgs<1>();
    constexpr auto prefix_args = TensorAccessorArgs<accept_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<prefix_args.next_compile_time_args_offset()>();
    constexpr auto history_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto qkv_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t lane_arg = arg;
    arg += 5 * lanes;
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const uint32_t item_arg = arg;
    const Noc noc;
    auto lane_addr = [&](uint32_t u, uint32_t which) { return get_arg_val<uint32_t>(lane_arg + 5 * u + which); };

    // every lane's accept count (pick slot; history shift or none): the first 64 B of its page hold element 0
    uint32_t pick_slot[lanes], shift[lanes];
    bool selects[lanes];
    CircularBuffer(cb_accept).reserve_back(1);
    const uint32_t accept_l1 = CircularBuffer(cb_accept).get_write_ptr();
    for (uint32_t u = 0; u < lanes; ++u) {
        const auto accept = TensorAccessor(accept_args, lane_addr(u, 0));
        noc.async_read(accept, CoreLocalMem<uint32_t>(accept_l1), accept_read_bytes, {.page_id = 0}, {.offset_bytes = u * accept_read_bytes});
    }
    noc.async_read_barrier();
    for (uint32_t u = 0; u < lanes; ++u) {
        const float value = *CoreLocalMem<volatile float>(accept_l1 + u * accept_read_bytes);
        uint32_t slot = value <= 0.0f ? 0u : static_cast<uint32_t>(value);
        selects[u] = value >= 0.0f && slot < rows && static_cast<float>(slot) == value;
        if (slot >= rows) {
            slot = rows - 1;
        }
        pick_slot[u] = slot;
        shift[u] = slot + 1;
    }

    // two scratch slots: item i + 1's reads are in flight while item i is assembled and written
    CircularBuffer(cb_tiles).reserve_back(2 * head_tiles);
    const uint32_t scratch = CircularBuffer(cb_tiles).get_write_ptr();
    auto issue_reads = [&](uint32_t i) {
        const Item item = decode(get_arg_val<uint32_t>(item_arg + i));
        const uint32_t base = scratch + (i & 1) * slot_bytes;
        if (!item.history) {
            const auto prefix = TensorAccessor(prefix_args, lane_addr(item.lane, 1));
            const uint32_t head = item.index / head_tiles, col = item.index % head_tiles;
            for (uint32_t kt = 0; kt < head_tiles; ++kt) {
                noc.async_read(
                    prefix,
                    CoreLocalMem<uint32_t>(base),
                    prefix.get_aligned_page_size(),
                    {.page_id = (pick_slot[item.lane] * value_heads + head) * head_state_tiles + kt * head_tiles + col},
                    {.offset_bytes = kt * fp32_tile_bytes});
            }
        } else if (selects[item.lane]) {
            const auto history = TensorAccessor(history_args, lane_addr(item.lane, 3));
            const auto qkv = TensorAccessor(qkv_args, lane_addr(item.lane, 4));
            noc.async_read(history, CoreLocalMem<uint32_t>(base), history.get_aligned_page_size(), {.page_id = item.index}, {});
            noc.async_read(
                qkv, CoreLocalMem<uint32_t>(base + 2 * bf16_tile_bytes), qkv.get_aligned_page_size(), {.page_id = item.index}, {});
        }
    };
    if (items > 0) {
        issue_reads(0);
    }
    for (uint32_t i = 0; i < items; ++i) {
        const Item item = decode(get_arg_val<uint32_t>(item_arg + i));
        const uint32_t base = scratch + (i & 1) * slot_bytes;
        noc.async_read_barrier();  // item i's reads (the only ones in flight)
        if (i + 1 < items) {
            noc.async_writes_flushed();  // item i - 1's writes have left the other slot
            issue_reads(i + 1);
        }
        if (!item.history) {
            const auto state = TensorAccessor(state_args, lane_addr(item.lane, 2));
            const uint32_t head = item.index / head_tiles, col = item.index % head_tiles;
            for (uint32_t kt = 0; kt < head_tiles; ++kt) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(base),
                    state,
                    state.get_aligned_page_size(),
                    {.offset_bytes = kt * fp32_tile_bytes},
                    {.page_id = head * head_state_tiles + kt * head_tiles + col});
            }
        } else {
            const auto history = TensorAccessor(history_args, lane_addr(item.lane, 3));
            const uint32_t old_tile = base, new_tile = base + bf16_tile_bytes, qkv_tile = base + 2 * bf16_tile_bytes;
            fused_rows::fill_words(new_tile, bf16_tile_bytes / 4, 0);
            if (selects[item.lane]) {
                for (uint32_t r = 0; r < history_rows; ++r) {
                    const uint32_t m = shift[item.lane] + r;  // window row
                    if (m < history_rows) {
                        select_row(new_tile, r, old_tile, m);
                    } else {
                        select_row(new_tile, r, qkv_tile, m - history_rows);
                    }
                }
            }
            noc.async_write(
                CoreLocalMem<uint32_t>(new_tile), history, history.get_aligned_page_size(), {}, {.page_id = item.index});
        }
    }
    noc.async_write_barrier();
}
