// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Group B writer.
//   * A z unit (kind gate_tiles + hv: 1..12 at TP4, value head hv) writes cb_sig's four bf16 tiles to `sig`
//     [1, 1, T, 1536] token-major, page c * 48 + 4 hv + d (the same page map as `v`); sig takes no row mask, as in
//     the chain.
//   * An a/b unit (kind j < gate_tiles: kind 0 alone at TP4) turns the fp32 beta and g tiles of gate tile j (tokens
//     down the rows, heads 32 j + column across the columns) into the prims' [12, NC, 32, 1] form: head h's 32 values
//     go into column 0 of a zeroed scratch tile (cb_col, restored after each page) written to page h * NC + c. Rows
//     at or past `rows` stay exact zeros, the +0 of the chain's fp32 row-mask multiply.
// (TP4 numbers; the named compile-time args give the device's: value_heads, value_tiles, gate_tiles.)
// GDN_TOKEN_MAJOR_GATES (the slab form, gdn_slab_rows): beta_c / g_c are the token-major [1, T, value_heads] fp32
// tensors chunk_gated_delta_rule takes (`g` / `beta`), so an a/b unit writes its two tiles as they are, to page
// c * gate_tiles + j; rows at or past `rows` are zeroed in place first (the +0 of the chain's row-mask multiply).
//
// Compile-time args: 0 chunks (NC); then TensorAccessorArgs of beta_c, g_c, sig.  Runtime args: 0 beta_c, 1 g_c,
// 2 sig addresses, 3 rows, 4 units, then (tile row, kind) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#ifdef GDN_ROWS_WORD
#include "rows_word.h"
#endif

namespace {
constexpr uint32_t cb_beta = 23, cb_g = 24, cb_sig = 25, cb_col = 26;
constexpr uint32_t head_tiles = 4;
constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");  // 12
constexpr uint32_t value_tiles = get_named_compile_time_arg_val("value_tiles");  // 48
constexpr uint32_t gate_tiles = get_named_compile_time_arg_val("gate_tiles");    // 1 (2 at TP1)
constexpr uint32_t tile_rows = 32, face_elements = 256, face_columns = 16, bf16_tile_bytes = 2048,
                   fp32_tile_bytes = 4096;

constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * face_elements + (row & 15) * face_columns + (col & 15);
}

void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    CoreLocalMem<volatile uint32_t> dst(l1_addr);
    for (uint32_t k = 0; k < words; ++k) {
        dst[k] = value;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t chunks = get_compile_time_arg_val(0);
    constexpr auto beta_args = TensorAccessorArgs<1>();
    constexpr auto g_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    constexpr auto sig_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t beta_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t sig_addr = get_arg_val<uint32_t>(2);
#ifdef GDN_ROWS_WORD
    constexpr auto rows_args = TensorAccessorArgs<sig_args.next_compile_time_args_offset()>();
    const uint32_t rows = gdn_rows_word::read(TensorAccessor(rows_args, get_arg_val<uint32_t>(3)), 1);
#else
    const uint32_t rows = get_arg_val<uint32_t>(3);
#endif
    const uint32_t units = get_arg_val<uint32_t>(4);
    uint32_t arg = 5;

    const auto beta_c = TensorAccessor(beta_args, beta_addr);
    const auto g_c = TensorAccessor(g_args, g_addr);
    const auto sig = TensorAccessor(sig_args, sig_addr);
    const Noc noc;

    const uint32_t last_chunk = (rows - 1) / tile_rows;
    const uint32_t partial = rows % tile_rows;
    // The column scratch: never pushed or popped, so its write pointer is stable for the whole kernel.
    const uint32_t scratch = CircularBuffer(cb_col).get_write_ptr();
    fill_words(scratch, fp32_tile_bytes / 4, 0);

    for (uint32_t unit = 0; unit < units; ++unit) {
        const uint32_t chunk = get_arg_val<uint32_t>(arg++);
        const uint32_t kind = get_arg_val<uint32_t>(arg++);
        const uint32_t keep = chunk > last_chunk ? 0 : (chunk == last_chunk && partial != 0 ? partial : tile_rows);

#ifdef GDN_TOKEN_MAJOR_GATES
        if (kind < gate_tiles) {
            CircularBuffer(cb_beta).wait_front(1);
            CircularBuffer(cb_g).wait_front(1);
            const uint32_t sources[2] = {CircularBuffer(cb_beta).get_read_ptr(), CircularBuffer(cb_g).get_read_ptr()};
            const uint32_t page = chunk * gate_tiles + kind;
            for (uint32_t which = 0; which < 2; ++which) {
                const CoreLocalMem<volatile uint32_t> source(sources[which]);
                for (uint32_t row = keep; row < tile_rows; ++row) {
                    for (uint32_t col = 0; col < tile_rows; ++col) {
                        source[face_element(row, col)] = 0;
                    }
                }
                const auto& gate = which == 0 ? beta_c : g_c;
                noc.async_write(source, gate, gate.get_aligned_page_size(), {}, {.page_id = page});
            }
            noc.async_write_barrier();
            CircularBuffer(cb_beta).pop_front(1);
            CircularBuffer(cb_g).pop_front(1);
            continue;
        }
#endif
        if (kind < gate_tiles) {
            CircularBuffer(cb_beta).wait_front(1);
            CircularBuffer(cb_g).wait_front(1);
            const uint32_t sources[2] = {CircularBuffer(cb_beta).get_read_ptr(), CircularBuffer(cb_g).get_read_ptr()};
            const CoreLocalMem<volatile uint32_t> column(scratch);
            // the heads of this gate tile: 32 kind .. 32 kind + 31, cut at the device's value heads
            const uint32_t first_head = kind * tile_rows;
            const uint32_t end_head = first_head + tile_rows < value_heads ? first_head + tile_rows : value_heads;
            for (uint32_t which = 0; which < 2; ++which) {
                const CoreLocalMem<volatile uint32_t> source(sources[which]);
                const auto& gate = which == 0 ? beta_c : g_c;
                for (uint32_t head = first_head; head < end_head; ++head) {
                    for (uint32_t row = 0; row < keep; ++row) {
                        column[face_element(row, 0)] = source[face_element(row, head - first_head)];
                    }
                    const uint32_t page = head * chunks + chunk;
                    noc.async_write(column, gate, gate.get_aligned_page_size(), {}, {.page_id = page});
                    noc.async_write_barrier();
                    for (uint32_t row = 0; row < keep; ++row) {
                        column[face_element(row, 0)] = 0;
                    }
                }
            }
            CircularBuffer(cb_beta).pop_front(1);
            CircularBuffer(cb_g).pop_front(1);
        } else {
            const uint32_t head = kind - gate_tiles;
            CircularBuffer(cb_sig).wait_front(head_tiles);
            // sig carries no row mask: the chain's z sigmoid has none
            for (uint32_t d = 0; d < head_tiles; ++d) {
                noc.async_write(
                    CircularBuffer(cb_sig),
                    sig,
                    sig.get_aligned_page_size(),
                    {.offset_bytes = d * bf16_tile_bytes},
                    {.page_id = chunk * value_tiles + head * head_tiles + d});
            }
            noc.async_write_barrier();
            CircularBuffer(cb_sig).pop_front(head_tiles);
        }
    }
}
