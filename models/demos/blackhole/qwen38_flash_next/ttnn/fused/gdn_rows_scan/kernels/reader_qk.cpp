// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The q/k-core form of the verify rows (G3, D4's gdn_step structure): one reader for both roles.
// Role 1, a value core (value head, column block): the a / b tiles and gate constants first (the compute's gates run
// while the rest lands), then the item's own v conv tiles (slots as shifted windows of [history rows 0..2 |
// projection rows], as reader.cpp), its own z and norm-weight tiles, the state, the row masks; then each row's gate
// tiles replicated from cb_gall (as reader.cpp); then the l2-normed k rows and k columns (semaphore 1) and q rows
// (semaphore 2) that the item's q/k core wrote into cb_krow / cb_kcol / cb_qrow at this core's CB addresses.
// Role 2, a q/k core (one qk head): its k conv tiles, then its q conv tiles (`which`: 0 q, 1 k, 2 both, k first).
// Compile-time args: 0 rows, 1 block_tiles; TensorAccessorArgs of projected, history, tap0..tap3, dtna, norm, state;
// named: the head geometry and `role`. Runtime args: 0 projected, 1 history, 2-5 taps, 6 dtna, 7 norm, 8 state
// addresses; role 1: 9 head, 10 block; role 2: 9 qk head, 10 which.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/row_mask.h"
#include "../../kernels/gdn_zone.h"

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_gall = 13, cb_qrow = 15, cb_krow = 16, cb_kcol = 17, cb_beta = 18, cb_decay = 19;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
constexpr uint32_t role = get_named_compile_time_arg_val("role");
constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");
constexpr uint32_t head_tiles = 4, tile_columns = 32;
constexpr uint32_t block_state_tiles = head_tiles * block_tiles, history_rows = 3;
constexpr uint32_t k_tile0 = get_named_compile_time_arg_val("k_tile0");
constexpr uint32_t v_tile0 = get_named_compile_time_arg_val("v_tile0");
constexpr uint32_t z_tile0 = get_named_compile_time_arg_val("z_tile0");
constexpr uint32_t a_tile = get_named_compile_time_arg_val("a_tile");
constexpr uint32_t b_tile = get_named_compile_time_arg_val("b_tile");
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;
constexpr uint32_t face_bytes = fused_rows::face_bytes, half_row_bytes = fused_rows::half_row_bytes, face_rows = 16;
constexpr uint32_t k_sem = 1, q_sem = 2;
static_assert(role == 1 || role == 2, "the q/k form's reader serves value cores (1) and q/k cores (2)");

// Reserves `count` pages of `cb` and reads page page_ids[t] of `tensor` into page t; the caller barriers and pushes.
template <typename Accessor>
void read_pages(uint32_t cb_id, const Accessor& tensor, const uint32_t* page_ids, uint32_t count, uint32_t page_bytes) {
    const Noc noc;
    CircularBuffer cb(cb_id);
    cb.reserve_back(count);
    for (uint32_t t = 0; t < count; ++t) {
        noc.async_read(
            tensor, cb, tensor.get_aligned_page_size(), {.page_id = page_ids[t]}, {.offset_bytes = t * page_bytes});
    }
}

// Fill one fp32 tile (1024 words) with `value`: RISC word stores, eight per iteration.
inline void fill_tile_words(uint32_t l1_addr, uint32_t value) {
    CoreLocalMem<volatile uint32_t> words(l1_addr);
    for (uint32_t k = 0; k < fp32_tile_bytes / 4; k += 8) {
        words[k] = value;
        words[k + 1] = value;
        words[k + 2] = value;
        words[k + 3] = value;
        words[k + 4] = value;
        words[k + 5] = value;
        words[k + 6] = value;
        words[k + 7] = value;
    }
}

// L1 -> L1 copy on the NoC (asynchronous; a read barrier lands it).
inline void local_copy(uint32_t dst_addr, uint32_t src_addr, uint32_t bytes) {
    const Noc noc;
    noc.async_read(CoreLocalMem<uint32_t>(src_addr), CoreLocalMem<uint32_t>(dst_addr), bytes, {}, {});
}

// slot_i (i = 0, 1, 2) of one column tile: rows shift..31 (shift = 3 - i) <- projection rows 0..31-shift, rows
// 0..shift-1 <- history rows 3-shift..2. The history tile is read whole into slot 0; slots 1 and 2 take their history
// rows from slot 0's rows 0..2, which the shift never overwrites. Tile rows are 32-byte pieces in two faces per 16-row
// block.
inline void assemble_slots(uint32_t projected_tile, uint32_t slot0_tile) {
    for (uint32_t i = 0; i < history_rows; ++i) {
        const uint32_t shift = history_rows - i;
        const uint32_t dst_tile = slot0_tile + i * bf16_tile_bytes;
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t top = f * face_bytes, bottom = (2 + f) * face_bytes;
            // rows shift..15 <- projection rows 0..15-shift
            local_copy(
                dst_tile + top + shift * half_row_bytes, projected_tile + top, (face_rows - shift) * half_row_bytes);
            // rows 16..15+shift <- projection rows 16-shift..15; rows 16+shift..31 <- projection rows 16..31-shift
            local_copy(
                dst_tile + bottom, projected_tile + top + (face_rows - shift) * half_row_bytes, shift * half_row_bytes);
            local_copy(
                dst_tile + bottom + shift * half_row_bytes,
                projected_tile + bottom,
                (face_rows - shift) * half_row_bytes);
            if (i > 0) {  // rows 0..shift-1 <- history rows 3-shift..2 (slot 0's rows 3-shift..2)
                local_copy(
                    dst_tile + top, slot0_tile + top + (history_rows - shift) * half_row_bytes, shift * half_row_bytes);
            }
        }
    }
}

// The L1 bases of an item's conv inputs: P, S and T reserved for the whole item.
struct ConvInputs {
    uint32_t projected;  // cb_p: conv_tiles projection tiles
    uint32_t slots;      // cb_s: three slots per tile, tile-major
    uint32_t taps;       // cb_t: four taps per tile, tile-major
};

// Issues (without a barrier) tile `tile`'s conv input reads: the projection tile and the four taps at page `page`, the
// history tile at `history_page` as slot 0.
template <typename Projected, typename History, typename Tap0, typename Tap1, typename Tap2, typename Tap3>
void read_conv_tile(
    uint32_t page,
    uint32_t history_page,
    uint32_t tile,
    const ConvInputs& l1,
    const Projected& projected,
    const History& history,
    const Tap0& tap0,
    const Tap1& tap1,
    const Tap2& tap2,
    const Tap3& tap3) {
    const Noc noc;
    const CoreLocalMem<uint32_t> projected_l1(l1.projected), slots_l1(l1.slots), taps_l1(l1.taps);
    noc.async_read(
        projected,
        projected_l1,
        projected.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = tile * bf16_tile_bytes});
    noc.async_read(
        history,
        slots_l1,
        history.get_aligned_page_size(),
        {.page_id = history_page},
        {.offset_bytes = 3 * tile * bf16_tile_bytes});
    noc.async_read(
        tap0,
        taps_l1,
        tap0.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 0) * bf16_tile_bytes});
    noc.async_read(
        tap1,
        taps_l1,
        tap1.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 1) * bf16_tile_bytes});
    noc.async_read(
        tap2,
        taps_l1,
        tap2.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 2) * bf16_tile_bytes});
    noc.async_read(
        tap3,
        taps_l1,
        tap3.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (4 * tile + 3) * bf16_tile_bytes});
}

// The conv inputs of `count` tiles at pages pages[0..count) (projection, history slot 0, four taps), pushed tile by
// tile with the next tile's reads in flight (as reader.cpp's item loop).
template <typename Projected, typename History, typename Tap0, typename Tap1, typename Tap2, typename Tap3>
void conv_inputs(
    const uint32_t* pages,
    uint32_t count,
    const Projected& projected,
    const History& history,
    const Tap0& tap0,
    const Tap1& tap1,
    const Tap2& tap2,
    const Tap3& tap3) {
    const Noc noc;
    CircularBuffer(cb_p).reserve_back(count);
    CircularBuffer(cb_s).reserve_back(3 * count);
    CircularBuffer(cb_t).reserve_back(4 * count);
    const ConvInputs l1 = {
        .projected = CircularBuffer(cb_p).get_write_ptr(),
        .slots = CircularBuffer(cb_s).get_write_ptr(),
        .taps = CircularBuffer(cb_t).get_write_ptr()};
    read_conv_tile(pages[0], pages[0], 0, l1, projected, history, tap0, tap1, tap2, tap3);
    noc.async_read_barrier();
    for (uint32_t t = 0; t < count; ++t) {
        if (t + 1 < count) {
            read_conv_tile(pages[t + 1], pages[t + 1], t + 1, l1, projected, history, tap0, tap1, tap2, tap3);
        }
        assemble_slots(l1.projected + t * bf16_tile_bytes, l1.slots + (3 * t) * bf16_tile_bytes);
        noc.async_read_barrier();
        CircularBuffer(cb_p).push_back(1);
        CircularBuffer(cb_s).push_back(3);
        CircularBuffer(cb_t).push_back(4);
    }
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t projected_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t history_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap3_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t dtna_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t norm_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t head = get_arg_val<uint32_t>(arg++);  // role 2: the qk head
    const uint32_t block = get_arg_val<uint32_t>(arg++);  // role 2: which (0 q, 1 k, 2 k then q)

    constexpr auto projected_args = TensorAccessorArgs<2>();
    constexpr auto history_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();

    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto history = TensorAccessor(history_args, history_addr);
    const auto tap0 = TensorAccessor(tap0_args, tap0_addr);
    const auto tap1 = TensorAccessor(tap1_args, tap1_addr);
    const auto tap2 = TensorAccessor(tap2_args, tap2_addr);
    const auto tap3 = TensorAccessor(tap3_args, tap3_addr);
    const auto dtna = TensorAccessor(dtna_args, dtna_addr);
    const auto norm = TensorAccessor(norm_args, norm_addr);
    const auto state = TensorAccessor(state_args, state_addr);
    const Noc noc;

    if constexpr (role == 2) {
        const uint32_t qk_head = head, which = block;
        uint32_t pages[head_tiles];
        if (which != 0) {
            GZONE("rd-k");
            for (uint32_t c = 0; c < head_tiles; ++c) {
                pages[c] = k_tile0 + qk_head * head_tiles + c;
            }
            conv_inputs(pages, head_tiles, projected, history, tap0, tap1, tap2, tap3);
        }
        if (which != 1) {
            GZONE("rd-q");
            for (uint32_t c = 0; c < head_tiles; ++c) {
                pages[c] = qk_head * head_tiles + c;
            }
            conv_inputs(pages, head_tiles, projected, history, tap0, tap1, tap2, tap3);
        }
        return;
    }

    // role 1: a value core
    {
        GZONE("rd-ab");
        const uint32_t gate_tile = head / tile_columns;
        CircularBuffer(cb_ab).reserve_back(2);
        noc.async_read(
            projected,
            CircularBuffer(cb_ab),
            projected.get_aligned_page_size(),
            {.page_id = a_tile + gate_tile},
            {.offset_bytes = 0});
        noc.async_read(
            projected,
            CircularBuffer(cb_ab),
            projected.get_aligned_page_size(),
            {.page_id = b_tile + gate_tile},
            {.offset_bytes = bf16_tile_bytes});
        const uint32_t dtna_pages[2] = {head, value_heads + head};
        read_pages(cb_dtna, dtna, dtna_pages, 2, fp32_tile_bytes);
        noc.async_read_barrier();
        CircularBuffer(cb_ab).push_back(2);
        CircularBuffer(cb_dtna).push_back(2);
    }
    {
        GZONE("rd-conv");
        uint32_t pages[head_tiles];
        for (uint32_t c = 0; c < block_tiles; ++c) {
            pages[c] = v_tile0 + head * head_tiles + block * block_tiles + c;
        }
        conv_inputs(pages, block_tiles, projected, history, tap0, tap1, tap2, tap3);
    }
    {
        GZONE("rd-rest");
        // the item's own z and norm-weight column tiles (the gated norm runs on its own columns), the state
        uint32_t own_pages[head_tiles];
        for (uint32_t c = 0; c < block_tiles; ++c) {
            own_pages[c] = z_tile0 + head * head_tiles + block * block_tiles + c;
        }
        read_pages(cb_z, projected, own_pages, block_tiles, bf16_tile_bytes);
        for (uint32_t c = 0; c < block_tiles; ++c) {
            own_pages[c] = block * block_tiles + c;
        }
        read_pages(cb_w, norm, own_pages, block_tiles, bf16_tile_bytes);
        uint32_t state_pages[block_state_tiles];
        for (uint32_t kt = 0; kt < head_tiles; ++kt) {
            for (uint32_t c = 0; c < block_tiles; ++c) {
                state_pages[kt * block_tiles + c] =
                    head * head_tiles * head_tiles + kt * head_tiles + block * block_tiles + c;
            }
        }
        read_pages(cb_state, state, state_pages, block_state_tiles, fp32_tile_bytes);
        CircularBuffer(cb_mask).reserve_back(rows);
        {
            const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
            for (uint32_t r = 0; r < rows; ++r) {
                fused_rows::one_hot_row_bf16(mask_l1 + r * bf16_tile_bytes, r);
            }
        }
        noc.async_read_barrier();
        CircularBuffer(cb_z).push_back(block_tiles);
        CircularBuffer(cb_w).push_back(block_tiles);
        CircularBuffer(cb_state).push_back(block_state_tiles);
        CircularBuffer(cb_mask).push_back(rows);
    }
    {
        GZONE("rd-gates");
        const uint32_t gate_column = head % tile_columns;
        CircularBuffer(cb_gall).wait_front(2);
        const CoreLocalMem<volatile uint32_t> gates(CircularBuffer(cb_gall).get_read_ptr());
        CircularBuffer(cb_beta).reserve_back(rows);
        CircularBuffer(cb_decay).reserve_back(rows);
        const uint32_t beta_l1 = CircularBuffer(cb_beta).get_write_ptr();
        const uint32_t decay_l1 = CircularBuffer(cb_decay).get_write_ptr();
        Semaphore<> k_landed(k_sem);
        bool k_pushed = false;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t element = fused_rows::face_element(r, gate_column);
            fill_tile_words(decay_l1 + r * fp32_tile_bytes, gates[fp32_tile_bytes / 4 + element]);
            fill_tile_words(beta_l1 + r * fp32_tile_bytes, gates[element]);
            CircularBuffer(cb_beta).push_back(1);
            CircularBuffer(cb_decay).push_back(1);
            if (r == 0) {
                // the k rows / columns land behind row 0's gates (row 0's decay runs meanwhile)
                CircularBuffer(cb_krow).reserve_back(head_tiles);
                CircularBuffer(cb_kcol).reserve_back(head_tiles);
            }
            if (!k_pushed && k_landed.value() >= 1) {
                CircularBuffer(cb_krow).push_back(head_tiles);
                CircularBuffer(cb_kcol).push_back(head_tiles);
                k_pushed = true;
            }
        }
        CircularBuffer(cb_gall).pop_front(2);
        if (!k_pushed) {
            k_landed.wait_min(1);
            CircularBuffer(cb_krow).push_back(head_tiles);
            CircularBuffer(cb_kcol).push_back(head_tiles);
        }
        k_landed.set(0);
    }
    {
        GZONE("rd-q");
        Semaphore<> q_landed(q_sem);
        CircularBuffer(cb_qrow).reserve_back(head_tiles);
        q_landed.wait_min(1);
        CircularBuffer(cb_qrow).push_back(head_tiles);
        q_landed.set(0);
    }
}
