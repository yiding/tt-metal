// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head) item: the projection's q/k/v/z/a/b tiles, the three older conv ring slots' q/k/v tiles, the four
// taps' q/k/v tiles (tile-major: cb_s holds tile t's three slots at 3t.., cb_t its four taps at 4t.., pushed per
// tile), the head's dt_bias / neg_exp_A tiles, the lane's state tiles, and the lane's row mask; writes
// the projection's q/k/v tiles into the newest ring slot.  Tile ids (one tile row of the [1,1,rows,P] projection):
// q 4(h/3)+c, k k_tile0+4(h/3)+c, v v_tile0+4h+c, z z_tile0+4h+c, a a_tile+h/32, b b_tile+h/32 (column h%32);
// state ((lane*value_heads+h)*16 + t).  TP4 (P = 4160): k_tile0 16, v_tile0 32, z_tile0 80, a_tile 128, b_tile 129.
// Compile-time args: 0 rows; then TensorAccessorArgs of projected, slot0, slot1, slot2, tap0..tap3, dtna, norm,
// state, newest.  Named compile-time args: the device's head geometry (gdn_geometry.GDNGeometry.named_args) and
// `split`: the value-column split (W32).  split = S > 1 runs one (lane, head) item over S cores, core `part` owning
// value-column tiles [part * 4/S, (part + 1) * 4/S) of the state, v, z, the norm weight and the output; every part
// reads q / k whole.  The parts gather their read-out tiles (cb_og, 4 tiles, filled by the parts' writers) before the
// gated norm: this reader waits for S arrivals on semaphore 0 and pushes them.  One item per core when S > 1.
// Runtime args: 0 projected, 1-3 slots, 4-7 taps, 8 dtna, 9 norm, 10 state, 11 newest addresses, 12 items, then
// (lane, head) pairs; S > 1: then the part.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_scaler = 9, cb_og = 28;
constexpr uint32_t head_tiles = 4, head_state_tiles = 16, tile_columns = 32;
constexpr uint32_t split = get_named_compile_time_arg_val("split");
// W36 q/k cores: role 0 = the item computes q, k and v; role 1 = a value core (v only, the l2-normed q / k rows land
// from the q/k cores); role 2 = a q/k core (one qk head's q or k: conv + l2 norm, sent to its value heads' cores)
constexpr uint32_t role = get_named_compile_time_arg_val("role");
constexpr uint32_t col_tiles = head_tiles / split;               // value-column tiles of this core's part
constexpr uint32_t qkv_tiles = role == 2 ? head_tiles : (role == 1 ? 0 : 2 * head_tiles) + col_tiles;
constexpr uint32_t cb_qrow = 15, cb_krow = 16;
static_assert(role != 2 || split == 1, "the q/k cores run unsplit");
// the semaphore the split parts' read-out tiles land on (0 in the one-core-per-item program, 1 in the q/k-core form,
// whose semaphore 0 counts the q / k rows)
constexpr uint32_t gather_sem = get_named_compile_time_arg_val("gather_sem");
// D4 lane sharing (q/k-core form, split 1, rows L > 1): the lanes' value cores of a head split its v conv and sigmoid(z)
// tiles; 1 = off
constexpr uint32_t share = get_named_compile_time_arg_val("share");
constexpr uint32_t share_v_sem = get_named_compile_time_arg_val("share_v_sem");
constexpr uint32_t share_z_sem = get_named_compile_time_arg_val("share_z_sem");
static_assert(share == 1 || (role == 1 && split == 1), "lane sharing runs on unsplit value cores");
constexpr uint32_t cb_qkv = 11, cb_sigz = 30;
constexpr uint32_t local_state_tiles = head_tiles * col_tiles;  // state rows i, this part's columns
constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");
constexpr uint32_t qk_repeat = value_heads / get_named_compile_time_arg_val("qk_heads");  // 3 at every width
constexpr uint32_t k_tile0 = get_named_compile_time_arg_val("k_tile0");
constexpr uint32_t v_tile0 = get_named_compile_time_arg_val("v_tile0");
constexpr uint32_t z_tile0 = get_named_compile_time_arg_val("z_tile0");
constexpr uint32_t a_tile = get_named_compile_time_arg_val("a_tile");
constexpr uint32_t b_tile = get_named_compile_time_arg_val("b_tile");
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_elements = 256;
constexpr uint32_t face_bytes = 512, tap_row_bytes = 32;  // a face is 16 x 16 bf16; row 0 of a face is 32 B

constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * face_elements + (row & 15) * 16 + (col & 15);
}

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

void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    CoreLocalMem<volatile uint32_t> dst(l1_addr);
    for (uint32_t k = 0; k < words; ++k) {
        dst[k] = value;
    }
}

// element (lane, head % 32) of the reserved a and b tiles -> element (0, 0): the compute broadcasts [0, 0]
void pick_gate_elements(uint32_t lane, uint32_t gate_column) {
    const uint32_t ab_l1 = CircularBuffer(cb_ab).get_write_ptr();
    CoreLocalMem<volatile uint16_t> a_elements(ab_l1);
    CoreLocalMem<volatile uint16_t> b_elements(ab_l1 + bf16_tile_bytes);
    const uint32_t lane_element = face_element(lane, gate_column);
    a_elements[0] = a_elements[lane_element];
    b_elements[0] = b_elements[lane_element];
}

// reduce scalers (fp32, whole tiles): 1.0 for sums, 1/128 for means
void fill_scalers() {
    CircularBuffer(cb_scaler).reserve_back(2);
    const uint32_t scaler_l1 = CircularBuffer(cb_scaler).get_write_ptr();
    fill_words(scaler_l1, fp32_tile_bytes / 4, 0x3F800000u);
    fill_words(scaler_l1 + fp32_tile_bytes, fp32_tile_bytes / 4, 0x3C000000u);
    CircularBuffer(cb_scaler).push_back(2);
}

// The row mask: ones on the lane's row.
void fill_mask(uint32_t lane) {
    CircularBuffer(cb_mask).reserve_back(1);
    const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
    fill_words(mask_l1, bf16_tile_bytes / 4, 0);
    CoreLocalMem<volatile uint16_t> elements(mask_l1);
    const uint32_t left = face_element(lane, 0);
    for (uint32_t c = 0; c < 16; ++c) {
        elements[left + c] = 0x3F80;
        elements[left + face_elements + c] = 0x3F80;
    }
    CircularBuffer(cb_mask).push_back(1);
}

// The L1 bases of an item's conv inputs: P, S and T reserved for the whole item.
struct ConvInputs {
    uint32_t projected;  // cb_p: the 12 projection q/k/v tiles
    uint32_t slots;      // cb_s: three older ring slots per tile, tile-major
    uint32_t taps;       // cb_t: four taps per tile, tile-major
};

// Issues (without a barrier) tile `tile`'s conv input group: page `page` of the projection, of the three older ring
// slots and of the four taps.
template <
    typename Projected,
    typename Slot0,
    typename Slot1,
    typename Slot2,
    typename Tap0,
    typename Tap1,
    typename Tap2,
    typename Tap3>
void read_conv_group(
    uint32_t page,
    uint32_t tile,
    const ConvInputs& conv_l1,
    const Projected& projected,
    const Slot0& slot0,
    const Slot1& slot1,
    const Slot2& slot2,
    const Tap0& tap0,
    const Tap1& tap1,
    const Tap2& tap2,
    const Tap3& tap3) {
    const Noc noc;
    const CoreLocalMem<uint32_t> projected_l1(conv_l1.projected), slots_l1(conv_l1.slots), taps_l1(conv_l1.taps);
    noc.async_read(
        projected,
        projected_l1,
        projected.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = tile * bf16_tile_bytes});
    noc.async_read(
        slot0,
        slots_l1,
        slot0.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (3 * tile + 0) * bf16_tile_bytes});
    noc.async_read(
        slot1,
        slots_l1,
        slot1.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (3 * tile + 1) * bf16_tile_bytes});
    noc.async_read(
        slot2,
        slots_l1,
        slot2.get_aligned_page_size(),
        {.page_id = page},
        {.offset_bytes = (3 * tile + 2) * bf16_tile_bytes});
    // the taps: only row 0 of each tap tile is read (the conv broadcasts row 0: mul_tiles_bcast_rows), its two
    // 16-element halves at the tile's face 0 and face 1 (W36: 64 B instead of the whole 2 KB tile, four of each
    // group's eight reads)
    const uint32_t tap_offsets[4] = {4 * tile * bf16_tile_bytes, (4 * tile + 1) * bf16_tile_bytes,
                                     (4 * tile + 2) * bf16_tile_bytes, (4 * tile + 3) * bf16_tile_bytes};
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t face = half * face_bytes;
        noc.async_read(tap0, taps_l1, tap_row_bytes, {.page_id = page, .offset_bytes = face}, {.offset_bytes = tap_offsets[0] + face});
        noc.async_read(tap1, taps_l1, tap_row_bytes, {.page_id = page, .offset_bytes = face}, {.offset_bytes = tap_offsets[1] + face});
        noc.async_read(tap2, taps_l1, tap_row_bytes, {.page_id = page, .offset_bytes = face}, {.offset_bytes = tap_offsets[2] + face});
        noc.async_read(tap3, taps_l1, tap_row_bytes, {.page_id = page, .offset_bytes = face}, {.offset_bytes = tap_offsets[3] + face});
    }
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t projected_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap3_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t dtna_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t norm_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t newest_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);

    constexpr auto projected_args = TensorAccessorArgs<1>();
    constexpr auto slot0_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto slot1_args = TensorAccessorArgs<slot0_args.next_compile_time_args_offset()>();
    constexpr auto slot2_args = TensorAccessorArgs<slot1_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<slot2_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto newest_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto slot0 = TensorAccessor(slot0_args, slot0_addr);
    const auto slot1 = TensorAccessor(slot1_args, slot1_addr);
    const auto slot2 = TensorAccessor(slot2_args, slot2_addr);
    const auto tap0 = TensorAccessor(tap0_args, tap0_addr);
    const auto tap1 = TensorAccessor(tap1_args, tap1_addr);
    const auto tap2 = TensorAccessor(tap2_args, tap2_addr);
    const auto tap3 = TensorAccessor(tap3_args, tap3_addr);
    const auto dtna = TensorAccessor(dtna_args, dtna_addr);
    const auto norm = TensorAccessor(norm_args, norm_addr);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto newest = TensorAccessor(newest_args, newest_addr);

    const Noc noc;

    if constexpr (role != 0) {
        // D4: a q/k-form core (one unit) lands its reads in the order its compute uses them, each batch behind one
        // barrier: (role 1) the a / b tiles and gate constants first (the compute's gates run while the rest lands),
        // then the conv groups (role 1: its v columns and the norm weight; role 2: the four q or k tiles), then
        // (role 1) the z and state tiles, the row mask, the scalers (off the critical path: the compute waits for
        // them at the l2 / gated norm), the q / k rows, and at split S > 1 the parts' gathered read-out (semaphore
        // gather_sem).  Lane sharing (`share` = L > 1 lanes, split 1): the L value cores of a head each convolve and
        // gate only their own v / z tiles (t % L == lane) and their writers send them to all L cores' cb_qkv / cb_sigz
        // (semaphores share_v_sem / share_z_sem, L arrivals each).
        // Role 1 args: lane, head, then at S > 1 the part (and the parts' NoC (x, y), the writer's); at L > 1 the own
        // tile count and four own tile slots (and the L cores' NoC (x, y), the writer's).
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);  // role 2: the qk head
        const uint32_t col0 = split > 1 ? get_arg_val<uint32_t>(arg) * col_tiles : 0;
        // the v / z tiles this core convolves / gates: all its columns, or at L > 1 its own share
        const uint32_t own_tiles = share > 1 ? get_arg_val<uint32_t>(arg) : qkv_tiles;
        uint32_t own[qkv_tiles];
        for (uint32_t c = 0; c < own_tiles; ++c) {
            own[c] = share > 1 ? get_arg_val<uint32_t>(arg + 1 + c) : col0 + c;
        }
        uint32_t qkv_pages[qkv_tiles];
        for (uint32_t c = 0; c < own_tiles; ++c) {
            if constexpr (role == 2) {
                qkv_pages[c] = (get_arg_val<uint32_t>(arg) ? k_tile0 : 0) + head * head_tiles + c;  // 0 q, 1 k
            } else {
                qkv_pages[c] = v_tile0 + head * head_tiles + own[c];
            }
        }
        // a and b take whole tiles each (two at TP1's 48 heads): head h is column h % 32 of tile h / 32
        const uint32_t gate_tile = head / tile_columns, gate_column = head % tile_columns;
        if constexpr (role == 1) {
            const uint32_t ab_pages[2] = {a_tile + gate_tile, b_tile + gate_tile};
            read_pages(cb_ab, projected, ab_pages, 2, bf16_tile_bytes);
            const uint32_t dtna_pages[2] = {head, value_heads + head};
            read_pages(cb_dtna, dtna, dtna_pages, 2, fp32_tile_bytes);
            noc.async_read_barrier();
            pick_gate_elements(lane, gate_column);
            CircularBuffer(cb_ab).push_back(2);
            CircularBuffer(cb_dtna).push_back(2);
        }
        CircularBuffer(cb_p).reserve_back(own_tiles);
        CircularBuffer(cb_s).reserve_back(3 * own_tiles);
        CircularBuffer(cb_t).reserve_back(4 * own_tiles);
        const ConvInputs conv_l1 = {
            .projected = CircularBuffer(cb_p).get_write_ptr(),
            .slots = CircularBuffer(cb_s).get_write_ptr(),
            .taps = CircularBuffer(cb_t).get_write_ptr()};
        for (uint32_t t = 0; t < own_tiles; ++t) {
            read_conv_group(qkv_pages[t], t, conv_l1, projected, slot0, slot1, slot2, tap0, tap1, tap2, tap3);
        }
        if constexpr (role == 1) {
            uint32_t norm_pages[col_tiles];
            for (uint32_t c = 0; c < col_tiles; ++c) {
                norm_pages[c] = col0 + c;
            }
            read_pages(cb_w, norm, norm_pages, col_tiles, bf16_tile_bytes);
        }
        noc.async_read_barrier();
        for (uint32_t t = 0; t < own_tiles; ++t) {
            noc.async_write(
                CoreLocalMem<uint32_t>(conv_l1.projected),
                newest,
                newest.get_aligned_page_size(),
                {.offset_bytes = t * bf16_tile_bytes},
                {.page_id = qkv_pages[t]});
        }
        CircularBuffer(cb_p).push_back(own_tiles);
        CircularBuffer(cb_s).push_back(3 * own_tiles);
        CircularBuffer(cb_t).push_back(4 * own_tiles);
        if constexpr (role == 2) {
            fill_scalers();  // the l2 norm's (the compute's conv runs meanwhile)
        }
        if constexpr (role == 1) {
            CircularBuffer(cb_w).push_back(col_tiles);
            uint32_t z_pages[col_tiles];
            uint32_t state_pages[local_state_tiles];
            for (uint32_t c = 0; c < own_tiles; ++c) {
                z_pages[c] = z_tile0 + head * head_tiles + own[c];
            }
            // local state tile i * col_tiles + c = the head's tile (row i, column col0 + c)
            for (uint32_t i = 0; i < head_tiles; ++i) {
                for (uint32_t c = 0; c < col_tiles; ++c) {
                    state_pages[i * col_tiles + c] =
                        (lane * value_heads + head) * head_state_tiles + i * head_tiles + col0 + c;
                }
            }
            read_pages(cb_z, projected, z_pages, own_tiles, bf16_tile_bytes);
            read_pages(cb_state, state, state_pages, local_state_tiles, fp32_tile_bytes);
            fill_mask(lane);
            noc.async_read_barrier();
            CircularBuffer(cb_z).push_back(own_tiles);
            CircularBuffer(cb_state).push_back(local_state_tiles);
            fill_scalers();  // the gated norm's
            if constexpr (share > 1) {
                // every lane's convolved v tiles (bf16) land in cb_qkv at their column from the head's L cores
                CircularBuffer(cb_qkv).reserve_back(head_tiles);
                Semaphore<> shared_v(share_v_sem);
                shared_v.wait(share);
                CircularBuffer(cb_qkv).push_back(head_tiles);
            }
            // the l2-normed q and k rows (fp32) land in cb_qrow / cb_krow from the item's two q/k cores
            CircularBuffer(cb_qrow).reserve_back(head_tiles);
            CircularBuffer(cb_krow).reserve_back(head_tiles);
            Semaphore<> landed(0);
            landed.wait(2);
            CircularBuffer(cb_qrow).push_back(head_tiles);
            CircularBuffer(cb_krow).push_back(head_tiles);
            if constexpr (share > 1) {
                // and the sigmoid(z) tiles (fp32) in cb_sigz
                CircularBuffer(cb_sigz).reserve_back(head_tiles);
                Semaphore<> shared_z(share_z_sem);
                shared_z.wait(share);
                CircularBuffer(cb_sigz).push_back(head_tiles);
            }
            if constexpr (split > 1) {
                // the parts' read-out tiles land in cb_og (part p at tiles [p * col_tiles, ...)) from their writers
                CircularBuffer(cb_og).reserve_back(head_tiles);
                Semaphore<> gathered(gather_sem);
                gathered.wait(split);
                CircularBuffer(cb_og).push_back(head_tiles);
            }
        }
        noc.async_write_barrier();
        return;
    }

    // S > 1: one item per core, its part after the pair
    const uint32_t part = split > 1 ? get_arg_val<uint32_t>(arg + 2 * items) : 0;
    const uint32_t col0 = part * col_tiles;
    if constexpr (role != 2) {
        uint32_t norm_pages[col_tiles];
        for (uint32_t c = 0; c < col_tiles; ++c) {
            norm_pages[c] = col0 + c;
        }
        read_pages(cb_w, norm, norm_pages, col_tiles, bf16_tile_bytes);
        noc.async_read_barrier();
        CircularBuffer(cb_w).push_back(col_tiles);
    }
    {
        // reduce scalers (fp32, whole tiles): 1.0 for sums, 1/128 for means
        CircularBuffer(cb_scaler).reserve_back(2);
        const uint32_t scaler_l1 = CircularBuffer(cb_scaler).get_write_ptr();
        fill_words(scaler_l1, fp32_tile_bytes / 4, 0x3F800000u);
        fill_words(scaler_l1 + fp32_tile_bytes, fp32_tile_bytes / 4, 0x3C000000u);
        CircularBuffer(cb_scaler).push_back(2);
    }

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);  // role 2: the qk head
        const uint32_t qk_head = role == 2 ? head : head / qk_repeat;

        uint32_t qkv_pages[qkv_tiles];
        if constexpr (role == 2) {
            const uint32_t which = get_arg_val<uint32_t>(arg++);  // 0 q, 1 k
            for (uint32_t c = 0; c < head_tiles; ++c) {
                qkv_pages[c] = (which ? k_tile0 : 0) + qk_head * head_tiles + c;
            }
        } else {
            constexpr uint32_t v0 = role == 1 ? 0 : 2 * head_tiles;
            if constexpr (role == 0) {
                for (uint32_t c = 0; c < head_tiles; ++c) {
                    qkv_pages[c] = qk_head * head_tiles + c;
                    qkv_pages[head_tiles + c] = k_tile0 + qk_head * head_tiles + c;
                }
            }
            for (uint32_t c = 0; c < col_tiles; ++c) {
                qkv_pages[v0 + c] = v_tile0 + head * head_tiles + col0 + c;
            }
        }
        noc.async_write_barrier();  // the previous item's newest-slot writes have left the cb_p slot
        // The conv inputs go out per output tile t (P[t], the three slots' tile t at cb_s 3t.., the four taps' tile t
        // at cb_t 4t..) with one group of reads in flight ahead of each barrier, so the conv starts after one group.
        // The L1 bases are taken once: the per-tile pushes below move the CBs' write pointers.
        CircularBuffer(cb_p).reserve_back(qkv_tiles);
        CircularBuffer(cb_s).reserve_back(3 * qkv_tiles);
        CircularBuffer(cb_t).reserve_back(4 * qkv_tiles);
        const ConvInputs conv_l1 = {
            .projected = CircularBuffer(cb_p).get_write_ptr(),
            .slots = CircularBuffer(cb_s).get_write_ptr(),
            .taps = CircularBuffer(cb_t).get_write_ptr()};
        {
            read_conv_group(qkv_pages[0], 0, conv_l1, projected, slot0, slot1, slot2, tap0, tap1, tap2, tap3);
            for (uint32_t t = 0; t < qkv_tiles; ++t) {
                if (t + 1 < qkv_tiles) {
                    read_conv_group(
                        qkv_pages[t + 1], t + 1, conv_l1, projected, slot0, slot1, slot2, tap0, tap1, tap2, tap3);
                }
                noc.async_read_barrier();  // groups <= t + 1 landed; group t goes to the compute, P[t] to the newest slot
                noc.async_write(
                    CoreLocalMem<uint32_t>(conv_l1.projected),
                    newest,
                    newest.get_aligned_page_size(),
                    {.offset_bytes = t * bf16_tile_bytes},
                    {.page_id = qkv_pages[t]});
                CircularBuffer(cb_p).push_back(1);
                CircularBuffer(cb_s).push_back(3);
                CircularBuffer(cb_t).push_back(4);
            }
        }

        if constexpr (role == 2) {
            continue;
        }
        uint32_t z_pages[col_tiles];
        for (uint32_t c = 0; c < col_tiles; ++c) {
            z_pages[c] = z_tile0 + head * head_tiles + col0 + c;
        }
        read_pages(cb_z, projected, z_pages, col_tiles, bf16_tile_bytes);
        // a and b take whole tiles each (two at TP1's 48 heads): head h is column h % 32 of tile h / 32
        const uint32_t gate_tile = head / tile_columns, gate_column = head % tile_columns;
        const uint32_t ab_pages[2] = {a_tile + gate_tile, b_tile + gate_tile};
        read_pages(cb_ab, projected, ab_pages, 2, bf16_tile_bytes);
        const uint32_t dtna_pages[2] = {head, value_heads + head};
        read_pages(cb_dtna, dtna, dtna_pages, 2, fp32_tile_bytes);
        // local state tile i * col_tiles + c = the head's tile (row i, column col0 + c)
        uint32_t state_pages[local_state_tiles];
        for (uint32_t i = 0; i < head_tiles; ++i) {
            for (uint32_t c = 0; c < col_tiles; ++c) {
                state_pages[i * col_tiles + c] = (lane * value_heads + head) * head_state_tiles + i * head_tiles + col0 + c;
            }
        }
        read_pages(cb_state, state, state_pages, local_state_tiles, fp32_tile_bytes);
        noc.async_read_barrier();
        {
            // element (lane, head % 32) of the a and b tiles -> element (0, 0): the compute broadcasts [0, 0]
            const uint32_t ab_l1 = CircularBuffer(cb_ab).get_write_ptr();
            CoreLocalMem<volatile uint16_t> a_elements(ab_l1);
            CoreLocalMem<volatile uint16_t> b_elements(ab_l1 + bf16_tile_bytes);
            const uint32_t lane_element = face_element(lane, gate_column);
            a_elements[0] = a_elements[lane_element];
            b_elements[0] = b_elements[lane_element];
        }
        CircularBuffer(cb_z).push_back(col_tiles);
        CircularBuffer(cb_ab).push_back(2);
        CircularBuffer(cb_dtna).push_back(2);
        CircularBuffer(cb_state).push_back(local_state_tiles);

        CircularBuffer(cb_mask).reserve_back(1);
        {
            const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
            fill_words(mask_l1, bf16_tile_bytes / 4, 0);
            CoreLocalMem<volatile uint16_t> elements(mask_l1);
            const uint32_t left = face_element(lane, 0);
            for (uint32_t c = 0; c < 16; ++c) {
                elements[left + c] = 0x3F80;
                elements[left + face_elements + c] = 0x3F80;
            }
        }
        CircularBuffer(cb_mask).push_back(1);
        if constexpr (role == 1) {
            // the l2-normed q and k rows (fp32) land in cb_qrow / cb_krow from the item's two q/k cores
            CircularBuffer(cb_qrow).reserve_back(head_tiles);
            CircularBuffer(cb_krow).reserve_back(head_tiles);
            Semaphore<> landed(0);
            landed.wait(2);
            CircularBuffer(cb_qrow).push_back(head_tiles);
            CircularBuffer(cb_krow).push_back(head_tiles);
        }
        if constexpr (split > 1) {
            // the parts' read-out tiles land in cb_og (part p at tiles [p * col_tiles, ...)) from their writers
            CircularBuffer(cb_og).reserve_back(head_tiles);
            Semaphore<> landed(gather_sem);
            landed.wait(split);
            CircularBuffer(cb_og).push_back(head_tiles);
        }
    }
    noc.async_write_barrier();
}
