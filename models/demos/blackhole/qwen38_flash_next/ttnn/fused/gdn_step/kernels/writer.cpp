// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head) item: the 16 new state tiles to the lane's state and the head's 4 gated tiles to the output (whole
// tiles when rows == 1, else only the lane's row of each tile).
// Compile-time args: 0 rows; then TensorAccessorArgs of state and out; named: value_heads (the device's value heads,
// 12 at TP4) and split (W32: S > 1 = this core is part `part` of an item split over S cores by value-column tiles; it
// writes its state and output columns and sends its read-out tiles (cb_oown) to every part's cb_og, raising their
// semaphore gather_sem).  Runtime args: 0 state, 1 out addresses, then items, then (lane, head) pairs; S > 1: then the
// part and the S parts' NoC (x, y).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"

namespace {
constexpr uint32_t cb_oown = 29, cb_outs = 25, cb_outg = 26, cb_og = 28;
constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");
constexpr uint32_t split = get_named_compile_time_arg_val("split");
// W36: role 2 = a q/k core: send its l2-normed q or k rows (cb_qrow, 4 fp32 tiles) to the cb_qrow / cb_krow of each
// value core of its qk head and raise their semaphore 0 (roles 0 / 1: the item's state and output, as before)
constexpr uint32_t role = get_named_compile_time_arg_val("role");
constexpr uint32_t cb_qrow = 15, cb_krow = 16;
// the parts' read-out gather semaphore (0 in the one-core-per-item program, 1 in the q/k-core form)
constexpr uint32_t gather_sem = get_named_compile_time_arg_val("gather_sem");
constexpr uint32_t head_tiles = 4, head_state_tiles = 16;
constexpr uint32_t col_tiles = head_tiles / split, local_state_tiles = head_tiles * col_tiles;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_bytes = 512, half_row_bytes = 32;
}  // namespace

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto state_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    if constexpr (role == 2) {
        // args after the item count: lane (unused), qk head, which (0 q, 1 k), the destination count, then the value
        // cores' NoC (x, y): its qk head's value heads on every lane (D4: the q / k tile holds every lane's row, so
        // one q/k core serves all lanes)
        const uint32_t which = get_arg_val<uint32_t>(arg + 2);
        const uint32_t dests = get_arg_val<uint32_t>(arg + 3);
        // every core of the program places its CBs at the same addresses: the local bases are the destinations'
        const uint32_t dest_l1 = which ? CircularBuffer(cb_krow).get_write_ptr() : CircularBuffer(cb_qrow).get_write_ptr();
        CircularBuffer(cb_qrow).wait_front(head_tiles);
        for (uint32_t d = 0; d < dests; ++d) {
            noc.async_write(
                CoreLocalMem<uint32_t>(CircularBuffer(cb_qrow).get_read_ptr()),
                UnicastEndpoint{},
                head_tiles * fp32_tile_bytes,
                {},
                {.noc_x = get_arg_val<uint32_t>(arg + 4 + 2 * d), .noc_y = get_arg_val<uint32_t>(arg + 5 + 2 * d), .addr = dest_l1});
        }
        noc.async_write_barrier();
        Semaphore<> landed(0);
        for (uint32_t d = 0; d < dests; ++d) {
            landed.up(noc, get_arg_val<uint32_t>(arg + 4 + 2 * d), get_arg_val<uint32_t>(arg + 5 + 2 * d), 1);
        }
        noc.async_atomic_barrier();
        CircularBuffer(cb_qrow).pop_front(head_tiles);
        return;
    }
    // S > 1: one item per core; its part and the parts' NoC coordinates follow the pair
    const uint32_t part_arg = arg + 2 * items;
    const uint32_t col0 = split > 1 ? get_arg_val<uint32_t>(part_arg) * col_tiles : 0;

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);

        if constexpr (split > 1) {
            // this part's read-out tiles -> every part's cb_og at its column (the CB sits at one address on every core)
            CircularBuffer(cb_oown).wait_front(col_tiles);
            const uint32_t gather_offset = col0 * bf16_tile_bytes;
            const uint32_t gather_l1 = CircularBuffer(cb_og).get_write_ptr() + gather_offset;
            Semaphore<> landed(gather_sem);
            for (uint32_t p = 0; p < split; ++p) {
                const uint32_t x = get_arg_val<uint32_t>(part_arg + 1 + 2 * p);
                const uint32_t y = get_arg_val<uint32_t>(part_arg + 2 + 2 * p);
                noc.async_write(
                    CoreLocalMem<uint32_t>(CircularBuffer(cb_oown).get_read_ptr()),
                    UnicastEndpoint{},
                    col_tiles * bf16_tile_bytes,
                    {},
                    {.noc_x = x, .noc_y = y, .addr = gather_l1});
            }
            noc.async_write_barrier();
            for (uint32_t p = 0; p < split; ++p) {
                landed.up(noc, get_arg_val<uint32_t>(part_arg + 1 + 2 * p), get_arg_val<uint32_t>(part_arg + 2 + 2 * p), 1);
            }
            noc.async_atomic_barrier();
            CircularBuffer(cb_oown).pop_front(col_tiles);
        }

        CircularBuffer(cb_outs).wait_front(local_state_tiles);
        for (uint32_t i = 0; i < head_tiles; ++i) {
            for (uint32_t c = 0; c < col_tiles; ++c) {
                noc.async_write(
                    CircularBuffer(cb_outs),
                    state,
                    state.get_aligned_page_size(),
                    {.offset_bytes = (i * col_tiles + c) * fp32_tile_bytes},
                    {.page_id = (lane * value_heads + head) * head_state_tiles + i * head_tiles + col0 + c});
            }
        }
        noc.async_write_barrier();
        CircularBuffer(cb_outs).pop_front(local_state_tiles);

        CircularBuffer(cb_outg).wait_front(col_tiles);
        for (uint32_t c = 0; c < col_tiles; ++c) {
            const uint32_t page = head * head_tiles + col0 + c;
            const uint32_t tile_offset = c * bf16_tile_bytes;
            if constexpr (rows == 1) {
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    out.get_aligned_page_size(),
                    {.offset_bytes = tile_offset},
                    {.page_id = page});
            } else {
                // the lane's tile row: its left 16 columns at row_offset, the right 16 one face further
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset},
                    {.page_id = page, .offset_bytes = row_offset});
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset + face_bytes},
                    {.page_id = page, .offset_bytes = row_offset + face_bytes});
            }
        }
        noc.async_write_barrier();
        CircularBuffer(cb_outg).pop_front(col_tiles);
    }
}
