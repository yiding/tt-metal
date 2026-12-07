// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The q/k-core form of the verify rows (G3): one writer for both roles.
// Role 1, a value core: writer.cpp's item body (each row's o row into the head's assembled o-rows tiles, the prefix
// state drains, the o exchange with the head's other column-block cores on semaphore 0), then its own gated output
// columns (cb_outg holds only them). It also fills the gated norm's mean scaler (cb_scaler tile 1) at the start, off
// the compute's path (tile 0, the l2 norms' sum scaler, is not read on a value core).
// Role 2, a q/k core: fills the l2 norms' sum scaler (tile 0) first, then sends the k rows and k columns (cb_krow,
// cb_kcol: 4 fp32 tiles each) to its value cores and raises their semaphore 1, then the q rows (cb_qrow) and
// semaphore 2. Every core of the program places its CBs at the same addresses, so the local bases are the
// destinations'. Destinations go out as multicasts to NoC rectangles (each exactly a set of destination cores).
// Compile-time args: 0 rows, 1 block_tiles; TensorAccessorArgs of prefix and out. Named: value_heads, role.
// Runtime args: 0 prefix, 1 out addresses; role 1: 2 head, 3 block, then the peers' (noc x, noc y);
// role 2: 2 which (0 q, 1 k, 2 k then q), 3 destination count D, D x (noc x, noc y), rectangle count C,
// C x (x0, y0, x1, y1, cores).
// G4 (named `lanes` = B > 1, role 1): the recurrence runs lane after lane (lane u's row r is tile row u * rows + r of
// the o tiles); lane u's prefix states go to its own prefix tensor, whose addresses (lanes 1 .. B-1) follow the peers.
// The exchange, the gated norm and the output run once over every lane's rows.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/row_mask.h"
#include "../../kernels/gdn_zone.h"

namespace {
constexpr uint32_t cb_scaler = 9, cb_qrow = 15, cb_krow = 16, cb_kcol = 17;
constexpr uint32_t cb_outs = 25, cb_outg = 26, cb_orows = 29, cb_obf = 31;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
constexpr uint32_t role = get_named_compile_time_arg_val("role");
constexpr uint32_t lanes = get_named_compile_time_arg_val("lanes");
constexpr uint32_t value_heads = get_named_compile_time_arg_val("value_heads");
constexpr uint32_t head_tiles = 4, block_state_tiles = head_tiles * block_tiles;
constexpr uint32_t head_state_tiles = head_tiles * head_tiles;
constexpr uint32_t peers = head_tiles / block_tiles - 1;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;
constexpr uint32_t exchange_semaphore_id = 0, k_sem = 1, q_sem = 2;
static_assert(block_tiles == head_tiles || block_tiles == 1, "a whole head or one of four column blocks");
static_assert(role == 1 || role == 2, "the q/k form's writer serves value cores (1) and q/k cores (2)");

template <typename Accessor>
FORCE_INLINE void drain_state(const Accessor& prefix, uint32_t row, uint32_t head, uint32_t block) {
    const Noc noc;
    CircularBuffer(cb_outs).wait_front(block_state_tiles);
    for (uint32_t kt = 0; kt < head_tiles; ++kt) {
        for (uint32_t c = 0; c < block_tiles; ++c) {
            const uint32_t page =
                (row * value_heads + head) * head_state_tiles + kt * head_tiles + block * block_tiles + c;
            noc.async_write(
                CircularBuffer(cb_outs),
                prefix,
                prefix.get_aligned_page_size(),
                {.offset_bytes = (kt * block_tiles + c) * fp32_tile_bytes},
                {.page_id = page});
        }
    }
    noc.async_write_barrier();
    CircularBuffer(cb_outs).pop_front(block_state_tiles);
}

// One fp32 scaler tile (tile `index` of cb_scaler, after reserving both) filled with `value`.
inline void fill_scaler(uint32_t index, uint32_t value) {
    CircularBuffer(cb_scaler).reserve_back(2);
    fused_rows::fill_words(CircularBuffer(cb_scaler).get_write_ptr() + index * fp32_tile_bytes, fp32_tile_bytes / 4, value);
    CircularBuffer(cb_scaler).push_back(2);
}

// `tiles` fp32 tiles at the front of cb (this core's CB base: the destinations' too) to every destination; then
// their semaphore `sem` + 1. args: the destination list starts at runtime arg dests_arg (count first), the rectangle
// list right after it (count first).
template <typename NocT>
void send(const NocT& noc, uint32_t cb, uint32_t tiles, uint32_t dests_arg) {
    const uint32_t dests = get_arg_val<uint32_t>(dests_arg);
    const uint32_t rect_arg = dests_arg + 1 + 2 * dests;
    const uint32_t rects = get_arg_val<uint32_t>(rect_arg);
    const uint32_t l1 = CircularBuffer(cb).get_read_ptr();
    const CoreLocalMem<uint32_t> src(l1);
    constexpr bool from_far_corner = noc_index != 0;  // NOC_1: start at the bottom-right corner
    if (rects > 0) {
        for (uint32_t r = 0; r < rects; ++r) {
            const uint32_t a = rect_arg + 1 + 5 * r;
            const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
            const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
            noc.async_write_multicast(
                src,
                MulticastEndpoint{},
                tiles * fp32_tile_bytes,
                get_arg_val<uint32_t>(a + 4),
                {},
                {.noc_x_start = from_far_corner ? x1 : x0,
                 .noc_y_start = from_far_corner ? y1 : y0,
                 .noc_x_end = from_far_corner ? x0 : x1,
                 .noc_y_end = from_far_corner ? y0 : y1,
                 .addr = l1});
        }
    } else {
        for (uint32_t d = 0; d < dests; ++d) {
            noc.async_write(
                src,
                UnicastEndpoint{},
                tiles * fp32_tile_bytes,
                {},
                {.noc_x = get_arg_val<uint32_t>(dests_arg + 1 + 2 * d),
                 .noc_y = get_arg_val<uint32_t>(dests_arg + 2 + 2 * d),
                 .addr = l1});
        }
    }
}

template <typename NocT>
void raise(const NocT& noc, uint32_t sem_id, uint32_t dests_arg) {
    const uint32_t dests = get_arg_val<uint32_t>(dests_arg);
    Semaphore<> landed(sem_id);
    for (uint32_t d = 0; d < dests; ++d) {
        landed.up(noc, get_arg_val<uint32_t>(dests_arg + 1 + 2 * d), get_arg_val<uint32_t>(dests_arg + 2 + 2 * d), 1);
    }
    noc.async_atomic_barrier();
}
}  // namespace

void kernel_main() {
    constexpr auto prefix_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<prefix_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t prefix_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const Noc noc;

    if constexpr (role == 2) {
        fill_scaler(0, 0x3F800000u);  // 1.0: the l2 norms' row sums
        const uint32_t which = get_arg_val<uint32_t>(arg++);
        const uint32_t dests_arg = arg;
        if (which != 0) {
            GZONE("w-k");
            CircularBuffer(cb_kcol).wait_front(head_tiles);  // the transpose read cb_krow: both are final
            CircularBuffer(cb_krow).wait_front(head_tiles);
            send(noc, cb_krow, head_tiles, dests_arg);
            send(noc, cb_kcol, head_tiles, dests_arg);
            noc.async_write_barrier();
            raise(noc, k_sem, dests_arg);
            CircularBuffer(cb_krow).pop_front(head_tiles);
            CircularBuffer(cb_kcol).pop_front(head_tiles);
        }
        if (which != 1) {
            GZONE("w-q");
            CircularBuffer(cb_qrow).wait_front(head_tiles);
            send(noc, cb_qrow, head_tiles, dests_arg);
            noc.async_write_barrier();
            raise(noc, q_sem, dests_arg);
            CircularBuffer(cb_qrow).pop_front(head_tiles);
        }
        return;
    }

    fill_scaler(1, 0x3C000000u);  // 1/128: the gated norm's mean
    const auto out = TensorAccessor(out_args, out_addr);
    Semaphore<> exchange(exchange_semaphore_id);
    const uint32_t head = get_arg_val<uint32_t>(arg++);
    const uint32_t block = get_arg_val<uint32_t>(arg++);
    uint32_t peer_x[head_tiles], peer_y[head_tiles];
    for (uint32_t p = 0; p < peers; ++p) {
        peer_x[p] = get_arg_val<uint32_t>(arg++);
        peer_y[p] = get_arg_val<uint32_t>(arg++);
    }

    CircularBuffer(cb_orows).reserve_back(head_tiles);
    const uint32_t own_tiles = CircularBuffer(cb_orows).get_write_ptr() + block * block_tiles * bf16_tile_bytes;
    fused_rows::fill_words(own_tiles, block_tiles * bf16_tile_bytes / 4, 0);

    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const auto lane_prefix = TensorAccessor(prefix_args, lane == 0 ? prefix_addr : get_arg_val<uint32_t>(arg + lane - 1));
        for (uint32_t r = 0; r < rows; ++r) {
            CircularBuffer(cb_obf).wait_front(block_tiles);
            const uint32_t o_tiles = CircularBuffer(cb_obf).get_read_ptr();
            for (uint32_t j = 0; j < block_tiles; ++j) {
                fused_rows::copy_row_bf16(
                    own_tiles + j * bf16_tile_bytes, o_tiles + j * bf16_tile_bytes, lane * rows + r);
            }
            CircularBuffer(cb_obf).pop_front(block_tiles);
            if (r + 1 < rows) {
                drain_state(lane_prefix, r, head, block);
            }
        }
        if (lane + 1 < lanes) {
            drain_state(lane_prefix, rows - 1, head, block);  // the lane's last state (the last lane's: below)
        }
    }
    if constexpr (peers > 0) {
        GZONE("w-xchg");
        for (uint32_t p = 0; p < peers; ++p) {
            noc.async_write(
                CoreLocalMem<uint32_t>(own_tiles),
                UnicastEndpoint{},
                block_tiles * bf16_tile_bytes,
                {},
                {.noc_x = peer_x[p], .noc_y = peer_y[p], .addr = own_tiles});
        }
        noc.async_write_barrier();
        for (uint32_t p = 0; p < peers; ++p) {
            exchange.up(noc, peer_x[p], peer_y[p], 1);
        }
        exchange.wait_min(peers);
        exchange.set(0);
    }
    CircularBuffer(cb_orows).push_back(head_tiles);
    drain_state(
        TensorAccessor(prefix_args, lanes == 1 ? prefix_addr : get_arg_val<uint32_t>(arg + lanes - 2)),
        rows - 1,
        head,
        block);
    {
        GZONE("w-out");
        CircularBuffer(cb_outg).wait_front(block_tiles);
        for (uint32_t c = 0; c < block_tiles; ++c) {
            const uint32_t col = block * block_tiles + c;
            noc.async_write(
                CircularBuffer(cb_outg),
                out,
                out.get_aligned_page_size(),
                {.offset_bytes = c * bf16_tile_bytes},
                {.page_id = head * head_tiles + col});
        }
        noc.async_write_barrier();
        CircularBuffer(cb_outg).pop_front(block_tiles);
    }
}
