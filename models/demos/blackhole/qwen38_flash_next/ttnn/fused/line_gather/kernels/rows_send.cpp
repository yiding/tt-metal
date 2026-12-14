// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// line_gather rows transport (BRISC, one core per link): the decode block's all-gather sending only its live rows.
//
// The block is one tile row with `rows` <= 16 live rows (tile rows [0, rows) of faces 0 and 1; the producers guarantee
// rows [rows, 32) of every block tile are zero, see fused/gr_read). Each producer (gate core) writes its tile's live
// rows packed into this core's staging region `out` (tile c of the link at byte c * packed_tile: face 0's rows, then
// face 1's at the 64-byte aligned face_stride) and raises the ready semaphore once. This core:
//   1. zeroes a 2 KB tile in its staging region and writes it over this link's tiles of the PEER rank's slot of the
//      gathered tensor (local NoC writes: the slot's padding rows, all_gather's zero rows);
//   2. barrier: raises the peer's barrier semaphore, waits for its own (the peer program runs), resets it;
//   3. waits for the ready semaphore (every producer's packed rows landed), sends the packed region to the peer
//      core's `landing` region over the fabric (<= 4096-byte packets) and raises the peer's data semaphore once;
//   4. waits for its own data semaphore (the peer's packed rows landed here), resets it, and unpacks them into the
//      peer rank's slot: face 0 and face 1 rows of each tile (after the zero writes of 1. completed).
// Same global semaphores and protocol as stream_send.cpp (stream.h): each is reset by its owner before the end.
//
// Compile-time args: 0 tiles per link, 1 rows, 2 ready semaphore id, 3 producers, 4 hidden tiles (a rank's slot),
//   then TensorAccessorArgs of the gathered tensor.
// Runtime args: 0 gathered addr, 1 staging addr, 2 rank, 3 link, 4 barrier semaphore addr, 5 data semaphore addr,
//   6 landing offset, 7 zero offset, then the fabric connection.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"

using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t tiles = get_compile_time_arg_val(0);
constexpr uint32_t rows = get_compile_time_arg_val(1);
constexpr uint32_t ready_sem = get_compile_time_arg_val(2);
constexpr uint32_t producers = get_compile_time_arg_val(3);
constexpr uint32_t hidden_tiles = get_compile_time_arg_val(4);
constexpr uint32_t tile_bytes = 2048;  // bf16 32 x 32
constexpr uint32_t face_bytes = 512;   // bf16 16 x 16
constexpr uint32_t row_bytes = 32;     // one face row
// face 0's rows, then face 1's at a 64-byte aligned offset (DRAM destinations want matching 64-byte alignment)
constexpr uint32_t face_stride = (rows * row_bytes + 63) / 64 * 64;
constexpr uint32_t packed_tile = 2 * face_stride;
constexpr uint32_t packed_bytes = tiles * packed_tile;
constexpr uint32_t max_packet = 4096;
constexpr uint32_t packets = (packed_bytes + max_packet - 1) / max_packet;
static_assert(rows >= 1 && rows <= 16, "the live rows lie in faces 0 and 1");
static_assert(packets >= 1 && packets <= 5, "data headers + the inc header come from the 6-header per-RISC pool");

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<5>();
    const uint32_t gathered_addr = get_arg_val<uint32_t>(0);
    const uint32_t staging = get_arg_val<uint32_t>(1);
    const uint32_t rank = get_arg_val<uint32_t>(2);
    const uint32_t link = get_arg_val<uint32_t>(3);
    const uint32_t barrier_addr = get_arg_val<uint32_t>(4);
    const uint32_t data_addr = get_arg_val<uint32_t>(5);
    const uint32_t landing = staging + get_arg_val<uint32_t>(6);
    const uint32_t zero = staging + get_arg_val<uint32_t>(7);
    size_t connection_arg = 8;
    const auto gathered = TensorAccessor(out_args, gathered_addr);
    const Noc noc;
    const uint32_t peer_first = (1 - rank) * hidden_tiles + link * tiles;  // the peer slot's pages of this link

    auto connection =
        tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(connection_arg);
    connection.open();

    // 1. the peer slot's tiles zeroed (padding rows; the unpack below overwrites the live rows)
    noc.async_write_zeros(CoreLocalMem<uint32_t>(zero), tile_bytes);
    noc.write_zeros_l1_barrier();
    for (uint32_t c = 0; c < tiles; ++c) {
        noc.async_write(CoreLocalMem<uint32_t>(zero), gathered, tile_bytes, {}, {.page_id = peer_first + c});
    }

    PacketHeaderPool::reset();
    auto* inc_hdr = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* hdrs[packets];
    for (uint32_t k = 0; k < packets; ++k) {
        hdrs[k] = PacketHeaderPool::allocate_header();
    }
    volatile tt_l1_ptr uint32_t* barrier = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    volatile tt_l1_ptr uint32_t* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);

    // 2. barrier (the peer's copy of this core holds the semaphore at the same address)
    fabric_unicast_noc_unicast_atomic_inc(
        &connection,
        inc_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], barrier_addr, 0), 1, true},
        1);
    noc_semaphore_wait_min(barrier, 1);
    noc_semaphore_set(barrier, 0);
    noc.async_writes_flushed();  // the inc header is reused below

    // 3. every producer's packed rows landed in `out` (offset 0 of the staging region): send them
    Semaphore<> ready(ready_sem);
    ready.wait_min(producers);
    for (uint32_t k = 0; k < packets; ++k) {
        const uint32_t offset = k * max_packet;
        const uint32_t size = packed_bytes - offset < max_packet ? packed_bytes - offset : max_packet;
        fabric_unicast_noc_unicast_write(
            &connection,
            hdrs[k],
            staging + offset,
            size,
            tt::tt_fabric::NocUnicastCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], landing + offset, 0)},
            1);
    }
    // the inc rides behind the packets on the same channel
    fabric_unicast_noc_unicast_atomic_inc(
        &connection,
        inc_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0), 1, true},
        1);
    noc.async_writes_flushed();
    connection.close();

    // 4. the peer's packed rows landed here: unpack them into the peer slot (after the zero writes of 1.)
    noc_semaphore_wait_min(data, 1);
    noc_semaphore_set(data, 0);
    noc.async_write_barrier();
    for (uint32_t c = 0; c < tiles; ++c) {
        const uint32_t src = landing + c * packed_tile;
        noc.async_write(
            CoreLocalMem<uint32_t>(src), gathered, rows * row_bytes, {}, {.page_id = peer_first + c, .offset_bytes = 0});
        noc.async_write(
            CoreLocalMem<uint32_t>(src + face_stride),
            gathered,
            rows * row_bytes,
            {},
            {.page_id = peer_first + c, .offset_bytes = face_bytes});
    }
    noc.async_write_barrier();
}
