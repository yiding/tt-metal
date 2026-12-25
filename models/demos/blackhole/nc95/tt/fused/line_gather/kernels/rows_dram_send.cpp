// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 line_gather rows transport (N49 / B1; BRISC, one core per fabric link): an fp32 row-major all-gather of T <= 16
// live rows sent from inside the producing program. Derived from q38fn's line_gather/kernels/rows_send.cpp (same
// global semaphores and protocol, q38fn stream.h); the staged bytes go straight to the peer's DRAM pages, so there is
// no landing region and no unpack.
//
// The gathered tensor is [2, 1, T, N] fp32 row-major in DRAM, page = one row (rank c's row r = page c * T + r); the
// same address on both devices. Producers write their own slot locally and their segment of every row into this
// core's staging (row r of link `link`: bytes [link * H, (link + 1) * H) of the row, at staging + r * H), then raise
// the ready semaphore once each. This core:
//   1. barrier: raises the peer's barrier semaphore, waits for its own (the peer program runs, so no earlier program
//      of the peer still reads the pages written below), resets it;
//   2. waits for the ready semaphore (every producer of this link landed its segments), resets it;
//   3. sends rows 0..T-1 in <= MAX_PACKET chunks to the peer's page rank * T + r at byte link * H + c (unicast writes
//      to the peer's DRAM; at most `batch` headers in flight, flushed between batches);
//   4. raises the peer's data semaphore behind the data (same channel, flush flag: the peer's next program reads
//      that DRAM directly);
//   5. waits for its own data semaphore (the peer's rows landed in this rank's DRAM), resets it.
// Every global semaphore is reset by its owner before the program ends; the ready semaphore is a program semaphore
// (initialised at every launch, trace replays included) and is reset too.
//
// Compile-time args: 0 T, 1 H (bytes per row on this link), 2 ready semaphore id, 3 producers of this link, then
//   TensorAccessorArgs of the gathered tensor.
// Runtime args: 0 gathered addr, 1 staging addr, 2 rank, 3 link, 4 barrier semaphore addr, 5 data semaphore addr,
//   then the fabric connection.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"

using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t H = get_compile_time_arg_val(1);
constexpr uint32_t ready_sem = get_compile_time_arg_val(2);
constexpr uint32_t producers = get_compile_time_arg_val(3);
constexpr uint32_t max_packet = 4096;
constexpr uint32_t chunks = (H + max_packet - 1) / max_packet;  // packets per row
constexpr uint32_t packets = T * chunks;
constexpr uint32_t batch = 4;  // data headers in flight (+ the inc header: 5 of the 6-header per-RISC pool)
static_assert(T >= 1 && T <= 16, "decode live rows");
static_assert(H % 64 == 0, "64-byte aligned row segments");

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<4>();
    const uint32_t gathered_addr = get_arg_val<uint32_t>(0);
    const uint32_t staging = get_arg_val<uint32_t>(1);
    const uint32_t rank = get_arg_val<uint32_t>(2);
    const uint32_t link = get_arg_val<uint32_t>(3);
    const uint32_t barrier_addr = get_arg_val<uint32_t>(4);
    const uint32_t data_addr = get_arg_val<uint32_t>(5);
    size_t connection_arg = 6;
    const auto gathered = TensorAccessor(out_args, gathered_addr);
    const Noc noc;

    auto connection =
        tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(connection_arg);
    connection.open();
    PacketHeaderPool::reset();
    auto* inc_hdr = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* hdrs[batch];
    for (uint32_t k = 0; k < batch; ++k) {
        hdrs[k] = PacketHeaderPool::allocate_header();
    }
    volatile tt_l1_ptr uint32_t* barrier = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    volatile tt_l1_ptr uint32_t* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);

    // 1. barrier (the peer's copy of this core holds the semaphore at the same address)
    fabric_unicast_noc_unicast_atomic_inc(
        &connection,
        inc_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], barrier_addr, 0), 1, true},
        1);
    noc_semaphore_wait_min(barrier, 1);
    noc_semaphore_set(barrier, 0);
    noc.async_writes_flushed();  // the inc header is reused below

    // 2. every producer of this link landed its segments in the staging
    Semaphore<> ready(ready_sem);
    ready.wait_min(producers);
    ready.set(0);

    // 3. the staged rows into the peer's pages of this rank's slot
    uint32_t p = 0;
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t c = 0; c < chunks; ++c, ++p) {
            const uint32_t off = c * max_packet;
            const uint32_t size = H - off < max_packet ? H - off : max_packet;
            const uint64_t dst =
                tt::tt_fabric::linear::addrgen_detail::get_noc_address(gathered, rank * T + r, link * H + off);
            fabric_unicast_noc_unicast_write(
                &connection, hdrs[p % batch], staging + r * H + off, size, tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
            if (p % batch == batch - 1) {
                noc.async_writes_flushed();  // the batch's headers are reused only after the NoC read them
            }
        }
    }
    // 4. the data inc rides behind the packets on the same channel (flush: the writes are committed first)
    fabric_unicast_noc_unicast_atomic_inc(
        &connection,
        inc_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0), 1, true},
        1);
    noc.async_writes_flushed();
    connection.close();

    // 5. the peer's rows landed in this rank's DRAM
    noc_semaphore_wait_min(data, 1);
    noc_semaphore_set(data, 0);
}
