// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// line_gather sender (BRISC): the scratch CB's packets to the peer over this core's fabric connection (stream.h).
// Named compile-time args: cb, ppt, width, group, inner, outer_stride, rank_stride, sync_every, batch.
// Compile-time args: TensorAccessorArgs of the gathered tensor.
// Runtime args: 0 gathered addr, 1 first row tile, 2 row tiles, 3 rank, 4 barrier semaphore addr, 5 data semaphore
// addr, 6 consumers N, 7 consumer semaphore id, 8.. the consumers' NoC (x, y), then the fabric connection.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "stream.h"

using namespace tt::tt_fabric::linear::experimental;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t r0 = get_arg_val<uint32_t>(1);
    const uint32_t rows = get_arg_val<uint32_t>(2);
    const uint32_t rank = get_arg_val<uint32_t>(3);
    const uint32_t barrier_addr = get_arg_val<uint32_t>(4);
    const uint32_t data_addr = get_arg_val<uint32_t>(5);
    const uint32_t consumers = get_arg_val<uint32_t>(6);
    const uint32_t consumer_sem = get_arg_val<uint32_t>(7);
    size_t connection_arg = 8 + 2 * consumers;
    constexpr uint32_t cb = get_named_compile_time_arg_val("cb");
    constexpr uint32_t ppt = get_named_compile_time_arg_val("ppt");
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t inner = get_named_compile_time_arg_val("inner");
    constexpr uint32_t outer_stride = get_named_compile_time_arg_val("outer_stride");
    constexpr uint32_t rank_stride = get_named_compile_time_arg_val("rank_stride");
    constexpr uint32_t sync_every = get_named_compile_time_arg_val("sync_every");
    static_assert(ppt >= 1 && ppt <= NOC_SCATTER_WRITE_MAX_CHUNKS, "1..4 tiles per packet");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb);
    const Noc noc;
    DataflowBuffer scratch(cb);

    auto connection =
        tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(connection_arg);
    connection.open();
    PacketHeaderPool::reset();
    auto* data_hdr = PacketHeaderPool::allocate_header();
    auto* inc_hdr = PacketHeaderPool::allocate_header();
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

    // 2. data
    noc.async_writes_flushed();
    fabric_unicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        inc_hdr, 1, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, 1});
    const uint64_t data_noc = safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0);
    const uint32_t packets = rows * (width / ppt);
    // One header per in-flight packet: a header is read by the NoC after the send call returns, so it is reused only
    // after the batch's flush.
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    static_assert(batch >= 1 && batch <= 5, "data headers + the inc header come from the 6-header per-RISC pool");
    volatile PACKET_HEADER_TYPE* hdrs[batch];
    hdrs[0] = data_hdr;
    for (uint32_t k = 1; k < batch; ++k) {
        hdrs[k] = PacketHeaderPool::allocate_header();
    }
    uint64_t dummy[4] = {0, 0, 0, 0};
    uint16_t sizes[3] = {
        static_cast<uint16_t>(tile_bytes), static_cast<uint16_t>(tile_bytes), static_cast<uint16_t>(tile_bytes)};
    for (uint32_t k = 0; k < batch; ++k) {
        if constexpr (ppt > 1) {
            fabric_unicast_noc_scatter_write_set_state<
                UnicastScatterWriteUpdateMask::ChunkSizes | UnicastScatterWriteUpdateMask::PayloadSize>(
                hdrs[k], 1, NocUnicastScatterCommandHeader(dummy, sizes, ppt), tile_bytes * ppt);
        } else {
            fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
                hdrs[k], 1, nullptr, tile_bytes);
        }
    }
    for (uint32_t p0 = 0; p0 < packets; p0 += batch) {
        const uint32_t n = packets - p0 < batch ? packets - p0 : batch;
        scratch.wait_front(n * ppt);
        const uint32_t l1 = scratch.get_read_ptr();
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t p = p0 + k;
            uint32_t g;
            const uint32_t t0 = line_gather::packet_tile<width, group, ppt>(p, r0, rows, g);
            const uint32_t src = l1 + k * ppt * tile_bytes;
            if constexpr (ppt > 1) {
                uint64_t addrs[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < ppt; ++i) {
                    addrs[i] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                        out, line_gather::gathered_page(t0 + i, inner, outer_stride, rank_stride, rank), 0);
                }
                fabric_unicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                    &connection, hdrs[k], src, NocUnicastScatterCommandHeader(addrs, sizes, ppt), tile_bytes * ppt);
            } else {
                fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                    &connection,
                    hdrs[k],
                    src,
                    tt::tt_fabric::NocUnicastCommandHeader{tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                        out, line_gather::gathered_page(t0, inner, outer_stride, rank_stride, rank), 0)});
            }
            if ((p + 1) % sync_every == 0) {
                // the inc rides behind the packets on the same channel; its header is reused only after a flush
                fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    &connection, inc_hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{data_noc, 0});
                noc.async_writes_flushed();
            }
        }
        noc.async_writes_flushed();
        scratch.pop_front(n * ppt);
    }
    if (packets % sync_every != 0) {
        fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
            &connection, inc_hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{data_noc, 0});
        noc.async_writes_flushed();
    }
    connection.close();
    noc_semaphore_wait_min(data, line_gather::incs_of(packets, sync_every));
    noc_semaphore_set(data, 0);
    for (uint32_t c = 0; c < consumers; ++c) {
        Semaphore<> up(consumer_sem);
        up.up(noc, get_arg_val<uint32_t>(8 + 2 * c), get_arg_val<uint32_t>(9 + 2 * c), 1);
    }
    noc.async_atomic_barrier();
}
