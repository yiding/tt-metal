// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 AR rows (N39): the live rows of a DRAM-sharded matmul's fp32 output (L1 width shard, tile layout) written to a
// row-major fp32 [1, 1, T, N] DRAM tensor (page = one row). Replaces the to_memory_config unshard of a decode linear
// whose output feeds an all-reduce, so the all-gather moves only the T live rows.
// Per core (shard index i, NT tiles): rows r < T of faces 0 / 1 of each tile -> L1 row segment (NT * 128 bytes, NoC
// local reads), then one DRAM write per row at byte offset i * NT * 128 of page r.
// AR_GATHER (N49 / B1, tt/fused/line_gather): the output is the gathered [2, 1, T, N] (this rank's rows = pages
// rank * T + r) and each row segment also goes to its link's transport core staging (row r at staging + r * H + the
// segment's offset inside the link's H bytes); after the writes landed the core raises the link core's ready
// semaphore (program semaphore READY_SEM, defined on the producers and the transport cores).
// Compile-time args: 0 T, 1 NT; TensorAccessorArgs of the output. Runtime args: shard L1 address, out address, i;
//   AR_GATHER: rank, staging address, H, link core NoC 0 x, y, NoC 1 x, y.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t NT = get_compile_time_arg_val(1);
constexpr uint32_t tile_bytes = 4096, face_bytes = 1024, row_bytes = 64;
constexpr uint32_t seg = NT * 2 * row_bytes;
constexpr uint32_t cb_row = 0;
static_assert(T >= 1 && T <= 16, "live rows inside the top faces");
}  // namespace

void kernel_main() {
    const uint32_t shard = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t i = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<2>();
    const auto OUT = TensorAccessor(out_args, out_addr);

    CircularBuffer(cb_row).reserve_back(1);
    const uint32_t l = CircularBuffer(cb_row).get_write_ptr();
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t t = 0; t < NT; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(get_noc_addr(shard + t * tile_bytes + f * face_bytes + r * row_bytes),
                               l + r * seg + t * 2 * row_bytes + f * row_bytes, row_bytes);
            }
        }
    }
    noc_async_read_barrier();
#ifdef AR_GATHER
    const uint32_t rank = get_arg_val<uint32_t>(3);
    const uint32_t staging = get_arg_val<uint32_t>(4);
    const uint32_t H = get_arg_val<uint32_t>(5);
    const uint32_t lx = get_arg_val<uint32_t>(6 + 2 * noc_index), ly = get_arg_val<uint32_t>(7 + 2 * noc_index);
    const uint32_t in_link = (i * seg) % H;  // the segment never straddles a link (seg divides H, host-checked)
    for (uint32_t r = 0; r < T; ++r) {
        noc_async_write(l + r * seg, OUT.get_noc_addr(rank * T + r, i * seg), seg);
        noc_async_write(l + r * seg, get_noc_addr(lx, ly, staging + r * H + in_link), seg);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(AR_GATHER_READY_SEM)), 1);
    noc_async_atomic_barrier();
#else
    for (uint32_t r = 0; r < T; ++r) {
        noc_async_write(l + r * seg, OUT.get_noc_addr(r, i * seg), seg);
    }
    noc_async_write_barrier();
#endif
}
