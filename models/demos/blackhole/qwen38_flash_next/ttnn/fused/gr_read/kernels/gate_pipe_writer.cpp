// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// low_rank_gate's pipelined gate core (TP2): the writer.  Receives the low-rank row on this RISC (reserves the
// multicast CB and, once the hub producer's flag semaphore is set: the row landed, see lowrank_hub_writer.cpp, pushes
// it), so the row reaches the compute while the reader still streams the weight.  With `k_split` < k_tiles it also
// reads K tiles [k_split, k_tiles) of every weight column on this RISC's NoC straight into the weight CB's pages (the
// CB holds all the columns, so the pages are known before the reader reserves them) and raises the local semaphore
// `half_sem` per column; it pushes the row as soon as it lands, between the reads.  Then writes the core's block tile.
// Compile-time args: 0 receive cb, 1 receive tiles, 2 flag semaphore id, 3 block cb, 4 weight cb, 5 k_tiles (GATE_K_TILES),
//   6 branches, 7 k_split, 8 half semaphore id, 9.. two TensorAccessorArgs sets (block, up).
// Runtime args: 0 block addr, 1 block page, 2 up addr, 3 up first page, 4 up K stride, 5 up branch stride, 6 rot.
// GR_LG_READY_SEM (the block's all-gather riding in the program, fused/line_gather): the tile is first written to page
// `block page` of the transports' L1 staging row and to page `gathered page` of the gathered tensor (this rank's slot),
// then that semaphore (a program semaphore of the transport cores: re-initialised at every launch) is raised on each
// listed transport core, then the block tile goes to its own tensor. Compile-time args after the two sets:
// TensorAccessorArgs of the staging and the gathered tensor. Runtime args 7 transport cores N, 8.. their NoC (x, y),
// then staging addr, gathered addr, gathered page, packed byte offset. GR_LG_PACKED_ROWS = R (the valid-rows form): the
// staged write is the tile's live rows only, packed at that byte offset of the (single) transport core's staging
// region (line_gather/kernels/rows_send.cpp).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t receive_cb = get_compile_time_arg_val(0);
constexpr uint32_t receive_tiles = get_compile_time_arg_val(1);
constexpr uint32_t flag_id = get_compile_time_arg_val(2);
constexpr uint32_t block_cb = get_compile_time_arg_val(3);
constexpr uint32_t weight_cb = get_compile_time_arg_val(4);
constexpr uint32_t k_tiles = get_compile_time_arg_val(5);
constexpr uint32_t branches = get_compile_time_arg_val(6);
constexpr uint32_t k_split = get_compile_time_arg_val(7);
constexpr uint32_t half_sem_id = get_compile_time_arg_val(8);

void kernel_main() {
    constexpr auto block_args = TensorAccessorArgs<9>();
    constexpr auto up_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();
    const Noc noc;
    DataflowBuffer received(receive_cb);
    Semaphore<> flag(flag_id);
    received.reserve_back(receive_tiles);
    bool pushed = false;
    if constexpr (k_split < k_tiles) {
        const auto up = TensorAccessor(up_args, get_arg_val<uint32_t>(2));
        const uint32_t up_first = get_arg_val<uint32_t>(3);
        const uint32_t up_k_stride = get_arg_val<uint32_t>(4);
        const uint32_t up_branch_stride = get_arg_val<uint32_t>(5);
        const uint32_t rot = get_arg_val<uint32_t>(6);
        DataflowBuffer weight(weight_cb);
        const uint32_t tile_bytes = get_tile_size(weight_cb);
        const uint32_t base = weight.get_write_ptr();  // nothing pushed yet: the first column's page
        Semaphore<> half(half_sem_id);
        for (uint32_t i = 0; i < branches; ++i) {
            const uint32_t b = (i + rot) % branches;
            for (uint32_t kt = k_split; kt < k_tiles; ++kt) {
                noc.async_read(
                    up,
                    CoreLocalMem<uint32_t>(base + (i * k_tiles + kt) * tile_bytes),
                    tile_bytes,
                    {.page_id = up_first + b * up_branch_stride + kt * up_k_stride},
                    {});
            }
            while (!ncrisc_noc_reads_flushed(noc_index)) {
                if (!pushed && flag.value() != 0) {
                    received.push_back(receive_tiles);
                    pushed = true;
                }
            }
            noc.async_read_barrier();
            half.up(1);
        }
    }
    if (!pushed) {
        flag.wait(1);
        received.push_back(receive_tiles);
    }
    {
        const auto block = TensorAccessor(block_args, get_arg_val<uint32_t>(0));
        DataflowBuffer out(block_cb);
        out.wait_front(1);
#ifdef GR_LG_READY_SEM
        {
            constexpr auto staging_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
            constexpr auto gathered_args = TensorAccessorArgs<staging_args.next_compile_time_args_offset()>();
            const uint32_t transports = get_arg_val<uint32_t>(7);
            const uint32_t a = 8 + 2 * transports;
            const auto staging = TensorAccessor(staging_args, get_arg_val<uint32_t>(a));
            const auto gathered = TensorAccessor(gathered_args, get_arg_val<uint32_t>(a + 1));
#ifdef GR_LG_PACKED_ROWS
            // the live rows only (line_gather rows_send.cpp): face 0's and face 1's rows [0, R), packed at the given
            // byte offset of the transport core's staging region (this tile's rows [R, 32) are zero)
            {
                constexpr uint32_t row_bytes = 32 * GR_LG_PACKED_ROWS;
                constexpr uint32_t face_stride = (row_bytes + 63) / 64 * 64;  // rows_send.cpp's packed layout
                const uint64_t dst =
                    get_noc_addr(get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(a) + get_arg_val<uint32_t>(a + 3));
                const uint32_t src = out.get_read_ptr();
                noc_async_write(src, dst, row_bytes);
                noc_async_write(src + 512, dst + face_stride, row_bytes);
            }
#else
            noc.async_write(out, staging, get_tile_size(block_cb), {}, {.page_id = get_arg_val<uint32_t>(1)});
#endif
            noc.async_write(out, gathered, get_tile_size(block_cb), {}, {.page_id = get_arg_val<uint32_t>(a + 2)});
            noc.async_write_barrier();  // the staged tile landed before the transport may read it
            Semaphore<> ready(GR_LG_READY_SEM);
            for (uint32_t k = 0; k < transports; ++k) {
                ready.up(noc, get_arg_val<uint32_t>(8 + 2 * k), get_arg_val<uint32_t>(9 + 2 * k), 1);
            }
        }
#endif
        noc.async_write(out, block, get_tile_size(block_cb), {}, {.page_id = get_arg_val<uint32_t>(1)});
        noc.async_write_barrier();
        out.pop_front(1);
    }
#ifdef GR_LG_READY_SEM
    noc.async_atomic_barrier();  // the semaphore increments left before the program ends
#endif
}
