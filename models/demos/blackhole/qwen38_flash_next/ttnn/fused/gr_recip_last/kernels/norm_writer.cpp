// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The norm core's BRISC of ttnn/fused/gr_recip_last's split front (TP2): mcast_writer3.cpp's three phases after two
// reads of its own, on this RISC's NoC (NOC_0), which the workers' weight streams (on NOC_1) leave free:
//   R. the branch's residual tiles into CB 0 (pushed `batch` at a time: the stats phase starts on the first batch);
//   G. the branch's gamma rows into the gamma CB: only row 0 of faces 0 and 1 of each tile (the u phase broadcasts
//      row 0 with mul_tiles_bcast_rows; the gamma rows tile is gamma/4 repeated over its 32 rows), 128 of 4096 bytes;
//   A. the stats tile into the transport core, then the core's own gate signal (mcast_writer3's phase A);
//   B. the u row into the branch's workers' CB (mcast_writer3's phase B);
//   C. the recip tile into the workers' recip CB and the normalized' row to its tensor (mcast_writer3's phase C).
// Compile-time args: 0-5 the stats phase (src cb, dst cb, tiles, write tiles, extra cb, semaphore id), 6-11 the u-row
// phase, 12-17 the recip phase, 18 gate semaphore id (0xFF none), 19 residual cb, 20 gamma cb, 21.. eight
// TensorAccessorArgs sets (stats tiles, stats extra, u-row tiles, u-row extra, recip tiles, recip extra; unused slots
// repeat; then the residual's and the gamma's).  Runtime args: 0-12 the stats phase, 13-25 the u-row phase, 26-38 the
// recip phase (mcast_phase.h's layout each), 39-40 this core's NoC (x, y) for the gate increment, 41-44 the residual
// stream (address, tiles, first page, batch), 45-47 the gamma rows (address, tiles, first page).
// GR_RESIDUAL_LANDS (D4, gr_write_front: the previous GR's write fused in front): the residual is not read; the write
// cores of the same program NoC-write the branch's new residual tiles into CB residual_cb (one address on every core
// that declares it) and raise semaphore residual_semaphore_id once per tile. This RISC reads the gamma rows first, then
// waits for all `tiles` arrivals and pushes the whole row (runtime arg 44, the batch, is unused).

#include "../../gr_read/kernels/mcast_phase.h"

constexpr uint32_t gate_semaphore_id = get_compile_time_arg_val(18);
constexpr uint32_t residual_cb = get_compile_time_arg_val(19);
constexpr uint32_t gamma_cb = get_compile_time_arg_val(20);
constexpr uint32_t accessor_args_base = 21;
constexpr uint32_t gamma_face_bytes = 16 * 16 * 4;  // the gamma rows are fp32
constexpr uint32_t gamma_row_bytes = gamma_face_bytes / 16;

void kernel_main() {
    constexpr auto stats_tiles_args = TensorAccessorArgs<accessor_args_base>();
    constexpr auto stats_extra_args = TensorAccessorArgs<stats_tiles_args.next_compile_time_args_offset()>();
    constexpr auto u_row_tiles_args = TensorAccessorArgs<stats_extra_args.next_compile_time_args_offset()>();
    constexpr auto u_row_extra_args = TensorAccessorArgs<u_row_tiles_args.next_compile_time_args_offset()>();
    constexpr auto recip_tiles_args = TensorAccessorArgs<u_row_extra_args.next_compile_time_args_offset()>();
    constexpr auto recip_extra_args = TensorAccessorArgs<recip_tiles_args.next_compile_time_args_offset()>();
    constexpr auto residual_args = TensorAccessorArgs<recip_extra_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    const Noc noc;
#ifndef GR_RESIDUAL_LANDS
    {
        const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(41));
        const uint32_t tiles = get_arg_val<uint32_t>(42);
        const uint32_t first = get_arg_val<uint32_t>(43);
        const uint32_t batch = get_arg_val<uint32_t>(44);
        const uint32_t tile_bytes = get_tile_size(residual_cb);
        DataflowBuffer res(residual_cb);
        for (uint32_t t = 0; t < tiles; t += batch) {
            res.reserve_back(batch);
            for (uint32_t i = 0; i < batch; ++i) {
                noc.async_read(residual, res, tile_bytes, {.page_id = first + t + i}, {.offset_bytes = i * tile_bytes});
            }
            noc.async_read_barrier();
            res.push_back(batch);
        }
    }
#endif
    {
        const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(45));
        const uint32_t tiles = get_arg_val<uint32_t>(46);
        const uint32_t first = get_arg_val<uint32_t>(47);
        const uint32_t tile_bytes = get_tile_size(gamma_cb);
        DataflowBuffer rows(gamma_cb);
        rows.reserve_back(tiles);
        const uint32_t l1 = rows.get_write_ptr();
        for (uint32_t t = 0; t < tiles; ++t) {
            // raw 64-bit NoC reads: two 64-byte rows of one page (the accessor's read moves whole pages)
            const uint64_t src = gamma.get_noc_addr(first + t);
            noc_async_read(src, l1 + t * tile_bytes, gamma_row_bytes);
            noc_async_read(src + gamma_face_bytes, l1 + t * tile_bytes + gamma_face_bytes, gamma_row_bytes);
        }
        noc.async_read_barrier();
        rows.push_back(tiles);
    }
#ifdef GR_RESIDUAL_LANDS
    {
        const uint32_t tiles = get_arg_val<uint32_t>(42);
        DataflowBuffer res(residual_cb);
        res.reserve_back(tiles);
        Semaphore<> landed(GR_RESIDUAL_LANDS);
        landed.wait(tiles);
        res.push_back(tiles);
    }
#endif
    {
        mcast_phase<
            get_compile_time_arg_val(0),
            get_compile_time_arg_val(1),
            get_compile_time_arg_val(2),
            get_compile_time_arg_val(3),
            get_compile_time_arg_val(4),
            get_compile_time_arg_val(5)>(stats_tiles_args, stats_extra_args, 0);
    }
    if constexpr (gate_semaphore_id != 0xFF) {
        Semaphore<> gate(gate_semaphore_id);
        gate.up(noc, get_arg_val<uint32_t>(39), get_arg_val<uint32_t>(40), 1);
        noc.async_atomic_barrier();
    }
    {
        mcast_phase<
            get_compile_time_arg_val(6),
            get_compile_time_arg_val(7),
            get_compile_time_arg_val(8),
            get_compile_time_arg_val(9),
            get_compile_time_arg_val(10),
            get_compile_time_arg_val(11)>(u_row_tiles_args, u_row_extra_args, 13);
    }
    {
        mcast_phase<
            get_compile_time_arg_val(12),
            get_compile_time_arg_val(13),
            get_compile_time_arg_val(14),
            get_compile_time_arg_val(15),
            get_compile_time_arg_val(16),
            get_compile_time_arg_val(17)>(recip_tiles_args, recip_extra_args, 26);
    }
}
