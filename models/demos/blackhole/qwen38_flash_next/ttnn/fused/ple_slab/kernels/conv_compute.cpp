// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_slab conv compute, 16-bit dest (every op's output is bf16): per injected unit (one output tile, see
// conv_reader.cpp) fused/ple's conv_compute.cpp sequence (mac_form 0: the decode body's proof of bitwise equality with
// the chain's `_convolve`), then the layer's injection:
//   acc = multiply(row_0, tap0)              binary_ng bf16 x bf16 -> SFPU mul_binary_tile, packed bf16
//   acc = mac(row_k, tap_k, acc), k = 1..3   ttnn.mac on bf16 -> SFPU mac_tile<Float16_b> = a*b + c
//   conv = silu(acc)                         silu_tile<false>
//   delta = add(gated, conv)                 binary_ng bf16 add -> FPU add_tiles
//   injected = add(residual, delta)          binary_ng bf16 add -> FPU add_tiles
// CBs: 0-3 rows (taps 0-3), 4-7 taps, 8 gated, 9 / 10 accumulator ping-pong, 11 silu, 16 delta, 19 residual,
// 20 injected (all bf16). Runtime args: 0 injected units.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/mac.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_row[4] = {0, 1, 2, 3};
    constexpr uint32_t cb_tap[4] = {4, 5, 6, 7};
    constexpr uint32_t cb_gated = 8, cb_accumulator0 = 9, cb_accumulator1 = 10, cb_silu = 11, cb_delta = 16,
                       cb_residual = 19, cb_injected = 20;
    compute_kernel_hw_startup(cb_row[0], cb_tap[0], cb_accumulator0);
    DataflowBuffer rows[4] = {DataflowBuffer(0), DataflowBuffer(1), DataflowBuffer(2), DataflowBuffer(3)};
    DataflowBuffer taps[4] = {DataflowBuffer(4), DataflowBuffer(5), DataflowBuffer(6), DataflowBuffer(7)};
    DataflowBuffer gated(cb_gated), accumulator0(cb_accumulator0), accumulator1(cb_accumulator1), silu(cb_silu),
        delta(cb_delta), residual(cb_residual), injected(cb_injected);
    for (uint32_t u = 0; u < units; ++u) {
        for (uint32_t i = 0; i < 4; ++i) {
            rows[i].wait_front(1);
            taps[i].wait_front(1);
        }
        gated.wait_front(1);
        // tap 0: the SFPU multiply of binary_ng (bf16 operands in the dest, fp32 product, bf16 pack)
        tile_regs_acquire();
        reconfig_data_format_srca(cb_tap[0], cb_row[0]);
        copy_init(cb_row[0]);
        copy_tile(cb_row[0], 0, 0);
        reconfig_data_format_srca(cb_row[0], cb_tap[0]);
        copy_init(cb_tap[0]);
        copy_tile(cb_tap[0], 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        accumulator0.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_accumulator0);
        pack_tile(0, cb_accumulator0);
        tile_regs_release();
        accumulator0.push_back(1);
        // taps 1..3: acc = row_k * tap_k + acc (the chain's SFPU mac: a = row_k, b = tap_k, c = the accumulator)
        for (uint32_t k = 1; k < 4; ++k) {
            DataflowBuffer& accumulator_in = (k & 1) ? accumulator0 : accumulator1;
            DataflowBuffer& accumulator_out = (k & 1) ? accumulator1 : accumulator0;
            const uint32_t cb_accumulator_in = (k & 1) ? cb_accumulator0 : cb_accumulator1,
                           cb_accumulator_out = (k & 1) ? cb_accumulator1 : cb_accumulator0;
            accumulator_in.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_accumulator_in, cb_row[k]);
            copy_init(cb_row[k]);
            copy_tile(cb_row[k], 0, 0);
            reconfig_data_format_srca(cb_row[k], cb_tap[k]);
            copy_init(cb_tap[k]);
            copy_tile(cb_tap[k], 0, 1);
            reconfig_data_format_srca(cb_tap[k], cb_accumulator_in);
            copy_init(cb_accumulator_in);
            copy_tile(cb_accumulator_in, 0, 2);
            mac_tile_init<DataFormat::Float16_b>();
            mac_tile<DataFormat::Float16_b>(0, 1, 2, 0);
            tile_regs_commit();
            accumulator_out.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(cb_accumulator_out);
            pack_tile(0, cb_accumulator_out);
            tile_regs_release();
            accumulator_out.push_back(1);
            accumulator_in.pop_front(1);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            rows[i].pop_front(1);
            taps[i].pop_front(1);
        }
        // silu (taps 1, 2, 3 ping-pong accumulator0 -> 1 -> 0 -> 1: the result is in accumulator1)
        accumulator1.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_tap[3], cb_accumulator1);
        copy_init(cb_accumulator1);
        copy_tile(cb_accumulator1, 0, 0);
        silu_tile_init();
        silu_tile<false>(0);
        tile_regs_commit();
        silu.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_silu);
        pack_tile(0, cb_silu);
        tile_regs_release();
        silu.push_back(1);
        accumulator1.pop_front(1);
        // delta = gated + conv
        silu.wait_front(1);
        binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_gated, cb_silu);
        tile_regs_acquire();
        add_tiles(cb_gated, cb_silu, 0, 0, 0);
        tile_regs_commit();
        delta.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_delta);
        pack_tile(0, cb_delta);
        tile_regs_release();
        delta.push_back(1);
        silu.pop_front(1);
        gated.pop_front(1);
        // injected = residual + delta
        delta.wait_front(1);
        residual.wait_front(1);
        binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_residual, cb_delta);
        tile_regs_acquire();
        add_tiles(cb_residual, cb_delta, 0, 0, 0);
        tile_regs_commit();
        injected.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_injected);
        pack_tile(0, cb_injected);
        tile_regs_release();
        injected.push_back(1);
        delta.pop_front(1);
        residual.pop_front(1);
    }
}
