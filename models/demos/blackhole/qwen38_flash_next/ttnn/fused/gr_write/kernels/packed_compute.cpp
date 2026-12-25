// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The packed form's compute (packed_reader.cpp): one tile of residual + bf16(block * coefficient). The product is the
// SFPU product of compute.cpp (the same template arguments, RNE to bf16) over the first injection_rows rows of both
// halves of the tile; the sum takes it from DST instead of through an L1 buffer. That is bitwise compute.cpp's result
// except where the product is NaN (the pack to L1 there loses the NaN).
// Named compile-time args: cb_block, cb_res, cb_coef, cb_out, injection_rows.  No runtime args.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr int iterations = get_named_compile_time_arg_val("injection_rows") / 2;  // per face: 4 rows take 2

    compute_kernel_hw_startup(cb_block, cb_coef, cb_out);
    mul_binary_tile_init();
    CircularBuffer(cb_block).wait_front(1);
    CircularBuffer(cb_coef).wait_front(1);
    CircularBuffer(cb_res).wait_front(1);
    CircularBuffer(cb_out).reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_block);
    copy_tile(cb_block, 0, 0);
    unary_bcast_init<BroadcastType::COL>(cb_coef);
    unary_bcast<BroadcastType::COL>(cb_coef, 0, 1);
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, iterations, DST_ACCUM_MODE),
        0,
        1,
        0,
        ckernel::VectorMode::RC)));
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_res);
    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_res, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    CircularBuffer(cb_out).push_back(1);
    CircularBuffer(cb_block).pop_front(1);
    CircularBuffer(cb_coef).pop_front(1);
    CircularBuffer(cb_res).pop_front(1);
}
