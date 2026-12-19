// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused clamped relu^2: out = bf16(relu(16 tanh(x / 16))^2) in fp32 DST, the chain's ops in its order
// (Ops.relu2 then Ops.bf16: multiply, tanh, multiply, relu, multiply, RNE typecast).
// Compile-time args: 0 tiles (this core), 1 clamp bits, 2 1/clamp bits.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../../resid/kernels/resid_sfpu.h"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr uint32_t clamp = get_compile_time_arg_val(1);
    constexpr uint32_t inv_clamp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_in = 0, cb_out = 16;
    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    for (uint32_t i = 0; i < n; ++i) {
        CircularBuffer(cb_in).wait_front(1);
        CircularBuffer(cb_out).reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_in, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_clamp);
        tanh_tile_init<false>();
        tanh_tile<false>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, clamp);
        relu_tile_init();
        relu_tile(0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        resid_rne_init();
        resid_rne_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        CircularBuffer(cb_in).pop_front(1);
        CircularBuffer(cb_out).push_back(1);
    }
}
