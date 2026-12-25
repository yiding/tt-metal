// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// N49 test aid (n49_gather_check / n49_ar_micro skew arms): one core spins for `cycles` wall-clock cycles, so the
// device that runs it reaches its next program late (the other chip's transport waits, as under expert imbalance).
// Runtime args: 0 cycles.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t cycles = get_arg_val<uint32_t>(0);
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = *clk;
    while (*clk - t0 < cycles) {
    }
}
