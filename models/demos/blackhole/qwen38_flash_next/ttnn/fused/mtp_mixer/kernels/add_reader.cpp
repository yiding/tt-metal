// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 add core reader: reserves the projected-hidden and projected-embedding CBs, waits until `senders`
// matmul cores have raised the semaphore (their tiles have landed), pushes both.
// Compile-time args: 0 h cb, 1 e cb, 2 h tiles, 3 e tiles, 4 semaphore id, 5 senders.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"

void kernel_main() {
    DataflowBuffer h(get_compile_time_arg_val(0));
    DataflowBuffer e(get_compile_time_arg_val(1));
    constexpr uint32_t h_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t e_tiles = get_compile_time_arg_val(3);
    h.reserve_back(h_tiles);
    e.reserve_back(e_tiles);
    Semaphore<> landed(get_compile_time_arg_val(4));
    landed.wait(get_compile_time_arg_val(5));
    h.push_back(h_tiles);
    e.push_back(e_tiles);
}
