// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 l1_fill (checks only): fill this core's CB 0 (the start of the CB region, `bytes` long) with a 32-bit pattern,
// so the next program's CBs start from known leftovers (e.g. non-finite bf16) instead of whatever was there.
// Runtime: bytes, pattern.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t bytes = get_arg_val<uint32_t>(0);
    const uint32_t pattern = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(0).get_write_ptr());
    for (uint32_t k = 0; k < bytes / 4; ++k) {
        p[k] = pattern;
    }
}
