// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill qk_tail program R, compute (16-bit dest, as rotary_embedding_hf): per item the RoPE mirror on the two
// tiles, then their untilize (cb_rope_rows). Runtime args: 0 items.

#include "../../qsa_block/kernels/rope_mirror.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "qk_cbs.h"

using namespace qk_tail;

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    CircularBuffer(cb_scalar).wait_front(1);
    compute_kernel_hw_startup(cb_rot, cb_scalar, cb_rot_neg);
    for (uint32_t item = 0; item < items; ++item) {
        rope64_rows<cb_in, cb_rot, cb_cos, cb_sin, cb_scalar, cb_rot_neg, cb_xcos, cb_rsin, cb_out>(1);
        compute_kernel_lib::untilize<rope_tiles, cb_out, cb_rope_rows>(1);
    }
}
