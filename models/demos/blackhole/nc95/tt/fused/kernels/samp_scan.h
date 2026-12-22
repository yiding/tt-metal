// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// I3 stage A: block prefilters of the head scans (head_argmax, head_sample). A block is 8 fp32 logits in L1, loaded
// together (no load-use stall) and tested with one integer compare each; the caller runs its exact per-element code on
// a block only when one of them passes, so a prefilter may admit too much but never too little.
#pragma once

#include <stdint.h>

namespace samp {

// is any of p[0..7] >= thr as signed words? For thr > 0 the positive floats >= thr and nothing negative.
FORCE_INLINE bool any_ge_signed(const tt_l1_ptr uint32_t* p, int32_t thr) {
    const int32_t a = p[0], b = p[1], c = p[2], d = p[3], e = p[4], f = p[5], g = p[6], h = p[7];
    return a >= thr || b >= thr || c >= thr || d >= thr || e >= thr || f >= thr || g >= thr || h >= thr;
}
// is any of p[0..7] <= thr as unsigned words? For thr = the bits of a float <= -0: every float >= it, both zeros
// included (positive floats are below 0x80000000, and a negative float's word grows as its value falls).
FORCE_INLINE bool any_le_unsigned(const tt_l1_ptr uint32_t* p, uint32_t thr) {
    const uint32_t a = p[0], b = p[1], c = p[2], d = p[3], e = p[4], f = p[5], g = p[6], h = p[7];
    return a <= thr || b <= thr || c <= thr || d <= thr || e <= thr || f <= thr || g <= thr || h <= thr;
}
// can a logit of the block have key_of(l) >= lkey (samp.h Row::pass)?
FORCE_INLINE bool any_pass(const tt_l1_ptr uint32_t* p, int32_t lkey) {
    if (lkey > 0) {
        return any_ge_signed(p, lkey);
    }
    // lkey <= 0: the bits of the key (0 -> -0, so that both zeros pass)
    return any_le_unsigned(p, lkey == 0 ? 0x80000000u : (static_cast<uint32_t>(lkey) ^ 0x7fffffffu));
}

}  // namespace samp
