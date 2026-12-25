// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// N47: each head's q / k prologue once per dv pair (inventory F8, the in-pair split; on when GDP_QK_SPLIT is defined,
// which gdp_step does by default with the N19 dv split; NC95_GDP_QKW=none keeps the duplicated form). Without it both
// halves of a head read, convolve and l2-normalise all 16 q / k tiles. Here half 0 owns norms {0 = q, 1 = k_0} and
// half 1 owns {2 = k_1, 3 = k_2} (norm n = conv tiles 4n..4n+3; the v tiles stay per half): each half reads,
// assembles, convolves and normalises only its own 8 q / k tiles and writes its own q / k window / history columns.
// After its own l2 norms the writer NoC-writes its 16 fp32 hi / lo row tiles (64 KB: whole tiles, so the receiver's
// padding rows are finite) into the same CB slots of the other half's cb_qh / ql / kh / kl (same L1 addresses: every
// core's CBs start empty and are pushed in the same order), semaphore 3 + 1 there, waits for its own, then hands the
// compute a token (cb_qkx); the compute waits for it before the k columns (transposed locally from all 12 k rows).
// Bitwise: each tile keeps the step's LLK sequence on the same inputs; only the core that runs it changes.
// The CBs keep their sizes and push order; a slot this half does not compute is reserved and pushed without a pack.
#pragma once

#include <cstdint>

namespace gdp_qk {
#ifdef GDP_QK_SPLIT
constexpr bool on = true;
#else
constexpr bool on = false;
#endif
constexpr uint32_t cb_qkx = 41;  // writer -> compute: the other half's rows have landed (1 page, no data)
constexpr uint32_t sem_qkx = 3;  // the other half's rows written into this core's CBs

// norm n (0 = q, 1..3 = k_0..k_2) computed on half d
inline constexpr bool owns_norm(uint32_t n, uint32_t d) { return (n >> 1) == d; }
// conv tile g (cbs.h Split order: q 0..3, k 4..15, v 16..) read / convolved on half d
inline constexpr bool owns_tile(uint32_t g, uint32_t d) { return !on || g >= 16 || owns_norm(g >> 2, d); }
}  // namespace gdp_qk
