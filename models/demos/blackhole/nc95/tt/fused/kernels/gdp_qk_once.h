// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// N47 probe (timing what-if, gdp_step only; off unless GDP_QKW is defined): each head's q / k prologue once per dv
// pair (inventory F8, the in-pair split). With the N19 dv split both halves of a head read, convolve and l2-normalise
// all 16 q / k tiles. Here half 0 owns norms {0 = q, 1 = k_0} and half 1 owns {2 = k_1, 3 = k_2} (norm n = conv tiles
// 4n..4n+3; the v tiles stay per half): each half reads, assembles, convolves and normalises only its own 8 q / k tiles.
//   GDP_QKW 1 ("none", the ceiling): no exchange. The recurrence reads only this half's own normalised tiles (k_i and
//     q mapped onto owned norms, `kmap` / `q_from_k`): finite, deliberately WRONG output, the same tile-op counts as
//     the real step.
//   GDP_QKW 2 ("xfer"): the exchange a build would need. After its own l2 norms the writer NoC-writes its 16 fp32
//     hi / lo row tiles (64 KB: whole tiles, so the receiver's padding rows are finite) into the same CB slots of the
//     other half's cb_qh / ql / kh / kl (same L1 addresses: every core's CBs start empty), semaphore 3 + 1 there, waits
//     for its own, then hands the compute a token (cb_qkx); the compute waits for it before the k columns. Each tile
//     keeps the LLK sequence of the step on the same inputs (only the core changes), so the output should be bitwise
//     the step's (the simulator check says whether it is).
// The CBs keep their sizes and push order; a slot this half does not compute is reserved and pushed without a pack.
#pragma once

#include <cstdint>

namespace gdp_qk {
#ifdef GDP_QKW
constexpr uint32_t mode = GDP_QKW;
#else
constexpr uint32_t mode = 0;
#endif
static_assert(mode <= 2, "GDP_QKW 1 (none) or 2 (xfer)");
constexpr bool on = mode != 0;
constexpr uint32_t cb_qkx = 41;  // writer -> compute (xfer): the other half's rows have landed (1 page, no data)
constexpr uint32_t sem_qkx = 3;  // the other half's rows written into this core's CBs

// norm n (0 = q, 1..3 = k_0..k_2) computed on half d
inline constexpr bool owns_norm(uint32_t n, uint32_t d) { return (n >> 1) == d; }
// conv tile g (cbs.h Split order: q 0..3, k 4..15, v 16..) read / convolved on half d
inline constexpr bool owns_tile(uint32_t g, uint32_t d) { return !on || g >= 16 || owns_norm(g >> 2, d); }
// "none": the k index (0..2) whose own normalised rows stand in for k_i on half d (half 0 owns k_0 only, half 1 k_1
// and k_2); half 1's q is replaced by its k_1 rows (cb_kh tiles 4..7). Finite, wrong.
inline constexpr uint32_t kmap(uint32_t i, uint32_t d) { return mode != 1 ? i : (d == 0 ? 0 : (i == 0 ? 1 : i)); }
inline constexpr bool q_from_k(uint32_t d) { return mode == 1 && d == 1; }
}  // namespace gdp_qk
