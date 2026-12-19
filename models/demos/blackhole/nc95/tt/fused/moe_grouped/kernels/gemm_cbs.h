// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped GEMM / combine: circular buffer indices and shapes (tt/fused/moe_grouped/__init__.py allocates the
// buffers with these indices and passes the shapes as named compile-time args).

#pragma once

#include <cstdint>

namespace nc95_moe_grouped {
constexpr uint32_t cb_xrm = 0;   // one row tile of gathered x rows, ROW_MAJOR bf16 (latent_tiles pages of 2 KB)
constexpr uint32_t cb_x = 1;     // the sub-job's x row tiles, bf16 tiles [rmax][latent_tiles]
constexpr uint32_t cb_w1 = 2;    // w1 blocks, bfp4_b [latent_tiles][nb1], double-buffered
constexpr uint32_t cb_w2 = 3;    // w2 blocks, bfp4_b [hidden_tiles][nb2], double-buffered
constexpr uint32_t cb_hpre = 4;  // the gate matmul's bf16 output (nb1 tiles), double-buffered
constexpr uint32_t cb_h = 5;     // the sub-job's activated h, bf16 tiles [rmax][hidden_tiles]
constexpr uint32_t cb_wt = 6;    // routing weight tiles, fp32 [rmax] (row i = sorted row i's weight in every column)
constexpr uint32_t cb_out = 7;   // weighted expert rows, fp32 tiles (nb2), double-buffered
constexpr uint32_t cb_ctl = 8;   // the column's schedule page (reader -> compute)
constexpr uint32_t cb_rscr = 9;  // reader scratch: token pages, routing face rows
constexpr uint32_t cb_wctl = 10; // writer scratch: the schedule page

constexpr uint32_t latent_tiles = get_named_compile_time_arg_val("latent_tiles");
constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t nb1 = get_named_compile_time_arg_val("nb1");
constexpr uint32_t nb2 = get_named_compile_time_arg_val("nb2");
constexpr uint32_t rmax = get_named_compile_time_arg_val("rmax");
// timing probe (bench only; 0 in the model): 1 = the reader skips the weight reads, 2 = the compute skips the math,
// 3 = the compute skips the activation (SFPU)
constexpr uint32_t probe = get_named_compile_time_arg_val("probe");
constexpr uint32_t no_token = 0xFFFFFFFFu;
static_assert(hidden_tiles % nb1 == 0 && latent_tiles % nb2 == 0, "whole blocks");
static_assert(nb1 <= 4 && nb2 + 1 <= 4, "half-sync fp32 Dest holds 4 tiles");
}  // namespace nc95_moe_grouped
