// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped GEMM, reader (RISCV_0). The column's schedule page (job count, row tiles, then per job: local
// expert, first pass-local row tile, rows) -> cb_ctl. Per job, per sub-job of at most rmax row tiles, in the order the
// compute consumes them:
//   - the row tiles' x rows: sorted_tokens pages -> the token of each sorted row; its latent row (ROW_MAJOR bf16) into
//     cb_xrm at the row (pad rows: left as they are, their outputs are never written);
//   - the w1 blocks: tiles (kt, b1 * nb1 + j) of the expert, K-major (plain TILE layout [E, 768, 4096] bfp4_b pages);
//   - the routing weight tiles: rl[token, expert] (this card's routing columns, fp32 TILE) of each sorted row, spread
//     over the row of a fp32 tile (0 for pad rows);
//   - the w2 blocks: tiles (kt, b2 * nb2 + j), K-major.
// N12 #2 (named arg wnoc, gemm_cbs.h): 1 = the w2 blocks are the writer's (NoC1); 2 = the reader reads K rows
// [0, k_own) of every block and pushes it once the writer's rows (semaphore sem_done) have landed.
// Blocks go in rotated order b = (i + rot) % blocks (runtime arg rot; the compute and the writer follow it).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "gemm_cbs.h"

using namespace nc95_moe_grouped;

namespace {
constexpr uint32_t sched_page_bytes = get_named_compile_time_arg_val("sched_page_bytes");
constexpr uint32_t rl_width_tiles = get_named_compile_time_arg_val("rl_width_tiles");
constexpr uint32_t w_tile_bytes = get_named_compile_time_arg_val("w_tile_bytes");
constexpr uint32_t row_bytes = latent_tiles * 32 * 2;
constexpr uint32_t expert_tiles = latent_tiles * hidden_tiles;
// K rows of every w1 / w2 block this RISC reads (wnoc 2: the writer reads the rest)
constexpr uint32_t k1_own = wnoc == 2 ? latent_tiles - latent_tiles * wsplit8 / 8 : latent_tiles;
constexpr uint32_t k2_own = wnoc == 2 ? hidden_tiles - hidden_tiles * wsplit8 / 8 : hidden_tiles;

// wnoc 2: blocks reserved so far (sem_go, read by the writer) and the wait for the writer's half of the current one
uint32_t blocks = 0;
inline void announce() {
    if constexpr (wnoc == 2) {
        ++blocks;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go)) = blocks;
    }
}
inline void await_writer_half() {
    if constexpr (wnoc == 2) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done)), blocks);
    }
}
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t lat_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sched_addr = get_arg_val<uint32_t>(a++);
    const uint32_t tokens_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rl_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sched_page = get_arg_val<uint32_t>(a++);
    const uint32_t token_page0 = get_arg_val<uint32_t>(a++);
    const uint32_t rot = get_arg_val<uint32_t>(a++);  // block order rotation (spreads the cores over the DRAM banks)

    constexpr auto lat_args = TensorAccessorArgs<0>();
    constexpr auto sched_args = TensorAccessorArgs<lat_args.next_compile_time_args_offset()>();
    constexpr auto tokens_args = TensorAccessorArgs<sched_args.next_compile_time_args_offset()>();
    constexpr auto rl_args = TensorAccessorArgs<tokens_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<rl_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    const auto lat = TensorAccessor(lat_args, lat_addr, row_bytes);
    const auto sched = TensorAccessor(sched_args, sched_addr, sched_page_bytes);
    const auto tokens = TensorAccessor(tokens_args, tokens_addr, 128);
    const auto rl = TensorAccessor(rl_args, rl_addr, 4096);
    const auto w1 = TensorAccessor(w1_args, w1_addr, w_tile_bytes);
    const auto w2 = TensorAccessor(w2_args, w2_addr, w_tile_bytes);

    cb_reserve_back(cb_ctl, 1);
    const uint32_t ctl_l1 = get_write_ptr(cb_ctl);
    noc_async_read(sched.get_noc_addr(sched_page), ctl_l1, sched_page_bytes);
    noc_async_read_barrier();
    cb_push_back(cb_ctl, 1);
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctl_l1);
    const uint32_t jobs = words[0];

    cb_reserve_back(cb_rscr, 1);
    const uint32_t tok_l1 = get_write_ptr(cb_rscr);   // rmax token pages
    const uint32_t face_l1 = tok_l1 + rmax * 128;      // 32 routing face rows (64 B each)
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1);

    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t e = words[2 + 3 * j];
        const uint32_t first = words[2 + 3 * j + 1];
        const uint32_t n = words[2 + 3 * j + 2];
        const uint32_t tiles = (n + 31) / 32;
        const uint32_t w_base = e * expert_tiles;
        for (uint32_t s0 = 0; s0 < tiles; s0 += rmax) {
            const uint32_t rc = tiles - s0 < rmax ? tiles - s0 : rmax;
            for (uint32_t r = 0; r < rc; ++r) {
                noc_async_read(tokens.get_noc_addr(token_page0 + first + s0 + r), tok_l1 + r * 128, 128);
            }
            noc_async_read_barrier();
            // x rows
            for (uint32_t r = 0; r < rc; ++r) {
                cb_reserve_back(cb_xrm, latent_tiles);
                const uint32_t dst = get_write_ptr(cb_xrm);
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t t = tok[r * 32 + i];
                    if (t != no_token) {
                        noc_async_read(lat.get_noc_addr(t), dst + i * row_bytes, row_bytes);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_xrm, latent_tiles);
            }
            // w1 blocks
            for (uint32_t i1 = 0; i1 < hidden_tiles / nb1; ++i1) {
                const uint32_t b1 = (i1 + rot) % (hidden_tiles / nb1);
                cb_reserve_back(cb_w1, latent_tiles * nb1);
                announce();
                uint32_t dst = get_write_ptr(cb_w1);
                for (uint32_t kt = 0; kt < k1_own; ++kt) {
                    const uint32_t src = w_base + kt * hidden_tiles + b1 * nb1;
                    for (uint32_t q = 0; q < nb1; ++q, dst += w_tile_bytes) {
                        if constexpr (probe != 1) {
                            noc_async_read(w1.get_noc_addr(src + q), dst, w_tile_bytes);
                        }
                    }
                }
                noc_async_read_barrier();
                await_writer_half();
                cb_push_back(cb_w1, latent_tiles * nb1);
            }
            // routing weight tiles
            cb_reserve_back(cb_wt, rmax);
            const uint32_t wt_l1 = get_write_ptr(cb_wt);
            const uint32_t ec = e & 31, ew = e / 32;
            for (uint32_t r = 0; r < rc; ++r) {
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t t = tok[r * 32 + i];
                    if (t != no_token) {
                        const uint32_t tr = t & 31;
                        const uint32_t face = (tr / 16) * 2 + ec / 16;
                        const uint32_t off = (face * 256 + (tr & 15) * 16) * 4;
                        noc_async_read(rl.get_noc_addr((t / 32) * rl_width_tiles + ew, off), face_l1 + i * 64, 64);
                    }
                }
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wt_l1 + r * 4096);
                volatile tt_l1_ptr uint32_t* fr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face_l1);
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t v = tok[r * 32 + i] != no_token ? fr[i * 16 + (ec & 15)] : 0u;
                    for (uint32_t h = 0; h < 2; ++h) {
                        const uint32_t base = ((i / 16) * 2 + h) * 256 + (i & 15) * 16;
                        for (uint32_t c = 0; c < 16; ++c) {
                            wt[base + c] = v;
                        }
                    }
                }
            }
            cb_push_back(cb_wt, rmax);
            // w2 blocks (wnoc 1: the writer's)
            for (uint32_t i2 = 0; wnoc != 1 && i2 < latent_tiles / nb2; ++i2) {
                const uint32_t b2 = (i2 + rot) % (latent_tiles / nb2);
                cb_reserve_back(cb_w2, hidden_tiles * nb2);
                announce();
                uint32_t dst = get_write_ptr(cb_w2);
                for (uint32_t kt = 0; kt < k2_own; ++kt) {
                    const uint32_t src = w_base + kt * latent_tiles + b2 * nb2;
                    for (uint32_t q = 0; q < nb2; ++q, dst += w_tile_bytes) {
                        if constexpr (probe != 1) {
                            noc_async_read(w2.get_noc_addr(src + q), dst, w_tile_bytes);
                        }
                    }
                }
                noc_async_read_barrier();
                await_writer_half();
                cb_push_back(cb_w2, hidden_tiles * nb2);
            }
        }
    }
}
