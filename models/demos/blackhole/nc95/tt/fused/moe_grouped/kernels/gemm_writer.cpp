// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped GEMM, writer (RISCV_1). The weighted expert rows (cb_out: fp32 tiles, nb2 output tiles per row tile
// and block) to out_sorted (ROW_MAJOR fp32 [cap_rows, latent], the pass-local sorted row s at page s): each real row's
// two 16-column face halves per tile, 64-byte writes. Pad rows are not written.
// N12 #2 (named arg wnoc, gemm_cbs.h): the writer also issues weight reads on NoC1. wnoc 1: it produces cb_w2 (whole w2
// blocks); wnoc 2: K rows [k_own, K) of every w1 / w2 block the reader reserved (sem_go), then sem_done. Either way it
// walks the reader's block sequence and fetches block f + 1 before it drains block f's output rows, so the w2 double
// buffer keeps one block in flight (the compute needs at most one block's rows of cb_out, which holds two).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "gemm_cbs.h"

using namespace nc95_moe_grouped;

namespace {
constexpr uint32_t sched_page_bytes = get_named_compile_time_arg_val("sched_page_bytes");
constexpr uint32_t out_row_bytes = latent_tiles * 32 * 4;
constexpr uint32_t w_tile_bytes = get_named_compile_time_arg_val("w_tile_bytes");
constexpr uint32_t expert_tiles = latent_tiles * hidden_tiles;
constexpr uint32_t k1_from = wnoc == 2 ? latent_tiles - latent_tiles * wsplit8 / 8 : latent_tiles;
constexpr uint32_t k2_from = wnoc == 2 ? hidden_tiles - hidden_tiles * wsplit8 / 8 : 0;
constexpr uint32_t w1_block_bytes = latent_tiles * nb1 * w_tile_bytes;
constexpr uint32_t w2_block_bytes = hidden_tiles * nb2 * w_tile_bytes;

// the drain of one w2 block's output rows (row tiles s0 .. s0 + rc - 1 of a job)
struct Drain {
    bool pending = false;
    uint32_t first, n, s0, rc, b2;
};

template <typename Out>
void drain(const Out& out, const Drain& d) {
    for (uint32_t r = 0; r < d.rc; ++r) {
        cb_wait_front(cb_out, nb2);
        const uint32_t src = get_read_ptr(cb_out);
        const uint32_t row0 = (d.s0 + r) * 32;  // job-local row of the tile's row 0
        const uint32_t live = d.n - row0 < 32 ? d.n - row0 : 32;
        for (uint32_t i = 0; i < live; ++i) {
            const uint32_t s = d.first * 32 + row0 + i;
            for (uint32_t q = 0; q < nb2; ++q) {
                const uint32_t col = (d.b2 * nb2 + q) * 128;
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t face = (i / 16) * 2 + h;
                    noc_async_write(src + q * 4096 + (face * 256 + (i & 15) * 16) * 4, out.get_noc_addr(s, col + h * 64), 64);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, nb2);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t sched_addr = get_arg_val<uint32_t>(1);
    const uint32_t sched_page = get_arg_val<uint32_t>(2);
    const uint32_t rot = get_arg_val<uint32_t>(3);  // the reader's block order rotation

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto sched_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, out_row_bytes);
    const auto sched = TensorAccessor(sched_args, sched_addr, sched_page_bytes);

    cb_reserve_back(cb_wctl, 1);
    const uint32_t ctl_l1 = get_write_ptr(cb_wctl);
    noc_async_read(sched.get_noc_addr(sched_page), ctl_l1, sched_page_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctl_l1);
    const uint32_t jobs = words[0];

    if constexpr (wnoc == 0) {
        for (uint32_t j = 0; j < jobs; ++j) {
            const uint32_t first = words[2 + 3 * j + 1];
            const uint32_t n = words[2 + 3 * j + 2];
            const uint32_t tiles = (n + 31) / 32;
            for (uint32_t s0 = 0; s0 < tiles; s0 += rmax) {
                const uint32_t rc = tiles - s0 < rmax ? tiles - s0 : rmax;
                for (uint32_t i2 = 0; i2 < latent_tiles / nb2; ++i2) {
                    drain(out, Drain{true, first, n, s0, rc, (i2 + rot) % (latent_tiles / nb2)});
                }
            }
        }
        return;
    }

    const uint32_t w1_addr = get_arg_val<uint32_t>(4);
    const uint32_t w2_addr = get_arg_val<uint32_t>(5);
    constexpr auto w1_args = TensorAccessorArgs<sched_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    const auto w1 = TensorAccessor(w1_args, w1_addr, w_tile_bytes);
    const auto w2 = TensorAccessor(w2_args, w2_addr, w_tile_bytes);
    // wnoc 2: the reader's cb_w1 / cb_w2 write pointers, followed here (each CB holds exactly two blocks)
    const uint32_t w1_base = get_write_ptr(cb_w1), w2_base = get_write_ptr(cb_w2);
    uint32_t w1_slot = 0, w2_slot = 0, blocks = 0;
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go));
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done));
    Drain pend;

    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t w_base = words[2 + 3 * j] * expert_tiles;
        const uint32_t first = words[2 + 3 * j + 1];
        const uint32_t n = words[2 + 3 * j + 2];
        const uint32_t tiles = (n + 31) / 32;
        for (uint32_t s0 = 0; s0 < tiles; s0 += rmax) {
            const uint32_t rc = tiles - s0 < rmax ? tiles - s0 : rmax;
            if constexpr (wnoc == 2) {
                for (uint32_t i1 = 0; i1 < hidden_tiles / nb1; ++i1) {
                    const uint32_t b1 = (i1 + rot) % (hidden_tiles / nb1);
                    noc_semaphore_wait_min(go, ++blocks);
                    uint32_t dst = w1_base + w1_slot * w1_block_bytes + k1_from * nb1 * w_tile_bytes;
                    w1_slot ^= 1;
                    for (uint32_t kt = k1_from; kt < latent_tiles; ++kt) {
                        const uint32_t src = w_base + kt * hidden_tiles + b1 * nb1;
                        for (uint32_t q = 0; q < nb1; ++q, dst += w_tile_bytes) {
                            if constexpr (probe != 1) {
                                noc_async_read(w1.get_noc_addr(src + q), dst, w_tile_bytes);
                            }
                        }
                    }
                    noc_async_read_barrier();
                    *done = blocks;
                    if (pend.pending) {
                        drain(out, pend);
                        pend.pending = false;
                    }
                }
            }
            for (uint32_t i2 = 0; i2 < latent_tiles / nb2; ++i2) {
                const uint32_t b2 = (i2 + rot) % (latent_tiles / nb2);
                uint32_t dst;
                if constexpr (wnoc == 2) {
                    noc_semaphore_wait_min(go, ++blocks);
                    dst = w2_base + w2_slot * w2_block_bytes;
                    w2_slot ^= 1;
                } else {
                    cb_reserve_back(cb_w2, hidden_tiles * nb2);
                    dst = get_write_ptr(cb_w2);
                }
                dst += k2_from * nb2 * w_tile_bytes;
                for (uint32_t kt = k2_from; kt < hidden_tiles; ++kt) {
                    const uint32_t src = w_base + kt * latent_tiles + b2 * nb2;
                    for (uint32_t q = 0; q < nb2; ++q, dst += w_tile_bytes) {
                        if constexpr (probe != 1) {
                            noc_async_read(w2.get_noc_addr(src + q), dst, w_tile_bytes);
                        }
                    }
                }
                noc_async_read_barrier();
                if constexpr (wnoc == 2) {
                    *done = blocks;
                } else {
                    cb_push_back(cb_w2, hidden_tiles * nb2);
                }
                if (pend.pending) {
                    drain(out, pend);
                }
                pend = Drain{true, first, n, s0, rc, b2};
            }
        }
    }
    if (pend.pending) {
        drain(out, pend);
    }
}
