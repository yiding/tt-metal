// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_score writer. Turns each fp32 score tile (rows 0..R-1 = query rows, 32 keys) into bf16 row-major runs of
// the score tensor [1, 1, R, Sp] (round to nearest even; -inf for a key past the row's position), one NoC write per
// row per batch. Core 0 also writes the top-k search length (uint32 [1, 1, 1, 1]).
// w_tiles = 0 (live bound): the search length is the reader's live bound B; columns >= B are not written.
// w_tiles > 0 (fixed width, N6b): the score tensor is w_tiles * 32 wide, the search length is that fixed width (the
// same for a decode row and the same row inside a verify, so the top-k orders tied keys the same way), and every core
// fills its share of the columns [B, width) of every row with -inf.
// SCORE_RT (N52): the search length and the -inf fill end are the reader's run-time width (mailbox word 3 + rows_max,
// ceil_topk of the device-computed bucket); w_tiles is then the tensor's full width (unused here).
// Compile-time args: TensorAccessorArgs out, bound. Named: rows, kb, w_tiles. Runtime args: 0 out, 1 bound
// addresses, 2 core index, 3 cores.
// LANES (DS3): runtime args 0 core index, 1 cores, then lanes_max slots of (out address, bound address); the reader's
// mailbox names this core's lane, its index in the lane's core group and the group size (the -inf fill and the bound
// word are the group's); an idle core writes nothing.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dsa_select_cbs.h"

using namespace dsa_select;

namespace {
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
constexpr uint32_t w_tiles = get_named_compile_time_arg_val("w_tiles");
constexpr uint32_t stage_bytes = rows_max * kb * 128;  // the staging buffer (excluding the bound word)

inline uint32_t bf16_rne(uint32_t u) { return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16; }
}  // namespace

void kernel_main() {
    cb_wait_front(cb_meta_w, 1);
    volatile tt_l1_ptr uint32_t* mw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_meta_w));
#ifdef LANES
    const uint32_t lane = mw[4 + rows_max];
    if (lane == 0xFFFFFFFFu) {  // an idle core
        cb_pop_front(cb_meta_w, 1);
        return;
    }
    const uint32_t out_addr = get_arg_val<uint32_t>(2 + 2 * lane);
    const uint32_t bound_addr = get_arg_val<uint32_t>(3 + 2 * lane);
    const uint32_t core = mw[5 + rows_max];
    const uint32_t ncores = mw[6 + rows_max];
#else
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t bound_addr = get_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(2);
    const uint32_t ncores = get_arg_val<uint32_t>(3);
#endif
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto bound_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
    const auto bnd = TensorAccessor(bound_args, bound_addr);

    const uint32_t c0 = mw[0], nc = mw[1], bound = mw[2];
#ifdef SCORE_RT
    const uint32_t wend = mw[3 + rows_max] / 32;  // run-time width (tiles)
#else
    const uint32_t wend = w_tiles;
#endif
    uint32_t p[rows];
    for (uint32_t r = 0; r < rows; ++r) {
        p[r] = mw[3 + r];
    }
    cb_pop_front(cb_meta_w, 1);

    cb_reserve_back(cb_stage, 1);
    const uint32_t stage = get_write_ptr(cb_stage);  // rows x kb x 64 B (128 B fp32 debug), then the bound word
    if (core == 0) {
        volatile tt_l1_ptr uint32_t* bw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + rows * kb * 128);
        bw[0] = w_tiles ? wend * 32 : bound;
        noc_async_write(stage + rows * kb * 128, bnd.get_noc_addr(0), 4);
    }
    for (uint32_t b0 = 0; b0 < nc; b0 += kb) {
        const uint32_t kk = nc - b0 < kb ? nc - b0 : kb;
        cb_wait_front(cb_s, kb);
        const uint32_t sa = get_read_ptr(cb_s);
        noc_async_write_barrier();  // the previous batch's rows left the staging buffer
#ifdef SCORE_F32OUT
        for (uint32_t j = 0; j < kk; ++j) {
            volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sa + j * 4096);
            for (uint32_t r = 0; r < rows; ++r) {
                volatile tt_l1_ptr uint32_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + r * kb * 128 + j * 128);
                for (uint32_t c = 0; c < 32; ++c) {
                    dst[c] = tile[(c >> 4) * 256 + r * 16 + (c & 15)];
                }
            }
        }
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_write(stage + r * kb * 128, out.get_noc_addr(r, (c0 + b0) * 128), kk * 128);
        }
        cb_pop_front(cb_s, kb);
        continue;
#endif
        for (uint32_t j = 0; j < kk; ++j) {
            volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sa + j * 4096);
            const uint32_t key0 = (c0 + b0 + j) * 32;
            for (uint32_t r = 0; r < rows; ++r) {
                volatile tt_l1_ptr uint32_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + r * kb * 64 + j * 64);
                for (uint32_t c = 0; c < 32; c += 2) {
                    const uint32_t v0 = tile[(c >> 4) * 256 + r * 16 + (c & 15)];
                    const uint32_t v1 = tile[((c + 1) >> 4) * 256 + r * 16 + ((c + 1) & 15)];
                    const uint32_t lo = key0 + c <= p[r] ? bf16_rne(v0) : neg_inf_bf16;
                    const uint32_t hi = key0 + c + 1 <= p[r] ? bf16_rne(v1) : neg_inf_bf16;
                    dst[c >> 1] = lo | (hi << 16);
                }
            }
        }
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_write(stage + r * kb * 64, out.get_noc_addr(r, (c0 + b0) * 64), kk * 64);
        }
        cb_pop_front(cb_s, kb);
    }
    noc_async_write_barrier();
    if constexpr (w_tiles > 0) {
        // -inf fill of the columns [bound, width): this core's contiguous share of the tiles, every row
        const uint32_t t0 = bound / 32, nt = wend - t0;
        const uint32_t per = (nt + ncores - 1) / ncores;
        const uint32_t a = t0 + core * per < wend ? t0 + core * per : wend;
        const uint32_t b = a + per < wend ? a + per : wend;
        if (a < b) {
            volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
            for (uint32_t i = 0; i < stage_bytes / 4; ++i) {
                f[i] = neg_inf_bf16 | (neg_inf_bf16 << 16);
            }
            constexpr uint32_t chunk_tiles = stage_bytes / 64;
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t t = a; t < b; t += chunk_tiles) {
                    const uint32_t k = b - t < chunk_tiles ? b - t : chunk_tiles;
                    noc_async_write(stage, out.get_noc_addr(r, t * 64), k * 64);
                }
            }
            noc_async_write_barrier();
        }
    }
}
