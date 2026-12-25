// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused MoE router tail, writer (RISC-V): the top-k of each row's keys and every output.
//   top-k: one scan per row over the expert keys (fp32 bits as sortable uint32; ties keep the lower expert id first),
//          sorted by key (descending) like ttnn.topk(sorted=True); the k-th key per row -> compute (mask = key >= it)
//   w:     the dense routing weights from the compute, fp32 [1, 1, T, E_all] tiles
//   slots: slot s = t*k + j (rank j of row t): ids[s] = local id (gid - card offset) or 0 off this card, uint16
//          row-major [1, 1, 1, S]; ws[s] = w[t, gid] or 0 off this card, fp32 tiles [1, 1, S, 1] (column 0)
// Compile-time args: 0 T, 1 ET (expert tiles, all experts), 2 E (local experts), 3 k, 4 ids write bytes, 5 ws tiles;
// TensorAccessorArgs of w, ids, ws, card offset (uint32 row-major, word 0). Runtime args: their addresses.
//
// ROUTE_REMAP (N38 expert cache, model-dir variant; the default build above is unchanged): a slot's id is the cached slot
// of its global expert from this card's table row (uint16 [512], NOT_CACHED = 0xFFFF -> id 0, weight 0: experts_idx
// reads nothing for it), and the writer also writes the host record (uint32 row-major [1, 1, 1, RW]):
//   words [0, S) global ids, [S, 2S) fp32 weights (the dense w of the slot's expert, every slot),
//   [2S, 2S + T * LT * 16) lat bf16 row-major [T, 32 * LT] (two bf16 per word), the rest zero.
// Extra compile-time args: TensorAccessorArgs of table, record, lat (after the card offset's). Extra runtime args:
// 4 table address, 5 table row (the layer's cached ordinal), 6 record address, 7 lat address. ROUTE_LT = lat tiles.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "../../kernels/gdp_dm.h"
#include "cbs.h"
#include "topk_scan.h"

using namespace mroute;

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t ET = get_compile_time_arg_val(1);
constexpr uint32_t E = get_compile_time_arg_val(2);
constexpr uint32_t KK = get_compile_time_arg_val(3);
constexpr uint32_t ids_bytes = get_compile_time_arg_val(4);
constexpr uint32_t WST = get_compile_time_arg_val(5);
static_assert(T <= 16, "rows inside the top faces");

// word offset of (row, col) in a 32 x 32 tile, row < 16
constexpr uint32_t top_word(uint32_t row, uint32_t col) { return (col >> 4) * 256 + row * 16 + (col & 15); }

// N18: the scan of expert tiles [EH, ET) runs on the reader (its sorted lists arrive in cb_rtop) and is merged here
// per row, ties to this half (the lower ids): the same top-k and order as one scan. EH = ET: one scan here.
#ifndef ROUTE_EH
#define ROUTE_EH ET
#endif
constexpr uint32_t EH = ROUTE_EH;
}  // namespace

void kernel_main() {
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t ids_addr = get_arg_val<uint32_t>(1);
    const uint32_t ws_addr = get_arg_val<uint32_t>(2);
    const uint32_t off_addr = get_arg_val<uint32_t>(3);
    constexpr auto w_args = TensorAccessorArgs<6>();
    constexpr auto ids_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto ws_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto off_args = TensorAccessorArgs<ws_args.next_compile_time_args_offset()>();
    const auto W = TensorAccessor(w_args, w_addr);
    const auto IDS = TensorAccessor(ids_args, ids_addr);
    const auto WS = TensorAccessor(ws_args, ws_addr);
    const auto OFF = TensorAccessor(off_args, off_addr);

    CircularBuffer(cb_off).reserve_back(1);
    const uint32_t off_l1 = CircularBuffer(cb_off).get_write_ptr();
    noc_async_read(OFF.get_noc_addr(0), off_l1, 32);
#if defined(ROUTE_REMAP)
    constexpr uint32_t LT = ROUTE_LT;
    constexpr uint32_t S = T * KK;
    constexpr uint32_t rec_bytes = ((2 * S + T * LT * 16) * 4 + 31) / 32 * 32;
    const uint32_t tab_addr = get_arg_val<uint32_t>(4);
    const uint32_t tab_row = get_arg_val<uint32_t>(5);
    const uint32_t rec_addr = get_arg_val<uint32_t>(6);
    const uint32_t lat_addr = get_arg_val<uint32_t>(7);
    constexpr auto tab_args = TensorAccessorArgs<off_args.next_compile_time_args_offset()>();
    constexpr auto rec_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr auto lat_args = TensorAccessorArgs<rec_args.next_compile_time_args_offset()>();
    const auto TAB = TensorAccessor(tab_args, tab_addr);
    const auto REC = TensorAccessor(rec_args, rec_addr);
    const auto LAT = TensorAccessor(lat_args, lat_addr);
    CircularBuffer(cb_tab).reserve_back(1);
    CircularBuffer(cb_lat).reserve_back(LT);
    CircularBuffer(cb_rec).reserve_back(1);
    const uint32_t tab_l1 = CircularBuffer(cb_tab).get_write_ptr();
    const uint32_t lat_l1 = CircularBuffer(cb_lat).get_write_ptr();
    const uint32_t rec_l1 = CircularBuffer(cb_rec).get_write_ptr();
    noc_async_read(TAB.get_noc_addr(tab_row), tab_l1, 1024);  // 512 x uint16
    for (uint32_t i = 0; i < LT; ++i) {  // rows 0..15 of each lat tile: faces 0 and 1 (the first 1 KB)
        noc_async_read(LAT.get_noc_addr(i), lat_l1 + i * 1024, 1024);
    }
#endif

    // top-k per row: plain (non-volatile) L1 loads, one compare per element on the fast path
    uint32_t top_id[T][KK];
    uint32_t top_key[T][KK];
    CircularBuffer(cb_keys).wait_front(ET);
    {
        const uint32_t* keys = reinterpret_cast<const uint32_t*>(CircularBuffer(cb_keys).get_read_ptr());
        if constexpr (EH < ET) {
            uint32_t a_key[T][KK], a_id[T][KK];
            topk_scan<T, KK>(keys, 0, EH, &a_key[0][0], &a_id[0][0]);
            CircularBuffer(cb_rtop).wait_front(1);
            const uint32_t* rb = reinterpret_cast<const uint32_t*>(CircularBuffer(cb_rtop).get_read_ptr());
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t* bk = rb + t * KK;
                const uint32_t* bi = rb + T * KK + t * KK;
                uint32_t ia = 0, ib = 0;
                for (uint32_t j = 0; j < KK; ++j) {
                    if (a_key[t][ia] >= bk[ib]) {  // ties: the lower ids (this half) first
                        top_key[t][j] = a_key[t][ia];
                        top_id[t][j] = a_id[t][ia++];
                    } else {
                        top_key[t][j] = bk[ib];
                        top_id[t][j] = bi[ib++];
                    }
                }
            }
            CircularBuffer(cb_rtop).pop_front(1);
        } else {
            topk_scan<T, KK>(keys, 0, ET, &top_key[0][0], &top_id[0][0]);
        }
        // the k-th key of each row on every column of its row (the compute masks keys - thr >= 0: an exact sign)
        CircularBuffer(cb_mask).reserve_back(1);
        uint32_t* m = reinterpret_cast<uint32_t*>(CircularBuffer(cb_mask).get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t u = top_key[t][KK - 1];
            const uint32_t thr = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
            for (uint32_t c = 0; c < 16; ++c) {
                m[t * 16 + c] = thr;
                m[256 + t * 16 + c] = thr;
            }
        }
        asm volatile("" ::: "memory");
        CircularBuffer(cb_mask).push_back(1);
    }
    CircularBuffer(cb_keys).pop_front(ET);

    // slot scratch meanwhile
    CircularBuffer(cb_ws).reserve_back(WST);
    CircularBuffer(cb_ids).reserve_back(1);
    const uint32_t ws_l1 = CircularBuffer(cb_ws).get_write_ptr();
    const uint32_t ids_l1 = CircularBuffer(cb_ids).get_write_ptr();
    gdp_dm::fill_words(ws_l1, WST * 1024, 0);
#if defined(ROUTE_REMAP)
    gdp_dm::fill_words(rec_l1, rec_bytes / 4, 0);
#endif
    noc_async_read_barrier();
    const uint32_t off = CoreLocalMem<volatile uint32_t>(off_l1)[0];

    CircularBuffer(cb_w).wait_front(ET);
    const uint32_t w_l1 = CircularBuffer(cb_w).get_read_ptr();
    for (uint32_t i = 0; i < ET; ++i) {
        noc_async_write(w_l1 + i * fp32_tile_bytes, W.get_noc_addr(i), fp32_tile_bytes);
    }
    {
        CoreLocalMem<volatile uint32_t> w(w_l1);
        CoreLocalMem<volatile uint32_t> ws(ws_l1);
        CoreLocalMem<volatile uint16_t> ids(ids_l1);
#if defined(ROUTE_REMAP)
        CoreLocalMem<volatile uint16_t> tab(tab_l1);
        CoreLocalMem<volatile uint32_t> rec(rec_l1);
        CoreLocalMem<volatile uint32_t> lat(lat_l1);
#endif
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t j = 0; j < KK; ++j) {
                const uint32_t s = t * KK + j;
                const uint32_t gid = top_id[t][j];
#if defined(ROUTE_REMAP)
                const uint32_t wv = w[(gid >> 5) * 1024 + top_word(t, gid & 31)];
                const uint16_t slot = tab[gid];
                const bool valid = slot != 0xFFFFu;
                ids[s] = valid ? slot : 0;
                ws[(s >> 5) * 1024 + gdp_dm::face_element(s & 31, 0)] = valid ? wv : 0u;
                rec[s] = gid;
                rec[S + s] = wv;
#else
                const bool valid = gid >= off && gid < off + E;
                ids[s] = valid ? static_cast<uint16_t>(gid - off) : 0;
                ws[(s >> 5) * 1024 + gdp_dm::face_element(s & 31, 0)] =
                    valid ? w[(gid >> 5) * 1024 + top_word(t, gid & 31)] : 0u;
#endif
            }
        }
#if defined(ROUTE_REMAP)
        // lat rows: word (t, i, c) <- tile i, face c / 8, row t, word c % 8 (8 words = 16 bf16 of one face row)
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < LT; ++i) {
                const uint32_t dst = 2 * S + (t * LT + i) * 16;
                const uint32_t src = i * 256 + t * 8;
                for (uint32_t c = 0; c < 8; ++c) {
                    rec[dst + c] = lat[src + c];
                    rec[dst + 8 + c] = lat[src + 128 + c];
                }
            }
        }
#endif
    }
    noc_async_write(ids_l1, IDS.get_noc_addr(0), ids_bytes);
    for (uint32_t i = 0; i < WST; ++i) {
        noc_async_write(ws_l1 + i * fp32_tile_bytes, WS.get_noc_addr(i), fp32_tile_bytes);
    }
#if defined(ROUTE_REMAP)
    noc_async_write(rec_l1, REC.get_noc_addr(0), rec_bytes);
#endif
    noc_async_write_barrier();
    CircularBuffer(cb_w).pop_front(ET);
}
