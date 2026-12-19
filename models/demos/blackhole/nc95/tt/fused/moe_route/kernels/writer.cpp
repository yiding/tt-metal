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

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "../../kernels/gdp_dm.h"
#include "cbs.h"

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

inline uint32_t sortable(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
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

    // top-k per row: plain (non-volatile) L1 loads, one compare per element on the fast path
    uint32_t top_id[T][KK];
    uint32_t top_key[T][KK];
    CircularBuffer(cb_keys).wait_front(ET);
    {
        const uint32_t* keys = reinterpret_cast<const uint32_t*>(CircularBuffer(cb_keys).get_read_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t* tk = top_key[t];
            uint32_t* ti = top_id[t];
            uint32_t n = 0;
            uint32_t thr = 0;  // admit anything until k are held
            for (uint32_t i = 0; i < ET; ++i) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t* row = keys + i * 1024 + f * 256 + t * 16;
                    for (uint32_t c = 0; c < 16; ++c) {
                        const uint32_t v = sortable(row[c]);
                        if (v <= thr && n == KK) {
                            continue;
                        }
                        uint32_t p = n < KK ? n++ : KK - 1;
                        while (p > 0 && tk[p - 1] < v) {
                            tk[p] = tk[p - 1];
                            ti[p] = ti[p - 1];
                            --p;
                        }
                        tk[p] = v;
                        ti[p] = i * 32 + f * 16 + c;
                        thr = tk[KK - 1];
                    }
                }
            }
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
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t j = 0; j < KK; ++j) {
                const uint32_t s = t * KK + j;
                const uint32_t gid = top_id[t][j];
                const bool valid = gid >= off && gid < off + E;
                ids[s] = valid ? static_cast<uint16_t>(gid - off) : 0;
                ws[(s >> 5) * 1024 + gdp_dm::face_element(s & 31, 0)] =
                    valid ? w[(gid >> 5) * 1024 + top_word(t, gid & 31)] : 0u;
            }
        }
    }
    noc_async_write(ids_l1, IDS.get_noc_addr(0), ids_bytes);
    for (uint32_t i = 0; i < WST; ++i) {
        noc_async_write(ws_l1 + i * fp32_tile_bytes, WS.get_noc_addr(i), fp32_tile_bytes);
    }
    noc_async_write_barrier();
    CircularBuffer(cb_w).pop_front(ET);
}
