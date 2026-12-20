// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused MoE router tail, multi-core form (N40), writer (RISC-V). C cores; core c holds expert tiles
// [c * G, (c + 1) * G); core 0 is the merge core.
//   every core: the top-k of its own experts per row (topk_scan: key desc, ties to the lower id), sorted list into
//               the merge core's cb_lists page c (semaphore 0); later its wu rows 0..T-1 into the merge core's cb_wall
//               at its global tile positions (semaphore 1)
//   merge core: topk_merge of the C lists = the single scan's top-k and order; row t's k-th key to every core's
//               cb_thr (semaphore 2) and its own mask tile; the gathered tile g (wu of the selected experts) for the
//               compute; then the slot glue of writer.cpp from the compute's gw: ids[s] = local id or 0 off this
//               card, ws[s] = gw or 0 off this card; with ROUTE_DENSE also the dense w tiles
// Compile-time args: 0 T, 1 G, 2 C, 3 E (local experts), 4 k, 5 ids write bytes, 6 ws tiles, 7 ET; TensorAccessorArgs
// of w, ids, ws, card offset. Runtime args: w, ids, ws, offset addresses, core index c, then the NoC coordinates
// (noc0 x, y, noc1 x, y) of core 0 .. C-1.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "../../kernels/gdp_dm.h"
#include "cbs.h"
#include "topk_scan.h"

using namespace mroute;

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t G = get_compile_time_arg_val(1);
constexpr uint32_t C = get_compile_time_arg_val(2);
constexpr uint32_t E = get_compile_time_arg_val(3);
constexpr uint32_t KK = get_compile_time_arg_val(4);
constexpr uint32_t ids_bytes = get_compile_time_arg_val(5);
constexpr uint32_t WST = get_compile_time_arg_val(6);
constexpr uint32_t ET = get_compile_time_arg_val(7);
static_assert(T <= 16, "rows inside the top faces");
static_assert(C * G == ET && C <= 32 && G * 32 >= KK, "C cores x G tiles = all experts, k per core");
static_assert(2 * T * KK * 4 <= list_page_bytes, "list page");
constexpr uint32_t page_words = list_page_bytes / 4;
constexpr uint32_t row_bytes = T * 64;  // rows 0..T-1 of one fp32 face
constexpr uint32_t face_bytes = 1024;

// word offset of (row, col) in a 32 x 32 tile, row < 16
constexpr uint32_t top_word(uint32_t row, uint32_t col) { return (col >> 4) * 256 + row * 16 + (col & 15); }

inline uint64_t core_addr(uint32_t c, uint32_t l1) {
    const uint32_t a = 5 + 4 * c + 2 * noc_index;
    return get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), l1);
}

// this core's wu rows 0..T-1 (faces 0-1) to the merge core's cb_wall at tiles [c * G, (c + 1) * G)
inline void send_wu(uint32_t c) {
    CircularBuffer(cb_wu).wait_front(G);
    const uint32_t src = CircularBuffer(cb_wu).get_read_ptr();
    const uint32_t dst = CircularBuffer(cb_wall).get_write_ptr() + c * G * fp32_tile_bytes;
    for (uint32_t i = 0; i < G; ++i) {
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t o = i * fp32_tile_bytes + f * face_bytes;
            noc_async_write(src + o, core_addr(0, dst + o), row_bytes);
        }
    }
    noc_async_write_barrier();
    CircularBuffer(cb_wu).pop_front(G);
}
}  // namespace

void kernel_main() {
    const uint32_t c = get_arg_val<uint32_t>(4);
    const uint32_t lists = CircularBuffer(cb_lists).get_write_ptr();
    const uint32_t mine = lists + c * list_page_bytes;  // core c's page (the same address on every core)

    // local top-k of this core's experts into its page, then (other cores) to the merge core's page c
    CircularBuffer(cb_keys).wait_front(G);
    {
        uint32_t* p = reinterpret_cast<uint32_t*>(mine);
        topk_scan<T, KK>(reinterpret_cast<const uint32_t*>(CircularBuffer(cb_keys).get_read_ptr()), 0, G, p,
                         p + T * KK, c * G * 32);
        asm volatile("" ::: "memory");
    }
    CircularBuffer(cb_keys).pop_front(G);
    if (c != 0) {
        noc_async_write(mine, core_addr(0, mine), 2 * T * KK * 4);
        noc_async_write_barrier();
        noc_semaphore_inc(core_addr(0, get_semaphore(0)), 1);
        send_wu(c);
        noc_semaphore_inc(core_addr(0, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
        return;
    }

    // ---- merge core
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t ids_addr = get_arg_val<uint32_t>(1);
    const uint32_t ws_addr = get_arg_val<uint32_t>(2);
    const uint32_t off_addr = get_arg_val<uint32_t>(3);
    constexpr auto w_args = TensorAccessorArgs<8>();
    constexpr auto ids_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto ws_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto off_args = TensorAccessorArgs<ws_args.next_compile_time_args_offset()>();
    const auto IDS = TensorAccessor(ids_args, ids_addr);
    const auto WS = TensorAccessor(ws_args, ws_addr);
    const auto OFF = TensorAccessor(off_args, off_addr);

    CircularBuffer(cb_off).reserve_back(1);
    const uint32_t off_l1 = CircularBuffer(cb_off).get_write_ptr();
    noc_async_read(OFF.get_noc_addr(0), off_l1, 32);
    CircularBuffer(cb_wall).reserve_back(ET);

    uint32_t top_id[T][KK];
    uint32_t top_key[T][KK];
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(sp, C - 1);
        noc_semaphore_set(sp, 0);
        asm volatile("" ::: "memory");
        topk_merge<T, KK>(reinterpret_cast<const uint32_t*>(lists), page_words, C, &top_key[0][0], &top_id[0][0]);
    }
    // row t's k-th key (fp32 bits) to every core (the compute masks keys - thr >= 0: an exact sign)
    {
        const uint32_t thr_l1 = CircularBuffer(cb_thr).get_write_ptr();
        uint32_t* th = reinterpret_cast<uint32_t*>(thr_l1);
        for (uint32_t t = 0; t < T; ++t) {
            th[t] = unsortable(top_key[t][KK - 1]);
        }
        asm volatile("" ::: "memory");
        for (uint32_t d = 1; d < C; ++d) {
            noc_async_write(thr_l1, core_addr(d, thr_l1), T * 4);
        }
        noc_async_write_barrier();
        for (uint32_t d = 1; d < C; ++d) {
            noc_semaphore_inc(core_addr(d, get_semaphore(2)), 1);
        }
        CircularBuffer(cb_mask).reserve_back(1);
        uint32_t* m = reinterpret_cast<uint32_t*>(CircularBuffer(cb_mask).get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t col = 0; col < 16; ++col) {
                m[t * 16 + col] = th[t];
                m[256 + t * 16 + col] = th[t];
            }
        }
        asm volatile("" ::: "memory");
        CircularBuffer(cb_mask).push_back(1);
    }

    // slot scratch meanwhile
    CircularBuffer(cb_ws).reserve_back(WST);
    CircularBuffer(cb_ids).reserve_back(1);
    const uint32_t ws_l1 = CircularBuffer(cb_ws).get_write_ptr();
    const uint32_t ids_l1 = CircularBuffer(cb_ids).get_write_ptr();
    gdp_dm::fill_words(ws_l1, WST * 1024, 0);

    // every core's wu rows (this core's by a NoC write to itself), then the gathered tile of the selected experts
    send_wu(0);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(sp, C - 1);
        noc_semaphore_set(sp, 0);
    }
    CircularBuffer(cb_wall).push_back(ET);
    {
        CircularBuffer(cb_g).reserve_back(1);
        CoreLocalMem<volatile uint32_t> wall(CircularBuffer(cb_wall).get_read_ptr());
        CoreLocalMem<volatile uint32_t> g(CircularBuffer(cb_g).get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t j = 0; j < KK; ++j) {
                const uint32_t gid = top_id[t][j];
                g[top_word(t, j)] = wall[(gid >> 5) * 1024 + top_word(t, gid & 31)];
            }
        }
        CircularBuffer(cb_g).push_back(1);
    }
    noc_async_read_barrier();
    const uint32_t off = CoreLocalMem<volatile uint32_t>(off_l1)[0];

    CircularBuffer(cb_gw).wait_front(1);
    {
        CoreLocalMem<volatile uint32_t> gw(CircularBuffer(cb_gw).get_read_ptr());
        CoreLocalMem<volatile uint32_t> ws(ws_l1);
        CoreLocalMem<volatile uint16_t> ids(ids_l1);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t j = 0; j < KK; ++j) {
                const uint32_t s = t * KK + j;
                const uint32_t gid = top_id[t][j];
                const bool valid = gid >= off && gid < off + E;
                ids[s] = valid ? static_cast<uint16_t>(gid - off) : 0;
                ws[(s >> 5) * 1024 + gdp_dm::face_element(s & 31, 0)] = valid ? gw[top_word(t, j)] : 0u;
            }
        }
    }
    noc_async_write(ids_l1, IDS.get_noc_addr(0), ids_bytes);
    for (uint32_t i = 0; i < WST; ++i) {
        noc_async_write(ws_l1 + i * fp32_tile_bytes, WS.get_noc_addr(i), fp32_tile_bytes);
    }
#ifdef ROUTE_DENSE
    {
        const auto W = TensorAccessor(w_args, w_addr);
        CircularBuffer(cb_w).wait_front(ET);
        const uint32_t w_l1 = CircularBuffer(cb_w).get_read_ptr();
        for (uint32_t i = 0; i < ET; ++i) {
            noc_async_write(w_l1 + i * fp32_tile_bytes, W.get_noc_addr(i), fp32_tile_bytes);
        }
        noc_async_write_barrier();
        CircularBuffer(cb_w).pop_front(ET);
    }
#else
    (void)w_addr;
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    CircularBuffer(cb_gw).pop_front(1);
}
