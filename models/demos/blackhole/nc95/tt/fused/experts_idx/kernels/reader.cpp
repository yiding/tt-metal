// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 indexed experts, reader. Slot list: valid slots = nonzero slot weight (the route's weights are > 0 on this
// card, 0 off it); their local expert ids from the ids page, grouped by expert (N20: one group per distinct expert;
// cb_ctl = nv, nu, the valid slots in group order, the nu + 1 group starts). Then, per group (its expert's weights):
//   A role (hidden columns n0..n0+nA-1): the latent rows, then per column and group its 24 w1 tiles
//   B role (output column m, k quarter q): per group its KQ w2 tiles (not waiting for h: the writer receives
//           it); the owner (q = 0) then waits for the other quarters' partials.
// Compile-time args: 0 T, 1 KK, 2 LT, 3 HT, 4 KQ, 5 Q, 6 CT, 7 WST, 8 ids bytes, 9 lat face bytes;
// TensorAccessorArgs of lat, w1, w2, ids, ws.
// Runtime args: lat, w1, w2, ids, ws addresses; is_a, n0, nA; m, q; sem_h (unused here), sem_p.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "cbs.h"
#include "../../xlayout/kernels/xlayout.h"
#include "xidx_zone.h"

using namespace xidx;

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t KK = get_compile_time_arg_val(1);
constexpr uint32_t LT = get_compile_time_arg_val(2);
constexpr uint32_t HT = get_compile_time_arg_val(3);
constexpr uint32_t KQ = get_compile_time_arg_val(4);
constexpr uint32_t Q = get_compile_time_arg_val(5);
constexpr uint32_t CT = get_compile_time_arg_val(6);
constexpr uint32_t WST = get_compile_time_arg_val(7);
constexpr uint32_t ids_bytes = get_compile_time_arg_val(8);
constexpr uint32_t lat_face_bytes = get_compile_time_arg_val(9);
constexpr uint32_t S = T * KK;
// N16: banked expert layout (tt/fused/xlayout): w1 units = one column (BW 1, KS 1), w2 units = (column m, k quarter q)
// (BW 1, KS Q), K-major: a (column, slot) w1 read and a (slot) w2 read are one contiguous run in one bank
constexpr uint32_t banked = get_named_compile_time_arg_val("banked");
// N20: verify-row expert dedup: the valid slots of one expert share one w1 / w2 read (dedup 0: one group per slot)
constexpr uint32_t dedup = get_named_compile_time_arg_val("dedup");
constexpr uint32_t map_offset = 512;  // cb_meta bytes: ids (<= 256 B) | expert -> group map (uint8, 3584 experts)
static_assert(S <= max_slots && T <= 16, "slots");
static_assert(ids_bytes <= map_offset, "ids page");
}  // namespace

void kernel_main() {
    XZONE("x-rd-all")
    uint32_t a = 0;
    const uint32_t lat_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ws_addr = get_arg_val<uint32_t>(a++);
    const uint32_t is_a = get_arg_val<uint32_t>(a++);
    const uint32_t n0 = get_arg_val<uint32_t>(a++);
    const uint32_t nA = get_arg_val<uint32_t>(a++);
    const uint32_t m = get_arg_val<uint32_t>(a++);
    const uint32_t q = get_arg_val<uint32_t>(a++);
    const uint32_t sem_h = get_arg_val<uint32_t>(a++);
    const uint32_t sem_p = get_arg_val<uint32_t>(a++);

    constexpr auto lat_args = TensorAccessorArgs<10>();
    constexpr auto w1_args = TensorAccessorArgs<lat_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();
    constexpr auto ws_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto LAT = TensorAccessor(lat_args, lat_addr);
    const auto W1 = TensorAccessor(w1_args, w1_addr);
    const auto W2 = TensorAccessor(w2_args, w2_addr);
    const auto IDS = TensorAccessor(ids_args, ids_addr);
    const auto WS = TensorAccessor(ws_args, ws_addr);

    // slot list
    CircularBuffer(cb_meta).reserve_back(1);
    CircularBuffer(cb_wsraw).reserve_back(WST);
    const uint32_t meta = CircularBuffer(cb_meta).get_write_ptr();
    const uint32_t wsl = CircularBuffer(cb_wsraw).get_write_ptr();
#if defined(XIDX_LAT_EARLY)
    bool lat_pending = false;  // outside the x-rd-ids zone's block: the w1 loop below reads it (zone build)
#endif
    XZB("x-rd-ids")
#if defined(XIDX_LAT_EARLY)
    // XI1: the latent rows do not depend on the route (ids / weights): an A core issues them right behind the route
    // reads, on their own transaction id, and waits only for the route here; the first w1 unit's barrier below
    // covers them (the compute needs both before its first matmul)
    constexpr uint32_t trid_lat = 1, trid_route = 2;
    noc_async_read_set_trid(trid_route);
#endif
    noc_async_read(IDS.get_noc_addr(0), meta, ids_bytes);
    for (uint32_t i = 0; i < WST; ++i) {
        noc_async_read(WS.get_noc_addr(i), wsl + i * fp32_tile_bytes, fp32_tile_bytes);
    }
#if defined(XIDX_LAT_EARLY)
    if (is_a) {
        noc_async_read_set_trid(trid_lat);
        CircularBuffer(cb_lat).reserve_back(LT);
        const uint32_t l1 = CircularBuffer(cb_lat).get_write_ptr();
        for (uint32_t k = 0; k < LT; ++k) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(LAT.get_noc_addr(k, f * 512), l1 + k * bf16_tile_bytes + f * 512, lat_face_bytes);
            }
        }
        lat_pending = true;
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier_with_trid(trid_route);
#else
    noc_async_read_barrier();
#endif
    XZE
    CoreLocalMem<volatile uint16_t> ids(meta);
    CoreLocalMem<volatile uint32_t> wsr(wsl);
    // N20: group the valid slots by expert (first-appearance order, slots ascending within a group): each group's
    // weights are read once. ge[g] = group g's local expert; gi[v] = valid slot v's group. The expert -> group map
    // lives in cb_meta past the ids (uint8, not initialized: an entry counts only if it points back at its expert).
    uint16_t ge[max_slots];
    uint8_t gi[max_slots];
    uint8_t vs[max_slots];
    uint8_t cnt[max_slots + 1];
    CoreLocalMem<volatile uint8_t> gmap(meta + map_offset);
    uint32_t nv = 0, nu = 0;
    XZB("x-rd-group")
    for (uint32_t s = 0; s < S; ++s) {
        if (wsr[(s >> 5) * 1024 + row_elem(s & 31, 0)] != 0) {
            const uint32_t e = ids[s];
            uint32_t g = nu;
            if constexpr (dedup) {
                const uint32_t c = gmap[e];
                if (c < nu && ge[c] == e) {
                    g = c;
                }
            }
            if (g == nu) {
                ge[nu] = e;
                cnt[nu] = 0;
                if constexpr (dedup) {
                    gmap[e] = nu;
                }
                ++nu;
            }
            ++cnt[g];
            gi[nv] = g;
            vs[nv] = s;
            ++nv;
        }
    }
    XZE
    CircularBuffer(cb_ctl).reserve_back(1);
    CoreLocalMem<volatile uint32_t> ctl(CircularBuffer(cb_ctl).get_write_ptr());
    ctl[0] = nv;
    ctl[1] = nu;
    {  // group starts (ctl[2 + nv + g], g = 0..nu), then the slots in group order (ctl[2 + i])
        uint32_t o = 0;
        for (uint32_t g = 0; g < nu; ++g) {
            const uint32_t c = cnt[g];
            ctl[2 + nv + g] = o;
            cnt[g] = o;
            o += c;
        }
        ctl[2 + nv + nu] = o;
        for (uint32_t v = 0; v < nv; ++v) {
            ctl[2 + cnt[gi[v]]++] = vs[v];
        }
    }
    CircularBuffer(cb_ctl).push_back(1);

    // W_j: row t = ws[t*KK + j] on every column (rows >= T unused). (XI1 q3: moving this fill to the writer lost
    // against XIDX_LAT_EARLY at 1-3 streams; kept here.)
    CircularBuffer(cb_w).reserve_back(KK);
    {
        XZONE("x-rd-wfill")
        CoreLocalMem<volatile uint32_t> w(CircularBuffer(cb_w).get_write_ptr());
        for (uint32_t j = 0; j < KK; ++j) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t s = t * KK + j;
                const uint32_t v = wsr[(s >> 5) * 1024 + row_elem(s & 31, 0)];
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t o = j * 1024 + row_elem(t, f);
                    for (uint32_t c = 0; c < 16; ++c) {
                        w[o + c] = v;
                    }
                }
            }
        }
    }
    CircularBuffer(cb_w).push_back(KK);

    if (is_a) {
#if !defined(XIDX_LAT_EARLY)
        CircularBuffer(cb_lat).reserve_back(LT);
        const uint32_t l1 = CircularBuffer(cb_lat).get_write_ptr();
        XZB("x-rd-lat")
        for (uint32_t k = 0; k < LT; ++k) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(LAT.get_noc_addr(k, f * 512), l1 + k * bf16_tile_bytes + f * 512, lat_face_bytes);
            }
        }
        noc_async_read_barrier();
        XZE
        CircularBuffer(cb_lat).push_back(LT);
#endif
        for (uint32_t c = 0; c < nA; ++c) {
#if defined(XIDX_SWEEP)
            const uint32_t n = n0 + (c + ((n0 / nA) >> 2)) % nA;  // XI1: A cores 4..7 mod 8 start at their 2nd column
#else
            const uint32_t n = n0 + c;
#endif
            XZB("x-rd-w1c")
            for (uint32_t v = 0; v < nu; ++v) {
                CircularBuffer(cb_w1).reserve_back(LT);
                const uint32_t wl = CircularBuffer(cb_w1).get_write_ptr();
                XZ_IF_BEGIN
                if constexpr (banked) {
                    const auto u = xlayout::unit_of<LT, HT, 1, 1>(ge[v], n, 0, bfp4_tile_bytes);
                    noc_async_read(get_noc_addr_from_bank_id<true>(u.bank, w1_addr + u.offset), wl, LT * bfp4_tile_bytes);
                } else {
                    const uint32_t base = ge[v] * LT;
                    for (uint32_t k = 0; k < LT; ++k) {
                        noc_async_read(W1.get_noc_addr((base + k) * HT + n), wl + k * bfp4_tile_bytes, bfp4_tile_bytes);
                    }
                }
                noc_async_read_barrier();
                XZ_IF_END(c == 0, "x-rd-w1")
#if defined(XIDX_LAT_EARLY)
                if (lat_pending) {  // the barrier above also waited for the latent rows
                    CircularBuffer(cb_lat).push_back(LT);
                    lat_pending = false;
                }
#endif
                CircularBuffer(cb_w1).push_back(LT);
            }
            XZE
        }
#if defined(XIDX_LAT_EARLY)
        if (lat_pending) {  // no group on this card (nu = 0): the compute still waits for the latent rows
            noc_async_read_barrier();
            CircularBuffer(cb_lat).push_back(LT);
        }
#endif
    }

    // B role (the writer receives the compact h; the w2 reads run ahead of it, up to cb_w2's depth)
    for (uint32_t v = 0; v < nu; ++v) {
        CircularBuffer(cb_w2).reserve_back(KQ);
        const uint32_t wl = CircularBuffer(cb_w2).get_write_ptr();
        XZB("x-rd-w2")
        if constexpr (banked) {
            const auto u = xlayout::unit_of<HT, LT, 1, Q>(ge[v], m, q, bfp4_tile_bytes);
            noc_async_read(get_noc_addr_from_bank_id<true>(u.bank, w2_addr + u.offset), wl, KQ * bfp4_tile_bytes);
        } else {
            const uint32_t base = ge[v] * HT + q * KQ;
            for (uint32_t kk = 0; kk < KQ; ++kk) {
                noc_async_read(W2.get_noc_addr((base + kk) * LT + m), wl + kk * bfp4_tile_bytes, bfp4_tile_bytes);
            }
        }
        noc_async_read_barrier();
        XZE
        CircularBuffer(cb_w2).push_back(KQ);
    }
    if (q == 0 && Q > 1) {
        CircularBuffer(cb_rcv).reserve_back(Q - 1);
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p));
        XZB("x-rd-pwait")
        noc_semaphore_wait(sp, Q - 1);
        XZE
        noc_semaphore_set(sp, 0);
        CircularBuffer(cb_rcv).push_back(Q - 1);
    }
}
