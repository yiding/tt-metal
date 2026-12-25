// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 indexed experts, writer.
//   A role: per hidden column, row t(s) of each valid slot's h tile (one h tile per expert group, N20) -> row s%32 of compact tile s/32; the relu^2'd
//           compact column -> k slot (n % KQ) of cb_h on the LT B cores of quarter n / KQ (+ their sem_h).
//   B role: waits for this core's k quarter of the compact h (cb_h, sem_h); row s%32 of each valid slot's partial o -> row t of P_j (j = s % KK, t = s / KK; rows of slots off this
//           card zero); then the weighted partial to the owner's cb_rcv slot q-1 (+ sem_p), or (owner) the output.
//   Output (owner, q = 0): rows 0..T-1 of the summed tile, and zeros in the tile's padding rows T..31 (the compute's
//           padding rows are L1 leftovers of P_j / W_j, possibly non-finite; downstream kernels must not see them).
// Compile-time args: 0 T, 1 KK, 2 LT, 3 KQ, 4 Q, 5 CT; TensorAccessorArgs of the output.
// Runtime args: out address; is_a, n0, nA; m, q; sem_h, sem_p; owner NoC (4); then LT destination NoCs (4 each):
// NoC 0 x, y, NoC 1 x, y (this kernel's NoC pair is used).
// XIDX_GATHER (N49 / B1 stage 2, with XIDX_OUT_RM; tt/fused/line_gather): the output is the gathered [2, 1, T, L]
// (this rank's rows = pages rank * T + t) and each owner's row segment (column tile m: 128 bytes of row t) also goes to
// its link's transport-core staging (row t at staging + t * H + (m * 128) % H); after the writes landed the owner
// raises the link core's ready semaphore (program semaphore XIDX_GATHER_READY_SEM). Extra runtime args after the LT
// destination NoCs: rank, staging address, H, link core NoC 0 x, y, NoC 1 x, y.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "cbs.h"
#include "xidx_zone.h"

using namespace xidx;

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t KK = get_compile_time_arg_val(1);
constexpr uint32_t LT = get_compile_time_arg_val(2);
constexpr uint32_t KQ = get_compile_time_arg_val(3);
constexpr uint32_t Q = get_compile_time_arg_val(4);
constexpr uint32_t CT = get_compile_time_arg_val(5);
constexpr uint32_t fp32_face_bytes = 1024, fp32_row_bytes = 64;
static_assert(T >= 1 && T <= 16, "output rows inside the top faces");
#ifndef XIDX_OUT_RM
#define XIDX_OUT_RM 0
#endif
constexpr bool out_rm = XIDX_OUT_RM != 0;  // N39: output as row-major fp32 [1, 1, T, L] live rows (page = row)
}  // namespace

void kernel_main() {
    XZONE("x-wr-all")
    uint32_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t is_a = get_arg_val<uint32_t>(a++);
    const uint32_t n0 = get_arg_val<uint32_t>(a++);
    const uint32_t nA = get_arg_val<uint32_t>(a++);
    const uint32_t m = get_arg_val<uint32_t>(a++);
    const uint32_t q = get_arg_val<uint32_t>(a++);
    const uint32_t sem_h = get_arg_val<uint32_t>(a++);
    const uint32_t sem_p = get_arg_val<uint32_t>(a++);
    const uint32_t owner_x = get_arg_val<uint32_t>(a + 2 * noc_index), owner_y = get_arg_val<uint32_t>(a + 2 * noc_index + 1);
    a += 4;
    const uint32_t dst_base = a;
    constexpr auto out_args = TensorAccessorArgs<6>();
    const auto OUT = TensorAccessor(out_args, out_addr);

    // the owner's zero source for the output padding rows (filled while the experts run)
    uint32_t zero_l1 = 0;
    if (!out_rm && q == 0) {
        CircularBuffer(cb_zero).reserve_back(1);
        zero_l1 = CircularBuffer(cb_zero).get_write_ptr();
        CoreLocalMem<volatile uint32_t> z(zero_l1);
        for (uint32_t w = 0; w < 2 * fp32_face_bytes / 4; ++w) {
            z[w] = 0;
        }
    }

    CircularBuffer(cb_ctl).wait_front(1);
    CoreLocalMem<volatile uint32_t> ctl(CircularBuffer(cb_ctl).get_read_ptr());
    const uint32_t nv = ctl[0];
    const uint32_t nu = ctl[1];  // N20: expert groups (cb_ctl layout: reader.cpp)

    const uint32_t h_base = CircularBuffer(cb_h).get_write_ptr();  // the same L1 address on every core
    if (is_a) {
        for (uint32_t c = 0; c < nA; ++c) {
#if defined(XIDX_SWEEP)
            const uint32_t n = n0 + (c + ((n0 / nA) >> 2)) % nA;  // XI1: the reader's column order (reader.cpp)
#else
            const uint32_t n = n0 + c;
#endif
            CircularBuffer(cb_hc).reserve_back(CT);
            CoreLocalMem<volatile uint32_t> hc(CircularBuffer(cb_hc).get_write_ptr());
            XZB("x-wr-hc")
            for (uint32_t u = 0; u < nu; ++u) {  // the group's h tile: row t(s) of each of its slots
                CircularBuffer(cb_hs).wait_front(1);
                CoreLocalMem<volatile uint32_t> hs(CircularBuffer(cb_hs).get_read_ptr());
                for (uint32_t i = ctl[2 + nv + u]; i < ctl[2 + nv + u + 1]; ++i) {
                    const uint32_t s = ctl[2 + i];
                    for (uint32_t f = 0; f < 2; ++f) {  // bf16 row: 8 words per face column
                        const uint32_t src = row_elem(s / KK, f) / 2;
                        const uint32_t dst = (s >> 5) * (bf16_tile_bytes / 4) + row_elem(s & 31, f) / 2;
                        for (uint32_t w = 0; w < 8; ++w) {
                            hc[dst + w] = hs[src + w];
                        }
                    }
                }
                CircularBuffer(cb_hs).pop_front(1);
            }
            XZE
            CircularBuffer(cb_hc).push_back(CT);

            XZB("x-wr-hrw")
            CircularBuffer(cb_hr).wait_front(CT);
            XZE
            const uint32_t src = CircularBuffer(cb_hr).get_read_ptr();
            const uint32_t dst = h_base + (n % KQ) * CT * bf16_tile_bytes;
            XZB("x-wr-xchg")
            for (uint32_t d = 0; d < LT; ++d) {
                const uint32_t x = get_arg_val<uint32_t>(dst_base + 4 * d + 2 * noc_index),
                               y = get_arg_val<uint32_t>(dst_base + 4 * d + 2 * noc_index + 1);
                noc_async_write(src, get_noc_addr(x, y, dst), CT * bf16_tile_bytes);
            }
            noc_async_write_barrier();
            for (uint32_t d = 0; d < LT; ++d) {
                const uint32_t x = get_arg_val<uint32_t>(dst_base + 4 * d + 2 * noc_index),
                               y = get_arg_val<uint32_t>(dst_base + 4 * d + 2 * noc_index + 1);
                noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem_h)), 1);
            }
            XZE
            CircularBuffer(cb_hr).pop_front(CT);
        }
    }

    // B role: the KQ compact h columns of this core's quarter (the A cores' writes, one semaphore increment each)
    CircularBuffer(cb_h).reserve_back(KQ * CT);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_h));
        XZB("x-wr-hw")
        noc_semaphore_wait(sp, KQ);
        XZE
        noc_semaphore_set(sp, 0);
    }
    CircularBuffer(cb_h).push_back(KQ * CT);
    // P_j rows t < T (zero off this card), then each valid slot's partial row
    CircularBuffer(cb_p).reserve_back(KK);
    CoreLocalMem<volatile uint32_t> p(CircularBuffer(cb_p).get_write_ptr());
    XZB("x-wr-pfill")
    for (uint32_t j = 0; j < KK; ++j) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t o = j * 1024 + row_elem(t, f);
                for (uint32_t c = 0; c < 16; ++c) {
                    p[o + c] = 0;
                }
            }
        }
    }
    XZE
    XZB("x-wr-os")
    for (uint32_t u = 0; u < nu; ++u) {  // per group and compact tile of its slots (the compute's o tile order)
        const uint32_t i1 = ctl[2 + nv + u + 1];
        uint32_t i = ctl[2 + nv + u];
        while (i < i1) {
            const uint32_t g = ctl[2 + i] >> 5;
            CircularBuffer(cb_os).wait_front(1);
            CoreLocalMem<volatile uint32_t> os(CircularBuffer(cb_os).get_read_ptr());
            for (; i < i1 && (ctl[2 + i] >> 5) == g; ++i) {
                const uint32_t s = ctl[2 + i];
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t src = row_elem(s & 31, f);
                    const uint32_t dst = (s % KK) * 1024 + row_elem(s / KK, f);
                    for (uint32_t w = 0; w < 16; ++w) {
                        p[dst + w] = os[src + w];
                    }
                }
            }
            CircularBuffer(cb_os).pop_front(1);
        }
    }
    XZE
    CircularBuffer(cb_p).push_back(KK);

    if (q == 0) {
        XZB("x-wr-outw")
        CircularBuffer(cb_out).wait_front(1);
        XZE
        XZONE("x-wr-out")
        const uint32_t src = CircularBuffer(cb_out).get_read_ptr();
        if constexpr (out_rm) {  // row t: column tile m's 32 values at byte m * 128 of page t
#ifdef XIDX_GATHER
            const uint32_t ga = dst_base + 4 * LT;
            const uint32_t rank = get_arg_val<uint32_t>(ga);
            const uint32_t staging = get_arg_val<uint32_t>(ga + 1);
            const uint32_t H = get_arg_val<uint32_t>(ga + 2);
            const uint32_t lx = get_arg_val<uint32_t>(ga + 3 + 2 * noc_index), ly = get_arg_val<uint32_t>(ga + 4 + 2 * noc_index);
            const uint32_t in_link = (m * 2 * fp32_row_bytes) % H;  // a column tile never straddles a link (host-checked)
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t s_l1 = src + f * fp32_face_bytes + t * fp32_row_bytes;
                    noc_async_write(s_l1, OUT.get_noc_addr(rank * T + t, m * 2 * fp32_row_bytes + f * fp32_row_bytes),
                                    fp32_row_bytes);
                    noc_async_write(s_l1, get_noc_addr(lx, ly, staging + t * H + in_link + f * fp32_row_bytes),
                                    fp32_row_bytes);
                }
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(XIDX_GATHER_READY_SEM)), 1);
            noc_async_atomic_barrier();
#else
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(src + f * fp32_face_bytes + t * fp32_row_bytes,
                                    OUT.get_noc_addr(t, m * 2 * fp32_row_bytes + f * fp32_row_bytes), fp32_row_bytes);
                }
            }
#endif
        } else {
        for (uint32_t f = 0; f < 2; ++f) {  // faces 0-1: rows 0..T-1 live, rows T..15 zero
            noc_async_write(src + f * fp32_face_bytes, OUT.get_noc_addr(m, f * fp32_face_bytes), T * fp32_row_bytes);
            if constexpr (T < 16) {
                noc_async_write(zero_l1, OUT.get_noc_addr(m, f * fp32_face_bytes + T * fp32_row_bytes),
                                (16 - T) * fp32_row_bytes);
            }
        }
        noc_async_write(zero_l1, OUT.get_noc_addr(m, 2 * fp32_face_bytes), 2 * fp32_face_bytes);  // faces 2-3
        }
        noc_async_write_barrier();
        CircularBuffer(cb_out).pop_front(1);
    } else {
        XZB("x-wr-partw")
        CircularBuffer(cb_part).wait_front(1);
        XZE
        XZONE("x-wr-send")
        const uint32_t dst = CircularBuffer(cb_rcv).get_write_ptr() + (q - 1) * fp32_tile_bytes;
        noc_async_write(CircularBuffer(cb_part).get_read_ptr(), get_noc_addr(owner_x, owner_y, dst), fp32_tile_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(owner_x, owner_y, get_semaphore(sem_p)), 1);
        noc_async_atomic_barrier();
        CircularBuffer(cb_part).pop_front(1);
    }
    noc_async_atomic_barrier();
}
