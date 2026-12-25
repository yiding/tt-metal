// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused residual-stream program, writer: the new streams (a write); per read, face 0 of this core's partial row
// sums to slot `me` of every core's gather CB (+ that core's semaphore r), then the normed output tiles.
// Compile-time args: 0 K, 1 N, 2 write, 3 reads, 4 D tiles, 5 shard mask (N29: bit r = read r's tiles also go to an
// L1 width-shard, the DRAM-sharded matmul's activation layout), 6 tiles per shard core; TensorAccessorArgs of S', out0,
// out1.
// Runtime args: addresses of S', out0, out1; first hidden tile k0; my index; semaphore ids of reads 0, 1; then per
// core of the N: NoC 0 x, y, NoC 1 x, y (the pair of this kernel's NoC is used); then (N29) the shard buffers' L1
// addresses of reads 0, 1, the shard core count SC and per shard core NoC 0 x, y, NoC 1 x, y.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "cbs.h"
#include "resid_zone.h"  // NX1 measurement zones (off by default)

using namespace resid;

namespace {
constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
// 2: 0 none, 1 the 3 new streams (a write), 2 (N49) a one-stream fold's sum kept as S' [1, 1, rows, D]
constexpr uint32_t sn_mode = get_compile_time_arg_val(2);
constexpr bool do_write = sn_mode != 0;
constexpr uint32_t sn_streams = sn_mode == 2 ? 1 : 3;
constexpr uint32_t reads = get_compile_time_arg_val(3);
constexpr uint32_t DT = get_compile_time_arg_val(4);
constexpr uint32_t shard_mask = get_compile_time_arg_val(5);
constexpr uint32_t TPC = get_compile_time_arg_val(6);
constexpr uint32_t G = (N + 3) / 4;
#ifndef RESID_XC
#define RESID_XC 0
#endif
// C3 (NC95_RESID_C3): the partials gather at core 0 (one write per read + one increment per core, after the writes'
// acknowledgements) and core 0 broadcasts the whole gather region once, then a flag word once (each broadcast without
// path reservation, non-posted, the second only after the first's acknowledgements). Protocol: the NX1 zone build note.
constexpr bool xc = RESID_XC != 0;

// one broadcast write without path reservation (the dataflow API's multicasts all reserve paths: tt-isa-documentation
// 2806afe), non-posted: noc_async_write_barrier counts its n acknowledgements
inline void bcast(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t n) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, bytes, NOC_MULTICAST_WRITE_VC, true /*mcast*/, false /*linked*/, n,
        false /*path reserve*/, false /*posted*/);
}
}  // namespace

void kernel_main() {
    QZONE("rs-wr-all")
    uint32_t a = 0;
    const uint32_t sn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr[2] = {get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1)};
    a += 2;
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t sem[2] = {get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1)};
    a += 2;
    const uint32_t noc_base = a;

    constexpr auto sn_args = TensorAccessorArgs<7>();
    constexpr auto o0_args = TensorAccessorArgs<sn_args.next_compile_time_args_offset()>();
    constexpr auto o1_args = TensorAccessorArgs<o0_args.next_compile_time_args_offset()>();
    const auto SN = TensorAccessor(sn_args, sn_addr);
    const auto O0 = TensorAccessor(o0_args, out_addr[0]);
    const auto O1 = TensorAccessor(o1_args, out_addr[1]);

    // the gather CB's base is the same L1 address on every core (same program, same CB layout)
    const uint32_t gat_base = CircularBuffer(cb_gat).get_write_ptr();
    const uint32_t slot = (me / 4) * fp32_tile_bytes + (me % 4) * face_bytes_fp32;
    if constexpr (xc) {
        // trailing args (after the shard args): mcast rectangle x0 y0 x1 y1 (NoC 0 numbers, the same on NoC 1), the
        // id of the semaphore that holds 1 (the flag broadcast's source)
        const uint32_t xa = noc_base + 4 * N + 3 + 4 * get_arg_val<uint32_t>(noc_base + 4 * N + 2);
        const uint32_t x0 = get_arg_val<uint32_t>(xa), y0 = get_arg_val<uint32_t>(xa + 1),
                       x1 = get_arg_val<uint32_t>(xa + 2), y1 = get_arg_val<uint32_t>(xa + 3);
        const uint32_t one_sem = get_arg_val<uint32_t>(xa + 4);
        const uint32_t rx = get_arg_val<uint32_t>(noc_base + 2 * noc_index),
                       ry = get_arg_val<uint32_t>(noc_base + 2 * noc_index + 1);  // core 0: the root
        if constexpr (reads > 0) {
            QZB("rs-wr-pwait") CircularBuffer(cb_part).wait_front(reads); QZE
            QZONE("rs-wr-send")  // this core's partials to the root's gather slots, then one increment
            const uint32_t src = CircularBuffer(cb_part).get_read_ptr();
            for (uint32_t r = 0; r < reads; ++r) {
                noc_async_write(src + r * fp32_tile_bytes, get_noc_addr(rx, ry, gat_base + r * G * fp32_tile_bytes + slot),
                                face_bytes_fp32);
            }
            noc_async_write_barrier();  // acknowledged = committed in the root's L1, before the increment
            if (me != 0) {
                noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(sem[0])), 1);
            }
            CircularBuffer(cb_part).pop_front(reads);
        }
        if (reads > 0 && me == 0) {
            QZONE("rs-wr-bcast")  // root: every partial landed, one broadcast of the region, one of the flag
            volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem[0]));
            noc_semaphore_wait(g, N - 1);
            noc_semaphore_set(g, 0);
            // its own partials were committed by the send barrier above; its S' writes are issued only after both
            // broadcasts, so neither barrier here waits for DRAM writes (RB1 bench: at 12 rows that wait held all N cores)
            const bool far = noc_index != 0;  // NoC 1: the rectangle from the far corner
            if constexpr (N > 1) {
                bcast(gat_base, get_noc_multicast_addr(far ? x1 : x0, far ? y1 : y0, far ? x0 : x1, far ? y0 : y1, gat_base),
                      reads * G * fp32_tile_bytes, N - 1);
                noc_async_write_barrier();  // every copy committed before the flag
            }
            volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem[1]));
            *f = 1;  // this core's reader
            if constexpr (N > 1) {
                bcast(get_semaphore(one_sem),
                      get_noc_multicast_addr(far ? x1 : x0, far ? y1 : y0, far ? x0 : x1, far ? y0 : y1, get_semaphore(sem[1])),
                      4, N - 1);
            }
        }
        // S' after the exchange on every core (the root: after its broadcasts; the others: after their one increment)
        if constexpr (do_write) {
            QZB("rs-wr-snwait") CircularBuffer(cb_sn).wait_front(sn_streams * K); QZE
            const uint32_t l = CircularBuffer(cb_sn).get_read_ptr();
            for (uint32_t s = 0; s < sn_streams; ++s) {
                for (uint32_t k = 0; k < K; ++k) {
                    noc_async_write(l + (s * K + k) * fp32_tile_bytes, SN.get_noc_addr(s * DT + k0 + k), fp32_tile_bytes);
                }
            }
        }
    }
    for (uint32_t r = 0; r < (xc ? 0 : reads); ++r) {
        QZB("rs-wr-pwait") CircularBuffer(cb_part).wait_front(1); QZE
        QZONE("rs-wr-send")  // this core's partial to every core + their semaphores
        const uint32_t src = CircularBuffer(cb_part).get_read_ptr();
        const uint32_t dst = gat_base + r * G * fp32_tile_bytes + slot;
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index),
                           y = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index + 1);
            noc_async_write(src, get_noc_addr(x, y, dst), face_bytes_fp32);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index),
                           y = get_arg_val<uint32_t>(noc_base + 4 * j + 2 * noc_index + 1);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem[r])), 1);
        }
        CircularBuffer(cb_part).pop_front(1);
    }
    if constexpr (do_write && !xc) {
        QZB("rs-wr-snwait") CircularBuffer(cb_sn).wait_front(sn_streams * K); QZE
        const uint32_t l = CircularBuffer(cb_sn).get_read_ptr();
        for (uint32_t s = 0; s < sn_streams; ++s) {
            for (uint32_t k = 0; k < K; ++k) {
                noc_async_write(l + (s * K + k) * fp32_tile_bytes, SN.get_noc_addr(s * DT + k0 + k), fp32_tile_bytes);
            }
        }
    }
    for (uint32_t r = 0; r < reads; ++r) {
        QZB("rs-wr-owait") CircularBuffer(cb_out).wait_front(K); QZE
        QZONE("rs-wr-out")  // read r's output tiles (and shard copies) written
        const uint32_t l = CircularBuffer(cb_out).get_read_ptr();
        for (uint32_t k = 0; k < K; ++k) {
            const uint64_t d = r == 0 ? O0.get_noc_addr(k0 + k) : O1.get_noc_addr(k0 + k);
            noc_async_write(l + k * bf16_tile_bytes, d, bf16_tile_bytes);
            if (shard_mask & (1u << r)) {  // N29: tile k0+k of the shard: core (k0+k) / TPC, slot (k0+k) % TPC
                const uint32_t t = k0 + k, c = t / TPC;
                const uint32_t sb = noc_base + 4 * N;
                const uint32_t x = get_arg_val<uint32_t>(sb + 3 + 4 * c + 2 * noc_index),
                               y = get_arg_val<uint32_t>(sb + 3 + 4 * c + 2 * noc_index + 1);
                noc_async_write(
                    l + k * bf16_tile_bytes,
                    get_noc_addr(x, y, get_arg_val<uint32_t>(sb + r) + (t % TPC) * bf16_tile_bytes),
                    bf16_tile_bytes);
            }
        }
        noc_async_write_barrier();
        CircularBuffer(cb_out).pop_front(K);
    }
    QZB("rs-wr-fin")
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    QZE
}
