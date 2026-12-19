// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused residual-stream program, reader: this core's K hidden tiles of the 3 streams, of the written block output
// (a write) and of each read's norm weight (rows replicated); the ones tile; then, per read, waits until all N cores
// have delivered their partial (semaphore r) and hands the gathered tiles to compute.
// Compile-time args: 0 K, 1 N, 2 write, 3 reads, 4 D tiles, 5 y page bytes; TensorAccessorArgs of S, y, nw0, nw1, z.
// Runtime args: addresses of S, y, nw0, nw1; first hidden tile k0; semaphore ids of reads 0, 1; address of z.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "cbs.h"

using namespace resid;

namespace {
constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr bool do_write = get_compile_time_arg_val(2) != 0;
constexpr uint32_t reads = get_compile_time_arg_val(3);
constexpr uint32_t DT = get_compile_time_arg_val(4);
constexpr uint32_t y_bytes = get_compile_time_arg_val(5);
constexpr uint32_t G = (N + 3) / 4;
#ifndef RESID_NS
#define RESID_NS 3
#endif
constexpr uint32_t NS = RESID_NS;
#ifndef RESID_YP
#define RESID_YP 1
#endif
constexpr uint32_t YP = RESID_YP;  // y parts: the TP cards' gathered partials [YP, 1, rows, D] (summed in order)
#ifndef RESID_SP
#define RESID_SP 1
#endif
constexpr uint32_t SP = RESID_SP;  // S parts (one stream only): gathered partials [SP, 1, rows, D] summed in order (N18)
#ifndef RESID_Z
#define RESID_Z 0
#endif
constexpr bool has_z = RESID_Z != 0;  // a write's replicated term z [1, 1, rows, D] fp32 (N18)
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nw_addr[2] = {get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1)};
    a += 2;
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t sem[2] = {get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1)};
    a += 2;
    const uint32_t z_addr = get_arg_val<uint32_t>(a++);

    constexpr auto s_args = TensorAccessorArgs<6>();
    constexpr auto y_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto n0_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto n1_args = TensorAccessorArgs<n0_args.next_compile_time_args_offset()>();
    const auto S = TensorAccessor(s_args, s_addr);
    const auto Y = TensorAccessor(y_args, y_addr);
    const auto NW0 = TensorAccessor(n0_args, nw_addr[0]);
    const auto NW1 = TensorAccessor(n1_args, nw_addr[1]);
    constexpr auto z_args = TensorAccessorArgs<n1_args.next_compile_time_args_offset()>();
    const auto Z = TensorAccessor(z_args, z_addr);

    CircularBuffer(cb_s).reserve_back(NS * SP * K);
    const uint32_t ls = CircularBuffer(cb_s).get_write_ptr();
    for (uint32_t s = 0; s < NS * SP; ++s) {
        for (uint32_t k = 0; k < K; ++k) {
            noc_async_read(S.get_noc_addr(s * DT + k0 + k), ls + (s * K + k) * fp32_tile_bytes, fp32_tile_bytes);
        }
    }
    if constexpr (do_write) {
        CircularBuffer(cb_y).reserve_back(YP * K);
        const uint32_t ly = CircularBuffer(cb_y).get_write_ptr();
        for (uint32_t p = 0; p < YP; ++p) {
            for (uint32_t k = 0; k < K; ++k) {
                noc_async_read(Y.get_noc_addr(p * DT + k0 + k), ly + (p * K + k) * y_bytes, y_bytes);
            }
        }
        if constexpr (has_z) {
            CircularBuffer(cb_z).reserve_back(K);
            const uint32_t lz = CircularBuffer(cb_z).get_write_ptr();
            for (uint32_t k = 0; k < K; ++k) {
                noc_async_read(Z.get_noc_addr(k0 + k), lz + k * fp32_tile_bytes, fp32_tile_bytes);
            }
        }
    }
    if constexpr (reads > 0) {
        CircularBuffer(cb_nw).reserve_back(reads * K);
        const uint32_t ln = CircularBuffer(cb_nw).get_write_ptr();
        for (uint32_t k = 0; k < K; ++k) {
            noc_async_read(NW0.get_noc_addr(k0 + k), ln + k * fp32_tile_bytes, fp32_tile_bytes);
            if constexpr (reads > 1) {
                noc_async_read(NW1.get_noc_addr(k0 + k), ln + (K + k) * fp32_tile_bytes, fp32_tile_bytes);
            }
        }
        CircularBuffer(cb_one).reserve_back(1);
        CoreLocalMem<volatile uint32_t> one(CircularBuffer(cb_one).get_write_ptr());
        for (uint32_t i = 0; i < fp32_tile_bytes / 4; ++i) {
            one[i] = 0x3F800000u;
        }
        CircularBuffer(cb_one).push_back(1);
    }
    noc_async_read_barrier();
    CircularBuffer(cb_s).push_back(NS * SP * K);
    if constexpr (do_write) {
        CircularBuffer(cb_y).push_back(YP * K);
        if constexpr (has_z) {
            CircularBuffer(cb_z).push_back(K);
        }
    }
    if constexpr (reads > 0) {
        CircularBuffer(cb_nw).push_back(reads * K);
    }
    for (uint32_t r = 0; r < reads; ++r) {
        CircularBuffer(cb_gat).reserve_back(G);
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem[r]));
        noc_semaphore_wait(sp, N);
        noc_semaphore_set(sp, 0);
        CircularBuffer(cb_gat).push_back(G);
    }
}
