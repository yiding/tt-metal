// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N16 expert relayout (load time): interleaved TILE [1, E, KT*32, NT*32] -> the banked unit layout (xlayout.h).
// Per global unit g in [g0, g1): its tiles read (single pages) into L1 in unit order, then one write to its bank.
// Runtime args: src addr, dst (bank buffer) addr, g0, g1.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "xlayout.h"

constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t NT = get_named_compile_time_arg_val("nt");
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t KS = get_named_compile_time_arg_val("ks");
constexpr uint32_t ORDER = get_named_compile_time_arg_val("order");
constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
constexpr uint32_t U = (NT / BW) * KS;
constexpr uint32_t KP = KT / KS;
constexpr uint32_t unit_tiles = BW * KP;

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t dst = get_arg_val<uint32_t>(1);
    const uint32_t g0 = get_arg_val<uint32_t>(2);
    const uint32_t g1 = get_arg_val<uint32_t>(3);
    const auto in = TensorAccessor(TensorAccessorArgs<0>(), src, tile_bytes);
    const uint32_t l1[2] = {get_write_ptr(0), get_write_ptr(0) + unit_tiles * tile_bytes};
    uint32_t b = 0;
    for (uint32_t g = g0; g < g1; ++g, b ^= 1) {
        const uint32_t e = g / U, u = g % U, j = u / KS, p = u % KS;
        for (uint32_t c = 0; c < BW; ++c) {
            for (uint32_t k = 0; k < KP; ++k) {
                const uint32_t page = (e * KT + p * KP + k) * NT + j * BW + c;
                noc_async_read(in.get_noc_addr(page), l1[b] + xlayout::local_index<KT, BW, KS, ORDER>(k, c) * tile_bytes,
                               tile_bytes);
            }
        }
        noc_async_read_barrier();
        noc_async_writes_flushed();  // the other buffer's write has left before it is refilled next unit
        const auto loc = xlayout::unit_of<KT, NT, BW, KS>(e, j, p, tile_bytes);
        noc_async_write(l1[b], get_noc_addr_from_bank_id<true>(loc.bank, dst + loc.offset), unit_tiles * tile_bytes);
    }
    noc_async_write_barrier();
}
