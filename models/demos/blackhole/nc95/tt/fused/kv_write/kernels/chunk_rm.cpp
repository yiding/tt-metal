// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 prefill chunk rows into the packed row-major cache (N30): for each unit = row tile rt of the chunk, the 8 V and
// 8 K tiles of bf16 TILE inputs v / k [1, 1, Tp, 256] are read, their 32 B face-row pieces copied on the RISC into
// 32 rows of 1 KB ([V | K]), and the real rows (chunk row < T) written to pages pos + 32 rt + i of the bf16 ROW_MAJOR
// cache [1, 1, S, 512]. A pure copy (the hardware untilize flushes denormals / -0 and quiets NaNs). Both
// data-movement RISCs run this kernel on different units.
// Compile-time args: TensorAccessorArgs v, k, kvp. Named: cb_g.
// Runtime args: v, k, kvp addresses, first unit, unit stride, unit count, pos, T, lo (N34: chunk rows < lo are a
// continuation's front rows, history already in the cache: not written). Rows T .. Tp - 1 are not written either.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#ifdef PAGED
#include "../../kernels/paged.h"
#endif

namespace {
constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");  // 16 input tiles (32 KB) + 32 rows (32 KB)
#ifdef PAGED
constexpr uint32_t cb_pt = get_named_compile_time_arg_val("cb_pt");  // N54: this RISC's table row
#endif
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 1024;
}  // namespace

void kernel_main() {
    const uint32_t v_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t kvp_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t stride = get_arg_val<uint32_t>(4);
    const uint32_t total = get_arg_val<uint32_t>(5);
    const uint32_t pos = get_arg_val<uint32_t>(6);
    const uint32_t T = get_arg_val<uint32_t>(7);
    const uint32_t lo = get_arg_val<uint32_t>(8);
#ifdef PAGED
    // N54: runtime args 9..12 = table address, lane row, table page bytes, lbs
    cb_reserve_back(cb_pt, 1);
    const nc95_paged::Table pt = nc95_paged::load_args(9, get_write_ptr(cb_pt));
    auto crow = [&](uint32_t g) { return nc95_paged::row(pt, g); };
#else
    auto crow = [](uint32_t g) { return g; };
#endif
    constexpr auto v_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto kvp_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto V = TensorAccessor(v_args, v_addr);
    const auto K = TensorAccessor(k_args, k_addr);
    const auto KVP = TensorAccessor(kvp_args, kvp_addr);

    cb_reserve_back(cb_g, 1);
    const uint32_t tiles = (get_write_ptr(cb_g) + 63) & ~63u;
    const uint32_t rows = tiles + 16 * tile_bytes;
    for (uint32_t u = first; u < total; u += stride) {
        if (32 * u + 32 <= lo) {
            continue;
        }
        if (32 * u >= T) {
            break;  // only padding from here on; T - r0 below would wrap
        }
        for (uint32_t ct = 0; ct < 8; ++ct) {
            noc_async_read(V.get_noc_addr(u * 8 + ct), tiles + ct * tile_bytes, tile_bytes);
            noc_async_read(K.get_noc_addr(u * 8 + ct), tiles + (8 + ct) * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        noc_async_write_barrier();  // the previous unit's rows left
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t src_row = tiles + ((i >> 4) * 2) * face_bytes + (i & 15) * 32;
            for (uint32_t ct = 0; ct < 16; ++ct) {
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* s =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_row + ct * tile_bytes + f * face_bytes);
                    volatile tt_l1_ptr uint32_t* d =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows + i * row_bytes + ct * 64 + f * 32);
                    for (uint32_t w = 0; w < 8; ++w) {
                        d[w] = s[w];
                    }
                }
            }
        }
        const uint32_t r0 = u * 32;
        const uint32_t n = T - r0 < 32 ? T - r0 : 32;
        for (uint32_t i = r0 < lo ? lo - r0 : 0; i < n; ++i) {
            noc_async_write(rows + i * row_bytes, KVP.get_noc_addr(crow(pos + r0 + i)), row_bytes);
        }
    }
    noc_async_write_barrier();
}
