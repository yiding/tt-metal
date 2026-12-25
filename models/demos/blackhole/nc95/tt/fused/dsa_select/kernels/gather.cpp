// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_gather: the selected keys' rows of one tile-layout cache [1, 1, Smax, 256] (K or V; one RISC each) into
// dense tiles out [1, R, 2048, 256] -- unit (r, j) = selected slots 32 j .. 32 j + 31 of row r (indices uint32
// [1, 1, R, 2048] row-major; 0xFFFFFFFF = sentinel -> a zero row (padding audit 12-25; was cache row 0), masked). A key row spans 8 column tiles x 2 faces:
// 16 face-row pieces of 32 B; each is read as its aligned 64 B face-row pair into a scratch line (the NoC keeps the
// source's offset modulo 64) and copied into place. The K-side RISC also writes the unit's additive mask tile of
// mask [1, R, 1, 2048] fp32 (row 0: 0, or -inf for a sentinel; other rows 0).
// Compile-time args: TensorAccessorArgs idx, cache, out, mask. Named: rows, write_mask.
// Runtime args: 0 idx, 1 cache, 2 out, 3 mask addresses, 4 first unit, 5 unit stride, 6 unit count.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dsa_select_cbs.h"

namespace {
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr bool write_mask = get_named_compile_time_arg_val("write_mask") != 0;
constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");  // 8 out tiles + scratch + idx + mask tile
constexpr uint32_t units_per_row = 2048 / 32;
constexpr uint32_t batch = 4;  // keys per read batch
}  // namespace

void kernel_main() {
    const uint32_t idx_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t mask_addr = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t stride = get_arg_val<uint32_t>(5);
    const uint32_t total = get_arg_val<uint32_t>(6);
    constexpr auto idx_args = TensorAccessorArgs<0>();
    constexpr auto cache_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto idx = TensorAccessor(idx_args, idx_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);

    cb_reserve_back(cb_g, 1);
    const uint32_t base = (get_write_ptr(cb_g) + 63) & ~63u;
    const uint32_t tiles = base;                         // 8 x 2 KB out tiles
    const uint32_t scratch = tiles + 8 * 2048;           // batch x 16 x 64 B
    const uint32_t ids_l1 = scratch + batch * 16 * 64;   // 32 x 4 B (128 B)
    const uint32_t mask_l1 = ids_l1 + 128;               // 4 KB fp32 mask tile

    if constexpr (write_mask) {
        volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);
        for (uint32_t i = 0; i < 1024; ++i) {
            m[i] = 0;
        }
    }
    for (uint32_t u = first; u < total; u += stride) {
        const uint32_t r = u / units_per_row, j = u % units_per_row;
        noc_async_read(idx.get_noc_addr(r, j * 128), ids_l1, 128);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
        for (uint32_t c0 = 0; c0 < 32; c0 += batch) {
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t id = ids[c0 + b];
                if (id == 0xFFFFFFFFu) {
                    continue;  // padding audit 12-25: a sentinel's row is written as zeros below (no read)
                }
                const uint32_t key = id;
                const uint32_t tr = key >> 5, q = key & 31;
                const uint32_t off = ((q >> 4) * 2) * 512 + ((q & 15) & ~1u) * 32;  // aligned face-row pair
                for (uint32_t ct = 0; ct < 8; ++ct) {
                    const uint32_t s = scratch + (b * 16 + ct * 2) * 64;
                    noc_async_read(cache.get_noc_addr(tr * 8 + ct, off), s, 64);
                    noc_async_read(cache.get_noc_addr(tr * 8 + ct, off + 512), s + 64, 64);
                }
            }
            noc_async_read_barrier();
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t c = c0 + b;
                const uint32_t id = ids[c];
                const bool sent = id == 0xFFFFFFFFu;
                const uint32_t q = (sent ? 0 : id) & 31;
                const uint32_t half = (q & 1) * 32;
                const uint32_t dst_off = ((c >> 4) * 2) * 512 + (c & 15) * 32;
                for (uint32_t ct = 0; ct < 8; ++ct) {
                    for (uint32_t f = 0; f < 2; ++f) {
                        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            scratch + (b * 16 + ct * 2 + f) * 64 + half);
                        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            tiles + ct * 2048 + dst_off + f * 512);
                        for (uint32_t w = 0; w < 8; ++w) {
                            dst[w] = sent ? 0u : src[w];
                        }
                    }
                }
            }
        }
        noc_async_write_barrier();  // the previous unit's tiles left (before they are overwritten: see below)
        const uint32_t tile0 = (r * units_per_row + j) * 8;
        for (uint32_t ct = 0; ct < 8; ++ct) {
            noc_async_write(tiles + ct * 2048, out.get_noc_addr(tile0 + ct), 2048);
        }
        if constexpr (write_mask) {
            volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);
            for (uint32_t c = 0; c < 32; ++c) {
                m[(c >> 4) * 256 + (c & 15)] = ids[c] == 0xFFFFFFFFu ? 0xFF800000u : 0u;
            }
            noc_async_write(mask_l1, mask.get_noc_addr(r * units_per_row + j), 4096);
        }
        noc_async_write_barrier();
    }
}
