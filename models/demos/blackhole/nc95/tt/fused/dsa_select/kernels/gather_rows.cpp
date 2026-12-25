// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_gather v2 (N30, data movement only): the selected keys' rows of the packed row-major cache
// kvp [1, 1, Smax, 512] = [V | K] (one 1 KB page per key) into dense tiles vg / kg [1, R, 2048, 256] -- unit (r, j) =
// selected slots 32 j .. 32 j + 31 of row r (indices uint32 [1, 1, R, 2048] row-major; 0xFFFFFFFF = sentinel -> a
// zero row, masked: padding audit 12-25, it used to read cache row 0, which in the paged pool is the null block and
// in any form is not this row's key, so a non-finite value there became NaN scores through q . k + (-inf)). One 1 KB read per key (the tile-layout gather needs 32 reads of 64 B), then the 32 B face-row pieces
// are copied into the 16 tiles on the RISC (an exact copy, like `gather.cpp`: the unpacker / packer tilize flushes
// denormals and -0 and quiets NaNs). Both data-movement RISCs of a core run this kernel on different units, each also
// writing its units' additive mask tiles of mask [1, R, 1, 2048] fp32 (row 0: 0, or -inf for a sentinel).
// Reads of the next unit are issued before the current unit's copy (two scratch buffers).
// Named `half` (N30 A/B): 0 = whole rows (V and K tiles + mask); 1 = V half only (512 B reads, vg + mask); 2 = K half
// only (kg). With 1 / 2 the core's two RISCs take the same units, one half each.
// Compile-time args: TensorAccessorArgs idx, kvp, kg, vg, mask. Named: cb_g, half.
// Runtime args: idx, kvp, kg, vg, mask addresses, first unit, unit stride, unit count.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");  // 2 x (32 KB scratch + 128 B ids) + 32 KB tiles + 4 KB mask
constexpr uint32_t units_per_row = 2048 / 32;
constexpr uint32_t half = get_named_compile_time_arg_val("half");
constexpr uint32_t row_bytes = half ? 512 : 1024, tile_bytes = 2048, face_bytes = 512;
constexpr uint32_t col0 = half == 2 ? 512 : 0;  // byte offset of the read in the 1 KB page
constexpr uint32_t ntiles = half ? 8 : 16;
constexpr uint32_t scratch_bytes = 32 * 1024;
}  // namespace

void kernel_main() {
    const uint32_t idx_addr = get_arg_val<uint32_t>(0);
    const uint32_t kvp_addr = get_arg_val<uint32_t>(1);
    const uint32_t kg_addr = get_arg_val<uint32_t>(2);
    const uint32_t vg_addr = get_arg_val<uint32_t>(3);
    const uint32_t mask_addr = get_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t stride = get_arg_val<uint32_t>(6);
    const uint32_t total = get_arg_val<uint32_t>(7);
    constexpr auto idx_args = TensorAccessorArgs<0>();
    constexpr auto kvp_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto kg_args = TensorAccessorArgs<kvp_args.next_compile_time_args_offset()>();
    constexpr auto vg_args = TensorAccessorArgs<kg_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<vg_args.next_compile_time_args_offset()>();
    const auto idx = TensorAccessor(idx_args, idx_addr);
    const auto kvp = TensorAccessor(kvp_args, kvp_addr);
    const auto kg = TensorAccessor(kg_args, kg_addr);
    const auto vg = TensorAccessor(vg_args, vg_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);

    cb_reserve_back(cb_g, 1);
    const uint32_t base = (get_write_ptr(cb_g) + 63) & ~63u;
    const uint32_t scratch[2] = {base, base + scratch_bytes};
    const uint32_t ids_l1[2] = {base + 2 * scratch_bytes, base + 2 * scratch_bytes + 128};
    const uint32_t tiles = base + 2 * scratch_bytes + 256;
    const uint32_t mask_l1 = tiles + 16 * tile_bytes;
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);
    for (uint32_t i = 0; i < 1024; ++i) {
        m[i] = 0;
    }

    // issue the reads of unit u into buffer b (the ids first: the row addresses depend on them)
    auto issue = [&](uint32_t u, uint32_t b) {
        const uint32_t r = u / units_per_row, j = u % units_per_row;
        noc_async_read(idx.get_noc_addr(r, j * 128), ids_l1[b], 128);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1[b]);
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t id = ids[c];
            if (id == 0xFFFFFFFFu) {  // padding audit 12-25: a sentinel's row is zeros, not cache row 0 (see header)
                volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch[b] + c * row_bytes);
                for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                    z[w] = 0;
                }
            } else {
                noc_async_read(kvp.get_noc_addr(id, col0), scratch[b] + c * row_bytes, row_bytes);
            }
        }
    };

    uint32_t b = 0;
    if (first < total) {
        issue(first, 0);
    }
    for (uint32_t u = first; u < total; u += stride) {
        noc_async_read_barrier();  // unit u's rows (and nothing of the next unit yet)
        noc_async_write_barrier();  // the previous unit's tiles / mask left
        // copy: key c's 32 B piece of column tile ct (0..7 V, 8..15 K), face half f -> tile ct, face row c
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t src_row = scratch[b] + c * row_bytes;
            const uint32_t dst_row = tiles + ((c >> 4) * 2) * face_bytes + (c & 15) * 32;
            for (uint32_t ct = 0; ct < ntiles; ++ct) {
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_row + ct * 64 + f * 32);
                    volatile tt_l1_ptr uint32_t* d =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_row + ct * tile_bytes + f * face_bytes);
                    for (uint32_t w = 0; w < 8; ++w) {
                        d[w] = s[w];
                    }
                }
            }
        }
        const uint32_t un = u + stride;
        if (un < total) {
            issue(un, b ^ 1);  // overlaps the writes below
        }
        const uint32_t r = u / units_per_row, j = u % units_per_row;
        const uint32_t tile0 = (r * units_per_row + j) * 8;
        for (uint32_t ct = 0; ct < 8; ++ct) {
            if constexpr (half == 0) {
                noc_async_write(tiles + ct * tile_bytes, vg.get_noc_addr(tile0 + ct), tile_bytes);
                noc_async_write(tiles + (8 + ct) * tile_bytes, kg.get_noc_addr(tile0 + ct), tile_bytes);
            } else if constexpr (half == 1) {
                noc_async_write(tiles + ct * tile_bytes, vg.get_noc_addr(tile0 + ct), tile_bytes);
            } else {
                noc_async_write(tiles + ct * tile_bytes, kg.get_noc_addr(tile0 + ct), tile_bytes);
            }
        }
        if constexpr (half != 2) {
            volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1[b]);
            for (uint32_t c = 0; c < 32; ++c) {
                m[(c >> 4) * 256 + (c & 15)] = ids[c] == 0xFFFFFFFFu ? 0xFF800000u : 0u;
            }
            noc_async_write(mask_l1, mask.get_noc_addr(r * units_per_row + j), 4096);
        }
        b ^= 1;
    }
    noc_async_write_barrier();
}
