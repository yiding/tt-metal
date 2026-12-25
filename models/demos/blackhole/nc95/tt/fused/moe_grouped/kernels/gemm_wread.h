// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped: the weight block reads shared by the GEMM reader (NoC0) and writer (NoC1, wnoc 2). A block is
// K rows [ka, kb) x nb columns into L1 in [kt][q] order (dst = the first row's slot).
// N16 (named args banked, w2_ks): banked expert layout (tt/fused/xlayout; the experts_idx units): w1 one-column units
// [kt] (BW 1, KS 1), w2 (column, k part) units [kt] (BW 1, KS w2_ks). An nb = 1 block's rows are contiguous runs (one
// read per unit part); wider blocks read single tiles at their banked addresses. Otherwise interleaved pages.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gemm_cbs.h"
#include "../../xlayout/kernels/xlayout.h"

namespace nc95_moe_grouped {
constexpr uint32_t banked = get_named_compile_time_arg_val("banked");
constexpr uint32_t w2_ks = get_named_compile_time_arg_val("w2_ks");
constexpr uint32_t w2_kp = hidden_tiles / w2_ks;

template <typename Acc>
inline void read_w1_block(const Acc& w1, uint32_t addr, uint32_t e, uint32_t b1, uint32_t ka, uint32_t kb, uint32_t dst,
                          uint32_t tile_bytes) {
    if constexpr (probe == 1) {
        return;
    }
    if constexpr (banked) {
        if constexpr (nb1 == 1) {
            const auto u = xlayout::unit_of<latent_tiles, hidden_tiles, 1, 1>(e, b1, 0, tile_bytes);
            noc_async_read(get_noc_addr_from_bank_id<true>(u.bank, addr + u.offset + ka * tile_bytes), dst,
                           (kb - ka) * tile_bytes);
        } else {
            for (uint32_t kt = ka; kt < kb; ++kt) {
                for (uint32_t q = 0; q < nb1; ++q, dst += tile_bytes) {
                    const auto u = xlayout::unit_of<latent_tiles, hidden_tiles, 1, 1>(e, b1 * nb1 + q, 0, tile_bytes);
                    noc_async_read(get_noc_addr_from_bank_id<true>(u.bank, addr + u.offset + kt * tile_bytes), dst,
                                   tile_bytes);
                }
            }
        }
    } else {
        const uint32_t w_base = e * latent_tiles * hidden_tiles;
        for (uint32_t kt = ka; kt < kb; ++kt) {
            const uint32_t src = w_base + kt * hidden_tiles + b1 * nb1;
            for (uint32_t q = 0; q < nb1; ++q, dst += tile_bytes) {
                noc_async_read(w1.get_noc_addr(src + q), dst, tile_bytes);
            }
        }
    }
}

template <typename Acc>
inline void read_w2_block(const Acc& w2, uint32_t addr, uint32_t e, uint32_t b2, uint32_t ka, uint32_t kb, uint32_t dst,
                          uint32_t tile_bytes) {
    if constexpr (probe == 1) {
        return;
    }
    if constexpr (banked) {
        if constexpr (nb2 == 1) {
            for (uint32_t k = ka; k < kb;) {  // one read per unit part the rows touch
                const uint32_t p = k / w2_kp, end = (p + 1) * w2_kp < kb ? (p + 1) * w2_kp : kb;
                const auto u = xlayout::unit_of<hidden_tiles, latent_tiles, 1, w2_ks>(e, b2, p, tile_bytes);
                noc_async_read(get_noc_addr_from_bank_id<true>(u.bank, addr + u.offset + (k - p * w2_kp) * tile_bytes),
                               dst, (end - k) * tile_bytes);
                dst += (end - k) * tile_bytes;
                k = end;
            }
        } else {
            for (uint32_t kt = ka; kt < kb; ++kt) {
                for (uint32_t q = 0; q < nb2; ++q, dst += tile_bytes) {
                    const auto u = xlayout::unit_of<hidden_tiles, latent_tiles, 1, w2_ks>(e, b2 * nb2 + q, kt / w2_kp,
                                                                                         tile_bytes);
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(u.bank, addr + u.offset + (kt % w2_kp) * tile_bytes), dst,
                        tile_bytes);
                }
            }
        }
    } else {
        const uint32_t w_base = e * latent_tiles * hidden_tiles;
        for (uint32_t kt = ka; kt < kb; ++kt) {
            const uint32_t src = w_base + kt * latent_tiles + b2 * nb2;
            for (uint32_t q = 0; q < nb2; ++q, dst += tile_bytes) {
                noc_async_read(w2.get_noc_addr(src + q), dst, tile_bytes);
            }
        }
    }
}
}  // namespace nc95_moe_grouped
