// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused MoE router tail: the per-row top-k scan over a range of expert tiles (RISC-V), shared by the writer and
// (N18 split) the reader. Keys are fp32 bits made sortable as uint32; ties keep the lower expert id first (a later
// equal key is not admitted once k are held, and is inserted after the equal ones otherwise). top_key / top_id are row
// t's sorted lists at [t * KK + j].
#pragma once

#include <cstdint>

namespace mroute {
inline uint32_t sortable(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }

template <uint32_t T, uint32_t KK>
inline void topk_scan(const uint32_t* keys, uint32_t i0, uint32_t i1, uint32_t* top_key, uint32_t* top_id,
                      uint32_t id0 = 0) {
    for (uint32_t t = 0; t < T; ++t) {
        uint32_t* tk = top_key + t * KK;
        uint32_t* ti = top_id + t * KK;
        uint32_t n = 0;
        uint32_t thr = 0;  // admit anything until k are held
        for (uint32_t i = i0; i < i1; ++i) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t* row = keys + i * 1024 + f * 256 + t * 16;
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t v = sortable(row[c]);
                    if (v <= thr && n == KK) {
                        continue;
                    }
                    uint32_t p = n < KK ? n++ : KK - 1;
                    while (p > 0 && tk[p - 1] < v) {
                        tk[p] = tk[p - 1];
                        ti[p] = ti[p - 1];
                        --p;
                    }
                    tk[p] = v;
                    ti[p] = id0 + i * 32 + f * 16 + c;
                    thr = tk[KK - 1];
                }
            }
        }
    }
}

// N40: the top-k of C sorted lists (list c = expert ids above every id of list c - 1, each sorted by (key desc,
// id asc) as topk_scan leaves them): at each rank the largest head key wins, equal keys go to the lowest c (the lower
// ids), so the result is topk_scan's over the union. List c at lists + c * page_words: keys [t * KK + j], then ids
// [T * KK + t * KK + j].
template <uint32_t T, uint32_t KK>
inline void topk_merge(const uint32_t* lists, uint32_t page_words, uint32_t C, uint32_t* top_key, uint32_t* top_id) {
    for (uint32_t t = 0; t < T; ++t) {
        uint32_t head[32];
        for (uint32_t c = 0; c < C; ++c) {
            head[c] = 0;
        }
        for (uint32_t j = 0; j < KK; ++j) {
            uint32_t best = C, bk = 0;
            for (uint32_t c = 0; c < C; ++c) {
                if (head[c] == KK) {
                    continue;
                }
                const uint32_t v = lists[c * page_words + t * KK + head[c]];
                if (best == C || v > bk) {
                    best = c;
                    bk = v;
                }
            }
            top_key[t * KK + j] = bk;
            top_id[t * KK + j] = lists[best * page_words + T * KK + t * KK + head[best]];
            ++head[best];
        }
    }
}

// the fp32 bits of a sortable key
inline uint32_t unsortable(uint32_t u) { return (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u; }
}  // namespace mroute
