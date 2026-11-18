// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// CB indices, semaphores and geometry shared by the main_tail kernels (must match qsa_block/__init__.py).
//
// The geometry defaults are TP4's (six local query heads, one local K/V head); qsa_block passes QSA_LOCAL_HEADS /
// QSA_KV_HEADS only where they differ (TP2: 12 / 1, TP1: 24 / 2), so the TP4 programs compile as before. With n local
// K/V heads the packed cache row is [V_0 .. V_{n-1} | K_0 .. K_{n-1}] (n * 1024 bytes, 16 n pack tiles) and a query
// head of local group g carries its Q at the K_g columns (bytes (n + g) * 512 of its sparse-query row).

#pragma once

#include <cstdint>

#include "tile_rows.h"

#ifndef QSA_LOCAL_HEADS
#define QSA_LOCAL_HEADS 6
#endif
#ifndef QSA_KV_HEADS
#define QSA_KV_HEADS 1
#endif

namespace main_tail {
constexpr uint32_t cb_x = 0, cb_scaler = 1, cb_eps = 2, cb_gamma = 3, cb_xmm2 = 4, cb_ex2 = 5, cb_ex2pe = 6,
                   cb_fusion = 7;
constexpr uint32_t cb_n = 8, cb_zero = 9;
constexpr uint32_t cb_in = 10, cb_rot = 11, cb_cos = 12, cb_sin = 13, cb_scalar = 14, cb_rot_neg = 15, cb_xcos = 16;
constexpr uint32_t cb_rsin = 17, cb_out = 18;
constexpr uint32_t cb_stg = 19, cb_ones = 20, cb_stgc = 21, cb_stgw = 22, cb_rm = 23, cb_pack = 24, cb_pos_r = 25,
                   cb_pos_w = 26, cb_poscr = 27, cb_poscw = 28;
constexpr uint32_t rope_semaphore_id = 0, key_rotated_semaphore_id = 1, key_normalized_semaphore_id = 2;
constexpr uint32_t kv_heads = QSA_KV_HEADS;
constexpr uint32_t head_tiles = 8, rope_tiles = 2, pack_tiles = 16 * kv_heads, query_row_bytes = 1024 * kv_heads,
                   head_row_bytes = 512;
constexpr uint32_t query_heads = 32, local_heads = QSA_LOCAL_HEADS, group_heads = local_heads / kv_heads;
// The byte offset of query head `head`'s Q in its sparse-query row (after every V head and the K heads of the groups
// before its own), and the first pack tile of K head `kv_head`; both fold to TP4's constants when kv_heads == 1.
inline uint32_t query_offset_bytes(uint32_t head) {
    return kv_heads == 1 ? head_row_bytes : (kv_heads + head / group_heads) * head_row_bytes;
}
inline uint32_t key_pack_tile(uint32_t kv_head) { return kv_heads == 1 ? head_tiles : (kv_heads + kv_head) * head_tiles; }
using tile_rows::chunk_offset;
using tile_rows::copy_tile_row;
using tile_rows::half_row_bytes;
using tile_rows::tile_bytes;
}  // namespace main_tail
