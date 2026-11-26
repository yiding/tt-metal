// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/transformer/sdpa/sparse_sdpa.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "block_cyclic_layout.hpp"  // ttnn::prim::BlockCyclicLayout (shared)
#include <optional>

namespace ttnn::prim {

// Sparse MLA prefill (DeepSeek DSA).
struct SparseSDPAParams {
    float scale = 1.0f;  // compile-time (folded into the program hash)
    uint32_t v_dim;      // width of V (= leading v_dim cols of the K_DIM-wide KV cache); the output width
    transformer::SparseKVFormat kv_format;
    uint32_t k_chunk_size = 128;
    DeviceComputeKernelConfig compute_kernel_config;
    // Indexed KV cache: when set, kv is a [B,1,T,K_DIM] shared cache and this selects the batch slot to
    // attend to (the gather page ids are offset by cache_batch_idx * T). It is a DYNAMIC runtime arg
    // (excluded from the program hash, re-applied every dispatch), so changing it does NOT recompile.
    std::optional<uint32_t> cache_batch_idx = std::nullopt;
    bool has_indexed_kv_cache() const { return cache_batch_idx.has_value(); }
    // The remap configuration is compile-time; T is part of the program hash for this path.
    std::optional<BlockCyclicLayout> block_cyclic = std::nullopt;
    bool has_block_cyclic() const { return block_cyclic.has_value(); }
    bool has_scaled_kv() const { return kv_format == transformer::SparseKVFormat::SCALED_FP8; }
    // Worker cores: sub_core_grids, or all cores of the first subdevice.
    tt::tt_metal::CoreRangeSet worker_core_grid;
    // Key splits per query token (flash-decode): 1 = one core per token (default). Resolved at launch from the
    // caller's num_key_splits, capped so S * key_splits fits the worker grid; compile-time (in the program hash).
    uint32_t key_splits = 1;
    // L1 KV staging (kernels/sparse_sdpa_common.hpp namespace stage): the cache rows each worker core holds in L1, or
    // 0 = off. Resolved at launch from the caller's kv_l1_stage_rows (one-core-per-token programs on a plain KV cache
    // only); compile-time (in the program hash).
    uint32_t stage_rows_per_core = 0;
    bool has_l1_stage() const { return stage_rows_per_core != 0; }
    // Where the staged window ends (exclusive): the caller's kv_valid_rows hint, else the cache length. A dispatch
    // value (not hashed): the window is [max(0, end - window rows), end), clipped to the cache, and any key outside it
    // is still read from DRAM, so a stale hint only costs speed.
    std::optional<uint32_t> kv_valid_rows = std::nullopt;
    // The QK product contracts over head-dim columns [qk_start_dim, K_DIM) only (a multiple of TILE_WIDTH; 0 = all).
    // Compile-time (in the program hash).
    uint32_t qk_start_dim = 0;
};

struct SparseSDPAInputs {
    Tensor q;        // [1, H, S, K_DIM] bf16/fp8_e4m3 ROW_MAJOR  (K_DIM = head dim, e.g. 576)
    Tensor kv;       // Plain [B,1,T,K_DIM] or packed scaled-FP8 rows; format is explicit in SparseSDPAParams
    Tensor indices;  // [1, 1, S, TOPK] uint32 ROW_MAJOR  (0xFFFFFFFF = masked)
    // [1, 1, 1, H] ROW_MAJOR BF16; scaled like QK.
    std::optional<Tensor> attention_sink;
};

}  // namespace ttnn::prim
