// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include <cstdint>
#include <optional>

namespace ttnn::transformer {

enum class SparseKVFormat : uint8_t {
    BF16,
    FP8_E4M3,
    SCALED_FP8,
};

// Sparse MLA prefill (DeepSeek DSA), Blackhole single-chip.
//   q       [1, H, S, K_DIM] bf16 or fp8_e4m3 ROW_MAJOR  (H = head count, 16 or a multiple of 32; K_DIM = head
//                                                          dim, e.g. 576)
//   kv      [1, 1, T, K_DIM] bf16 or fp8_e4m3 ROW_MAJOR  (K = full K_DIM, V = kv[..., :v_dim]; fp8 halves
//                                                          the K-gather bytes, tilized in-op to bfp8_b), or a
//           packed scaled-FP8 row described below
//   indices [1, 1, S, TOPK] uint32 ROW_MAJOR (0xFFFFFFFF = masked; sentinels are a contiguous tail)
//   v_dim   width of V (leading v_dim cols of the K_DIM-wide cache); the output width.
//   kv_format explicitly identifies the KV representation and must agree with its dtype and logical width.
// Returns out [1, H, S, v_dim] ROW_MAJOR; the output dtype MATCHES q (bf16 q -> bf16 out, fp8 q -> fp8 out).
// (K_DIM is taken from q/kv; scale defaults to K_DIM**-0.5.)
//
// cache_batch_idx: when set, kv is a shared [B, 1, T, K_DIM] cache and this selects the batch slot to attend
// to (indices are page ids within that slot). kv may then also be ND-sharded across DRAM banks. The value is
// a dynamic runtime arg, so changing the slot (or the cache length T) does not recompile the kernels.
//
// block_cyclic_sp_axis / block_cyclic_chunk_local: when both set, `indices` are NATURAL token positions but kv
// is stored block-cyclic across an SP-sharded cache (the DeepSeek chunked-prefill KVPE cache). The gather
// kernels remap each index natural -> physical page on the fly, so the caller does NOT need to reorder kv back
// to natural order. Both must be set together.
//   block_cyclic_sp_axis    : the MESH axis the cache was striped over. `sp` is read from mesh shape on that
//                             axis (the op derives it, so a caller cannot pass an sp inconsistent with the
//                             device); T % sp == 0 required.
//   block_cyclic_chunk_local: the per-shard chunk length (chunk_size_global / sp). Cross-checked at the entry
//                             against q's per-chip seq length: must equal q_isl or tp*q_isl (tp = mesh/sp),
//                             the only two values it can legally take (post-reshard q is sliced by tp).
//   block_cyclic_cache_tp_sharded : true = the cache is striped across ALL sp*tp devices (linear chip = sp_coord*tp
//                             + tp_coord), so stripes = sp*tp and per-stripe chunk = chunk_local/tp.
//
// attention_sink: optional [1,1,1,H] unpadded interleaved ROW_MAJOR BF16 tensor in DRAM.
// Like classic SDPA, the sink is multiplied by scale and contributes only to the softmax denominator.
// DeepSeek-V4 stores sinks in the already-scaled logit domain: pass model_sink / scale (scale != 0),
// reshaped to [1,1,1,H], so the denominator receives exp(model_sink), not exp(scale * model_sink).
//
// Producer preconditions (NOT validated per-element): sentinels are a contiguous tail, every row has >= 1
// valid key, and all non-sentinel indices are < T.
//
// Scaled FP8 cache: pass SparseKVFormat::SCALED_FP8 and one byte-addressed fp8_e4m3 tensor with each token row packed
// as [v_dim FP8 latent bytes | v_dim/128 FP32 scales | K_DIM-v_dim BF16 RoPE values]. For the DSA 512+64 geometry this
// is 656 logical bytes. Sparse gather writes each selected packed row once into a shared L1 allocation; compute reads
// aliased FP8-latent and BF16-RoPE views and applies the scales while tilizing.
//
// num_key_splits: opt-in flash-decode split for few query tokens (decode). Each token's selected keys are dealt over
// this many cores at run time (from the token's valid-key count, so a traced call stays valid as it changes); each
// core runs the online softmax over its key chunks and the partial (max, row-sum, unnormalized output) states are
// merged up a binomial tree in the running-state format (bf16 tiles), then normalized once. The result equals the
// unsplit op up to accumulation order. Capped so S * splits fits the worker grid (and by the chunk count); None or
// < 2 (or a cap below 2) runs the default one-core-per-token program.
//
// kv_l1_stage_rows: opt-in L1 KV staging for many query tokens (prefill), where every token gathers its keys from the
// same cache region and the DRAM gather is the bottleneck. Before any token runs, the worker cores copy a window of up
// to this many cache rows (at most the cache length; rounded up to a whole number per core) from DRAM into their L1,
// dealt round-robin over the cores, and then read every selected key inside the window from its owner core's L1 over the NoC; keys
// outside the window still come from DRAM. The gathered bytes and the compute are unchanged, so the output is bitwise
// the unstaged op's. Costs (kv row bytes) x (rows per core) of L1 per core. Ignored by key-split programs, scaled FP8
// caches and block-cyclic caches.
// kv_valid_rows: a hint for the staged window's end (exclusive), e.g. the number of populated cache rows; the window
// is the last kv_l1_stage_rows rows below it (default: the cache length T). Not part of the program: it can change
// every call (and a stale value only moves the window).
//
// H = 16 runs on 16x32 query-row tiles (Q, scores, running max / sum / output): half the compute of padding the heads
// to 32, with each head's output bitwise the padded call's. One-core-per-token programs on a plain cache without an
// attention sink only (no key splits), with k_chunk_size 32.
//
// qk_start_dim: the QK product contracts over the head-dim columns [qk_start_dim, K_DIM) only (a multiple of 32, below
// K_DIM; default 0 = all). For callers whose q is zero in its leading columns, e.g. q = [0 | q_k] against cache rows
// [V | K] that share one row: the skipped products are exact zeros, so the scores (and the output) are unchanged for
// a finite cache, and the QK matmul does (K_DIM - qk_start_dim) / K_DIM of the work. V is still the leading v_dim
// columns. Plain (BF16 / FP8) caches only; part of the program.
ttnn::Tensor sparse_sdpa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& kv,
    const ttnn::Tensor& indices,
    uint32_t v_dim,
    SparseKVFormat kv_format,
    std::optional<float> scale = std::nullopt,
    uint32_t k_chunk_size = 128,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    std::optional<uint32_t> cache_batch_idx = std::nullopt,
    std::optional<uint32_t> block_cyclic_sp_axis = std::nullopt,
    std::optional<uint32_t> block_cyclic_chunk_local = std::nullopt,
    bool block_cyclic_cache_tp_sharded = false,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt,
    std::optional<uint32_t> num_key_splits = std::nullopt,
    std::optional<uint32_t> kv_l1_stage_rows = std::nullopt,
    std::optional<uint32_t> kv_valid_rows = std::nullopt,
    uint32_t qk_start_dim = 0);

}  // namespace ttnn::transformer
