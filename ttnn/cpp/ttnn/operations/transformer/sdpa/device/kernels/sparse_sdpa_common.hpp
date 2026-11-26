// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

// Host/device constants shared by the sparse-SDPA factory and JIT kernels. Keep this header free of host-only and
// kernel-only dependencies so both compilation paths use the same protocol and packed-cache geometry.
namespace sparse_sdpa {

// Uniform dispatch values precede tensor-accessor metadata in each kernel's common arguments.
namespace reader_common_arg {
enum : uint32_t { Q_ADDRESS, KV_ADDRESS, INDICES_ADDRESS, KV_BATCH_PAGE_OFFSET, STAGE_BASE, STAGE_ROWS, END };
}
namespace writer_common_arg {
enum : uint32_t {
    OUTPUT_ADDRESS,
    KV_ADDRESS,
    KV_BATCH_PAGE_OFFSET,
    ATTENTION_SINK_ADDRESS,
    STAGE_BASE,
    STAGE_ROWS,
    END
};
}

// L1 KV staging (opt-in, one-core-per-token programs on a plain KV cache): before any token runs, every worker core
// copies its share of a window of cache rows [STAGE_BASE, STAGE_BASE + STAGE_ROWS) from DRAM into an L1 buffer at the
// same address on every core, the rows dealt round-robin (window row r lives on core r % N in slot r / N, N the
// worker cores, at most STAGE_ROWS_PER_CORE slots), so the consecutive keys a chunk reads come from different cores;
// then the cores meet at a barrier (every reader and writer increments a counter on the first core, which then
// releases all of them). The K gather then reads a key inside the window from its owner's L1 over the NoC instead of
// DRAM; keys outside it still come from DRAM. The staged rows are exact copies, so the gathered bytes (and the
// compute) are unchanged: only where they are read from. The common args STAGE_BASE / STAGE_ROWS are dispatch values;
// the owner cores' packed NoC coordinates (x | y << 16) follow each kernel's tensor-accessor common args.
namespace stage {
constexpr uint32_t COORD_SHIFT = 16;
constexpr uint32_t COORD_MASK = 0xFFFFu;
}  // namespace stage

// Query tile height: H == 16 heads run on 16x32 tiles (half the math and state of a 32-row tile), any other H (a
// multiple of 32) on 32x32 tiles.
constexpr uint32_t HALF_TILE_HEADS = 16;
constexpr uint32_t q_tile_height(uint32_t heads) { return heads == HALF_TILE_HEADS ? 16u : 32u; }

constexpr uint32_t SCALE_BLOCK_WIDTH = 128;
constexpr uint32_t PACKED_FIELD_ADDRESS_UNIT_BYTES = 16;
constexpr uint32_t CB_PAGE_ALIGNMENT = 16;
constexpr uint32_t CB_DOUBLE_BUFFER_DEPTH = 2;

constexpr uint32_t align_cb_page(uint32_t bytes) {
    return ((bytes + CB_PAGE_ALIGNMENT - 1) / CB_PAGE_ALIGNMENT) * CB_PAGE_ALIGNMENT;
}

constexpr uint32_t scale_block_count(uint32_t latent_width) { return latent_width / SCALE_BLOCK_WIDTH; }

constexpr uint32_t scaled_kv_scale_bytes(uint32_t latent_width) {
    return scale_block_count(latent_width) * sizeof(float);
}

constexpr bool scaled_kv_rope_offset_is_aligned(uint32_t latent_width) {
    return (latent_width + scaled_kv_scale_bytes(latent_width)) % PACKED_FIELD_ADDRESS_UNIT_BYTES == 0;
}

constexpr uint32_t packed_kv_payload_bytes(uint32_t k_dim, uint32_t latent_width) {
    return latent_width + scaled_kv_scale_bytes(latent_width) + (k_dim - latent_width) * sizeof(uint16_t);
}

// Reader -> writer dual-NoC gather request. SCALE_DST_L1 is used only by the scaled-cache path.
namespace gather_request {
constexpr uint32_t BASE = 0;
constexpr uint32_t SPLIT = 1;
constexpr uint32_t IS_LAST = 2;
constexpr uint32_t DST_L1 = 3;
constexpr uint32_t SCALE_DST_L1 = 4;
// Key-split mode only: the token's non-empty split count and this core's local chunk count (0: an empty split, whose
// single request gathers nothing and only tells the writer to skip the token).
constexpr uint32_t NONEMPTY_SPLITS = 5;
constexpr uint32_t LOCAL_CHUNKS = 6;
constexpr uint32_t WORD_COUNT = 7;
constexpr uint32_t PAGE_BYTES = align_cb_page(WORD_COUNT * sizeof(uint32_t));
}  // namespace gather_request

// Reader -> compute token control message.
namespace control_message {
constexpr uint32_t ACTIVE_CHUNKS = 0;
constexpr uint32_t VALID_KEYS = 1;
constexpr uint32_t NONEMPTY_SPLITS = 2;  // key-split mode only (1 otherwise)
constexpr uint32_t WORD_COUNT = 3;
constexpr uint32_t PAGE_BYTES = align_cb_page(WORD_COUNT * sizeof(uint32_t));
}  // namespace control_message

constexpr uint32_t ACK_PAGE_BYTES = CB_PAGE_ALIGNMENT;

// Key split (flash-decode): one query token's active key chunks are dealt over `splits` cores at run time (from the
// token's valid-key count), each core runs the usual online softmax over its contiguous chunk range, and the partial
// (running max, partial row-sum, unnormalized output) states are merged up a binomial tree: at level l a split j with
// bit l set sends its state to split j - 2^l and stops; a split with bit l clear receives from j + 2^l when that split
// is non-empty. Split 0 normalizes and writes the token's output. Splits are dealt so the non-empty ones are always
// the first min(chunks, splits), and the global last chunk (the only one with sentinels) is the last non-empty
// split's last chunk.
namespace key_split {
constexpr uint32_t MAX_SPLITS = 64;
constexpr uint32_t levels(uint32_t splits) {
    uint32_t l = 0;
    while ((1u << l) < splits) {
        ++l;
    }
    return l;
}
constexpr uint32_t local_chunks(uint32_t chunks, uint32_t splits, uint32_t split) {
    return chunks / splits + (split < chunks % splits ? 1u : 0u);
}
constexpr uint32_t first_chunk(uint32_t chunks, uint32_t splits, uint32_t split) {
    const uint32_t extra = chunks % splits;
    return split * (chunks / splits) + (split < extra ? split : extra);
}
constexpr uint32_t nonempty_splits(uint32_t chunks, uint32_t splits) { return chunks < splits ? chunks : splits; }
}  // namespace key_split

// Compile-time argument positions. The factory checks the vector size against each END value before appending
// TensorAccessorArgs, while the kernels use the same names to decode the stream.
namespace reader_ct_arg {
enum : uint32_t {
    H = 0,
    S,
    TOPK,
    K_CHUNK,
    K_DIM,
    CB_Q_RM,
    CB_K_RM,
    CB_MASK_PART,
    CB_IDX,
    CB_CTRL,
    Q_ELEM_BYTES,
    KV_ELEM_BYTES,
    IDX_ELEM_BYTES,
    BLOCK_CYCLIC,
    BC_CHUNK_LOCAL,
    BC_SP,
    BC_SHARD_STRIDE_GAP,
    BC_SLAB_STRIDE_GAP,
    SCALED_KV,
    LATENT_WIDTH,
    CB_K_SCALE_BCAST,
    PACKED_ROW_BYTES,
    CB_KREQ,
    CB_KACK,
    KEY_SPLITS,
    STAGE,             // 1: L1 KV staging on (see namespace stage)
    STAGE_ROWS_PER_CORE,  // the staging buffer's rows (slots) per core
    CB_STAGE,          // the staging buffer (its base address only; not used as a FIFO)
    STAGE_NUM_CORES,      // owner cores N (the worker grid's cores, in factory order)
    STAGE_COUNT_SEMAPHORE,  // on the first core: arrivals (2 per core: reader + writer)
    STAGE_GO_SEMAPHORE,     // on every core: set by the first core once every slice is staged
    END,
};
}  // namespace reader_ct_arg

namespace writer_ct_arg {
enum : uint32_t {
    H = 0,
    S,
    V_DHT,
    CB_OUT_RM,
    CB_SCALE,
    CB_COL_IDENTITY,
    CB_NEGINF,
    OUT_ELEM_BYTES,
    BLOCK_CYCLIC,
    BC_CHUNK_LOCAL,
    BC_SP,
    BC_SHARD_STRIDE_GAP,
    BC_SLAB_STRIDE_GAP,
    SCALED_KV,
    K_DIM,
    KV_ELEM_BYTES,
    CB_IDX,
    CB_KREQ,
    CB_KACK,
    PACKED_ROW_BYTES,
    USE_ATTENTION_SINK,
    CB_ATTENTION_SINK,
    CB_SINK_SCRATCH,
    KEY_SPLITS,
    CB_PART_OUT,
    CB_RECV_MAX,
    CB_RECV_SUM,
    CB_RECV_OUT,
    SPLIT_SEMAPHORE,
    STAGE,
    STAGE_ROWS_PER_CORE,
    CB_STAGE,
    STAGE_NUM_CORES,
    STAGE_COUNT_SEMAPHORE,
    STAGE_GO_SEMAPHORE,
    END,
};
}  // namespace writer_ct_arg

namespace compute_ct_arg {
enum : uint32_t {
    H = 0,
    DHT,
    V_DHT,
    SKT,
    SCALE,
    CB_Q_RM,
    CB_Q_IN,
    CB_K_RM,
    CB_K_IN,
    CB_NEGINF,
    CB_MASK_PART,
    CB_SCALE,
    CB_QK_IM,
    CB_MAX_A,
    CB_MAX_B,
    CB_SUM_A,
    CB_SUM_B,
    CB_OUT_A,
    CB_OUT_B,
    CB_CORR,
    CB_OUT_IM,
    CB_OUT_RM,
    CB_CTRL,
    CB_COL_IDENTITY,
    CB_RECIP_SCRATCH,
    SCALED_KV,
    CB_K_ROPE_RM,
    CB_K_SCALE_BCAST,
    CB_K_LATENT_TILE,
    CB_K_ROPE_TILE,
    MATH_APPROX_MODE,
    QUERY_SUBBLOCK,
    PACKED_ROW_BYTES,
    USE_ATTENTION_SINK,
    CB_ATTENTION_SINK,
    KEY_SPLITS,
    CB_PART_OUT,
    CB_RECV_MAX,
    CB_RECV_SUM,
    CB_RECV_OUT,
    QK_START_TILE,  // first head-dim tile the QK product contracts over (qk_start_dim / TILE_WIDTH)
    END,
};
}  // namespace compute_ct_arg

// Per-core runtime args: {tok_start, tok_count}, plus in key-split mode {split index, parent NOC x, parent NOC y}, or
// with L1 KV staging (never together with key splits) {this core's owner index, first core's NOC x, NOC y}.
namespace core_arg {
enum : uint32_t {
    TOK_START = 0,
    TOK_COUNT,
    SPLIT_INDEX,
    PARENT_NOC_X,
    PARENT_NOC_Y,
    STAGE_CORE_INDEX = SPLIT_INDEX,
    STAGE_FIRST_NOC_X = PARENT_NOC_X,
    STAGE_FIRST_NOC_Y = PARENT_NOC_Y,
};
}

}  // namespace sparse_sdpa
