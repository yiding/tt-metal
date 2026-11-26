// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa writer: per token, drain the untilized [H, V_DIM] row-major block from compute (Sqt*vDHt
// tile-sized pages, row-major bytes inside) and write each head-row to the ROW-MAJOR [1,H,S,V_DIM] output.
// Also builds the three persistent compute-input tiles once at startup (the reader is busier): the reduce
// identity scaler, the col-identity (row-sum finalize), and the all-(-inf) mask tile. Optional per-head
// attention sinks are gathered once here too, while the reader loads Q and indices.
// Uses the object-based NoC + circular-buffer APIs.

#include <stdint.h>
#include "api/tile_constants.h"  // tt::constants::TILE_WIDTH
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp"  // generate_bcast_col_scalar
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "sparse_sdpa_gather.hpp"  // dual-NoC trid-ring gather helper (shared with the reader)

constexpr uint32_t one_bf16_packed = 0x3F803F80u;  // bf16(1.0) double-packed; generate_bcast_col_scalar uses >>16
constexpr uint16_t neg_inf_bf16 = 0xFF80u;

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::H);
    constexpr uint32_t S = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::S);
    constexpr uint32_t vDHt = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::V_DHT);
    // CB ids — passed by the factory (the SparseCB enum is the single source); order must match the
    // factory's writer CB-arg block (compile args 3..6).
    constexpr uint32_t cb_out_rm = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_OUT_RM);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_SCALE);
    constexpr uint32_t cb_col_identity = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_COL_IDENTITY);
    constexpr uint32_t cb_neginf = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_NEGINF);
    constexpr uint32_t out_elem_bytes =
        get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::OUT_ELEM_BYTES);  // output tensor dtype
    constexpr bool block_cyclic = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BLOCK_CYCLIC) != 0;
    constexpr uint32_t bc_chunk_local = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_CHUNK_LOCAL);
    constexpr uint32_t bc_sp = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_SP);
    constexpr uint32_t bc_shard_stride_gap = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_SHARD_STRIDE_GAP);
    constexpr uint32_t bc_slab_stride_gap = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_SLAB_STRIDE_GAP);
    constexpr bool scaled_kv = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::SCALED_KV) != 0;
    constexpr uint32_t k_dim = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::K_DIM);
    constexpr uint32_t kv_elem_bytes = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::KV_ELEM_BYTES);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_IDX);
    constexpr uint32_t cb_kreq = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_KREQ);
    constexpr uint32_t cb_kack = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_KACK);
    constexpr uint32_t packed_row_bytes = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::PACKED_ROW_BYTES);
    constexpr bool use_attention_sink = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::USE_ATTENTION_SINK) != 0;
    constexpr uint32_t cb_attention_sink = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_ATTENTION_SINK);
    constexpr uint32_t cb_sink_scratch = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_SINK_SCRATCH);
    constexpr uint32_t key_splits = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::KEY_SPLITS);
    constexpr uint32_t cb_part_out = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_PART_OUT);
    constexpr uint32_t cb_recv_max = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_RECV_MAX);
    constexpr uint32_t cb_recv_sum = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_RECV_SUM);
    constexpr uint32_t cb_recv_out = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_RECV_OUT);
    constexpr uint32_t split_semaphore = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::SPLIT_SEMAPHORE);
    // L1 KV staging (sparse_sdpa_common.hpp namespace stage).
    constexpr bool l1_stage = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE) != 0;
    constexpr uint32_t stage_rows_per_core =
        get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_ROWS_PER_CORE);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_STAGE);
    constexpr uint32_t stage_num_cores = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_NUM_CORES);
    constexpr uint32_t stage_count_semaphore =
        get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_COUNT_SEMAPHORE);
    constexpr uint32_t stage_go_semaphore = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_GO_SEMAPHORE);
    constexpr auto out_args =
        TensorAccessorArgs<sparse_sdpa::writer_ct_arg::END, sparse_sdpa::writer_common_arg::END>();
    // kv carries a RUNTIME tensor shape (T dim in common runtime args), so its accessor spans both arg streams.
    constexpr auto kv_args =
        TensorAccessorArgs<out_args.next_compile_time_args_offset(), out_args.next_common_runtime_args_offset()>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::OUTPUT_ADDRESS);
    const uint32_t tok_start = get_arg_val<uint32_t>(sparse_sdpa::core_arg::TOK_START);
    const uint32_t tok_count = get_arg_val<uint32_t>(sparse_sdpa::core_arg::TOK_COUNT);
    const uint32_t kv_addr =
        get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::KV_ADDRESS);  // dual-NoC K-half gather
    // Indexed KV cache: page offset (cache_batch_idx * T) selecting the cache's batch slot; 0 if not indexed.
    const uint32_t kv_batch_page_offset =
        get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::KV_BATCH_PAGE_OFFSET);

    constexpr uint32_t row_bytes = vDHt * tt::constants::TILE_WIDTH * out_elem_bytes;  // V_DIM bytes per head-row
    constexpr uint32_t Sqt = H / sparse_sdpa::q_tile_height(H);  // query tile-rows (16x32 tiles at H = 16)
    constexpr uint32_t block_tiles = Sqt * vDHt;  // Sqt*vDHt: the [H,V_DIM] block

    Noc noc;
    experimental::CB out_cb(cb_out_rm);
    const auto out = TensorAccessor(out_args, out_addr);
    // Dual-NoC K gather: the writer co-gathers half of each K chunk on ITS NoC into the shared cb_k_rm L1
    // (the reader owns the reserve/push; we fill rows [0,half) at the same write ptr). This spreads the
    // K response-data load over both NoC links. Indices live in the reader's shared cb_idx
    // scratch; the kv accessor + row size mirror the reader.
    constexpr uint32_t k_row_bytes = k_dim * kv_elem_bytes;
    constexpr uint32_t latent_row_bytes = vDHt * tt::constants::TILE_WIDTH;
    constexpr uint32_t scale_blocks = sparse_sdpa::scale_block_count(latent_row_bytes);
    const auto kv = TensorAccessor(kv_args, kv_addr);
    experimental::CB idx_cb(cb_idx), kreq_cb(cb_kreq), kack_cb(cb_kack);
    volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_cb.get_write_ptr());

    // --- persistent compute-input tiles (built once; the reader is busier with the K gather) ---
    // Reduce identity scaler (value 1.0; the softmax scale is applied in compute's exp).
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_scale,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        /*reduce_factor=*/1>();

    // Col-identity (column 0 = 1.0): compute matmul-reduces the partial row-sum against it to finalize the
    // within-tile reduction in normalize_row_streaming.
    generate_bcast_col_scalar(CircularBuffer(cb_col_identity), one_bf16_packed);

    // All-(-inf) tile (row 0; compute bcast-adds it to fully-masked key tiles). Only row 0 matters for the
    // row-broadcast add: the left and right half-rows live in face 0 and face 1 respectively.
    {
        experimental::CB neginf_cb(cb_neginf);
        neginf_cb.reserve_back(1);
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(neginf_cb.get_write_ptr());
        for (uint32_t c = 0; c < tt::constants::FACE_WIDTH; ++c) {
            p[c] = neg_inf_bf16;
            p[tt::constants::FACE_HW + c] = neg_inf_bf16;
        }
        neginf_cb.push_back(1);
    }

    if constexpr (use_attention_sink) {
        if (tok_count > 0) {
            constexpr auto sink_args = TensorAccessorArgs<
                kv_args.next_compile_time_args_offset(),
                kv_args.next_common_runtime_args_offset()>();
            const auto sink = TensorAccessor(sink_args, get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::ATTENTION_SINK_ADDRESS));
            experimental::CB sink_cb(cb_attention_sink), scratch(cb_sink_scratch);
            constexpr uint32_t sink_bytes = H * sizeof(uint16_t);
            constexpr uint32_t tile_bytes = tt::constants::TILE_HW * sizeof(uint16_t);
            constexpr uint32_t faces_per_row = tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH;
            static_assert(!use_attention_sink || H % tt::constants::TILE_HEIGHT == 0);  // no sink at H = 16
            static_assert(!use_attention_sink || sink_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);
            constexpr uint32_t sink_tiles = H / tt::constants::TILE_HEIGHT;
            sink_cb.reserve_back(sink_tiles);
            scratch.reserve_back(1);
            noc.async_write_zeros(sink_cb, sink_tiles * tile_bytes);
            // [1,1,1,H] BF16 stores all heads in one row. Read once, then pack the scalars
            // into the first column of the compute tiles (one head per row).
            noc.async_read(sink, scratch, sink_bytes, {.page_id = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
            noc.write_zeros_l1_barrier();
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sink_cb.get_write_ptr());
            auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch.get_write_ptr());
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t row = h % tt::constants::TILE_HEIGHT;
                const uint32_t offset = (h / tt::constants::TILE_HEIGHT) * tt::constants::TILE_HW +
                                        (row / tt::constants::FACE_HEIGHT) * faces_per_row * tt::constants::FACE_HW +
                                        (row % tt::constants::FACE_HEIGHT) * tt::constants::FACE_WIDTH;
                dst[offset] = src[h];
            }
            sink_cb.push_back(sink_tiles);  // reused by every token on this core
        }
    }

    // Key-split partial exchange. The receive CBs are fresh at kernel start, so their write pointers are the CB
    // bases, which are the same L1 addresses on every core of the grid: a sender writes level l's partial at
    // base + l * slot bytes of its parent's receive CBs (the parent's l-th received partial lands in its l-th slot,
    // since a split receives on a prefix of the levels).
    uint32_t split_index = 0, parent_noc_x = 0, parent_noc_y = 0;
    uint32_t recv_max_base = 0, recv_sum_base = 0, recv_out_base = 0;
    if constexpr (key_splits > 1) {
        split_index = get_arg_val<uint32_t>(sparse_sdpa::core_arg::SPLIT_INDEX);
        parent_noc_x = get_arg_val<uint32_t>(sparse_sdpa::core_arg::PARENT_NOC_X);
        parent_noc_y = get_arg_val<uint32_t>(sparse_sdpa::core_arg::PARENT_NOC_Y);
        recv_max_base = experimental::CB(cb_recv_max).get_write_ptr();
        recv_sum_base = experimental::CB(cb_recv_sum).get_write_ptr();
        recv_out_base = experimental::CB(cb_recv_out).get_write_ptr();
    }
    constexpr uint32_t state_tile_bytes = tt::constants::TILE_HW * sizeof(uint16_t);  // bf16 running-state tiles

    // L1 KV staging: copy the second half of this core's slots of the window, arrive at the barrier, and (when this
    // core has tokens to gather for) wait for the release. The reader clears the go flag at its end.
    static_assert(
        !l1_stage || (key_splits == 1 && !scaled_kv && !block_cyclic), "L1 KV staging: plain one-core-per-token only");
    sparse_sdpa::L1Stage stage{};
    if constexpr (l1_stage) {
        constexpr auto sink_args_any =
            TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
        stage.base = get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::STAGE_BASE);
        stage.rows = get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::STAGE_ROWS);
        stage.l1_addr = experimental::CB(cb_stage).get_write_ptr();
        stage.coords = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_common_arg_addr(sink_args_any.next_common_runtime_args_offset()));
        const uint32_t core_index = get_arg_val<uint32_t>(sparse_sdpa::core_arg::STAGE_CORE_INDEX);
        sparse_sdpa::stage_rows<stage_num_cores>(
            noc,
            kv,
            stage,
            core_index,
            stage_rows_per_core / 2,
            stage_rows_per_core,
            k_row_bytes,
            kv_batch_page_offset);
        sparse_sdpa::stage_barrier(
            noc,
            get_arg_val<uint32_t>(sparse_sdpa::core_arg::STAGE_FIRST_NOC_X),
            get_arg_val<uint32_t>(sparse_sdpa::core_arg::STAGE_FIRST_NOC_Y),
            get_semaphore(stage_count_semaphore),
            get_semaphore(stage_go_semaphore),
            stage_num_cores,
            stage.coords,
            /*release=*/false,
            /*wait=*/tok_count > 0);
    }

    for (uint32_t tok = tok_start; tok < tok_start + tok_count; ++tok) {
        uint32_t nonempty = 1, local_chunks = 1;
        // K-gather phase: process this token's active chunks (reader signals per chunk; is_last ends the token).
        // Gather rows [0,split) on the writer's NoC into the reader-reserved destination, then ack.
        bool last = false;
        while (!last) {
            kreq_cb.wait_front(1);
            uint32_t base, split, dst_l1, scale_dst_l1 = 0;
            {
                volatile tt_l1_ptr uint32_t* request =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_read_ptr());
                base = request[sparse_sdpa::gather_request::BASE];
                split = request[sparse_sdpa::gather_request::SPLIT];
                last = request[sparse_sdpa::gather_request::IS_LAST] != 0;
                if constexpr (key_splits > 1) {
                    nonempty = request[sparse_sdpa::gather_request::NONEMPTY_SPLITS];
                    local_chunks = request[sparse_sdpa::gather_request::LOCAL_CHUNKS];
                }
                dst_l1 = request[sparse_sdpa::gather_request::DST_L1];
                if constexpr (scaled_kv) {
                    scale_dst_l1 = request[sparse_sdpa::gather_request::SCALE_DST_L1];
                }
            }
            kreq_cb.pop_front(1);
            if constexpr (scaled_kv) {
                sparse_sdpa::trid_ring_gather<
                    block_cyclic,
                    bc_chunk_local,
                    bc_sp,
                    bc_shard_stride_gap,
                    bc_slab_stride_gap,
                    sparse_sdpa::SCALED_K_TRID_RING>(
                    noc, kv, dst_l1, idx_ptr, base, 0, split, packed_row_bytes, kv_batch_page_offset);
                sparse_sdpa::scatter_packed_scales<scale_blocks>(
                    dst_l1, scale_dst_l1, 0, split, packed_row_bytes, latent_row_bytes);
            } else {
                sparse_sdpa::trid_ring_gather<
                    block_cyclic,
                    bc_chunk_local,
                    bc_sp,
                    bc_shard_stride_gap,
                    bc_slab_stride_gap,
                    sparse_sdpa::K_TRID_RING,
                    l1_stage,
                    stage_num_cores>(
                    noc, kv, dst_l1, idx_ptr, base, 0, split, k_row_bytes, kv_batch_page_offset, stage);
            }
            kack_cb.reserve_back(1);
            kack_cb.push_back(1);
        }
        if constexpr (key_splits > 1) {
            if (local_chunks == 0) {
                continue;  // an empty split: no partial, no output
            }
            // Receive: at each level l below this split's lowest set bit, a partner j + 2^l exists iff it is
            // non-empty. Its partial is in our slot l once semaphore bit l is set; hand it to compute.
            const uint32_t sem_addr = get_semaphore(split_semaphore);
            volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
            uint32_t level = 0;
            for (; ((split_index >> level) & 1u) == 0 && split_index + (1u << level) < nonempty; ++level) {
                while ((*sem & (1u << level)) == 0) {
                    invalidate_l1_cache();
                }
                experimental::CB recv_max(cb_recv_max), recv_sum(cb_recv_sum), recv_out(cb_recv_out);
                recv_max.reserve_back(Sqt);
                recv_max.push_back(Sqt);
                recv_sum.reserve_back(Sqt);
                recv_sum.push_back(Sqt);
                recv_out.reserve_back(block_tiles);
                recv_out.push_back(block_tiles);
            }
            if (split_index != 0) {
                // Send the merged partial [max (Sqt) | sum (Sqt) | out (Sqt*vDHt)] to the parent's slot `level` = the
                // lowest set bit of the split index (the receive loop may have stopped below it on a missing
                // partner), then raise the parent's semaphore bit `level`.
                level = static_cast<uint32_t>(__builtin_ctz(split_index));
                experimental::CB part(cb_part_out);
                constexpr uint32_t part_tiles = 2 * Sqt + block_tiles;
                part.wait_front(part_tiles);
                const uint32_t src = part.get_read_ptr();
                noc_async_write(
                    src, get_noc_addr(parent_noc_x, parent_noc_y, recv_max_base + level * Sqt * state_tile_bytes),
                    Sqt * state_tile_bytes);
                noc_async_write(
                    src + Sqt * state_tile_bytes,
                    get_noc_addr(parent_noc_x, parent_noc_y, recv_sum_base + level * Sqt * state_tile_bytes),
                    Sqt * state_tile_bytes);
                noc_async_write(
                    src + 2 * Sqt * state_tile_bytes,
                    get_noc_addr(parent_noc_x, parent_noc_y, recv_out_base + level * block_tiles * state_tile_bytes),
                    block_tiles * state_tile_bytes);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(parent_noc_x, parent_noc_y, sem_addr), 1u << level);
                noc_async_atomic_barrier();
                part.pop_front(part_tiles);
                *sem = 0;
                continue;  // only split 0 writes the token's output
            }
            *sem = 0;
        }
        out_cb.wait_front(block_tiles);  // one untilized [H, V_DIM] block
        for (uint32_t h = 0; h < H; ++h) {
            // row h (head h) at CB read-ptr byte offset h*row_bytes; DRAM page = h*S + tok.
            noc.async_write(out_cb, out, row_bytes, {.offset_bytes = h * row_bytes}, {.page_id = h * S + tok});
        }
        noc.async_write_barrier();
        out_cb.pop_front(block_tiles);
    }
}
