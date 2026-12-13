// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail, reader: the 16 fp32 logits tiles of one tile row, the reduce scalers, the 16 pre-transposed uint32
// index tiles (row k of tile w holds w*32+k), and the chain's two in-place transforms (the top-k padding zero fill and
// the sums' column-0 broadcast), each signalled to compute through a one-entry token CB.
// Runtime arg 4 (token_mask) names the rows this core produces.
// Named arg logits_sharded = 1: the logits are the router linear's bf16 L1 width shard, read by NoC address (runtime args
// 5.. = tiles per shard, then the NoC x, y of each shard's core; every shard sits at logits_addr). The softmax unpacks
// a bf16 value exactly as the fp32 drain's widened copy of it, so the values are the drained form's.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_row = get_arg_val<uint32_t>(2);
    const uint32_t rows_in_tile = get_arg_val<uint32_t>(3);
    const uint32_t token_mask =
        get_arg_val<uint32_t>(4);  // bit r: this core produces row r (all ones: one core per tile)
    // the tree (see compute_router_tail.cpp): this core's logits tiles [first_tile, first_tile + leaf_tiles); leaf 0 is
    // the merge core and waits for merge_inputs leaves' top-32 tiles (semaphore sem_id) before the tail
    const uint32_t first_tile = get_arg_val<uint32_t>(5);
    const uint32_t leaf = get_arg_val<uint32_t>(6);
    const uint32_t merge_inputs = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t cb_max_scaler = get_named_compile_time_arg_val("cb_max_scaler");
    constexpr uint32_t cb_sum_scaler = get_named_compile_time_arg_val("cb_sum_scaler");
    constexpr uint32_t cb_norm_scaler = get_named_compile_time_arg_val("cb_norm_scaler");
    constexpr uint32_t cb_index = get_named_compile_time_arg_val("cb_index");
    constexpr uint32_t cb_in_half = get_named_compile_time_arg_val("cb_in_half");
    constexpr uint32_t cb_probs = get_named_compile_time_arg_val("cb_probs");
    constexpr uint32_t cb_probs_ready = get_named_compile_time_arg_val("cb_probs_ready");
    constexpr uint32_t cb_vals_t = get_named_compile_time_arg_val("cb_vals_t");
    constexpr uint32_t cb_kvals = get_named_compile_time_arg_val("cb_kvals");
    constexpr uint32_t cb_kmax = get_named_compile_time_arg_val("cb_kmax");
    constexpr uint32_t cb_sums = get_named_compile_time_arg_val("cb_sums");
    constexpr uint32_t cb_sums_ready = get_named_compile_time_arg_val("cb_sums_ready");
    constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t logits_sharded = get_named_compile_time_arg_val("logits_sharded");
    constexpr uint32_t leaf_tiles = get_named_compile_time_arg_val("leaf_tiles");
    constexpr uint32_t half_tiles = leaf_tiles / 2;  // the writer reads the rest
    constexpr uint32_t sem_id = get_named_compile_time_arg_val("sem_id");
    constexpr uint32_t cb_leaf_v = get_named_compile_time_arg_val("cb_leaf_v");
    constexpr uint32_t cb_leaf_i = get_named_compile_time_arg_val("cb_leaf_i");

    constexpr auto logits_args = TensorAccessorArgs<0, 0>();
    constexpr auto index_args = TensorAccessorArgs<
        logits_args.next_compile_time_args_offset(),
        logits_args.next_common_runtime_args_offset()>();
    const auto logits = TensorAccessor(logits_args, logits_addr);
    const auto index_template = TensorAccessor(index_args, index_addr);

    const Noc noc;
    DataflowBuffer in0(cb_in0);
    DataflowBuffer index(cb_index);

    {
        // the first half of the logits tiles on this NoC; the writer reads the second half into the same pages on the
        // other NoC and signals cb_in_half
        const uint32_t tile_bytes = in0.get_entry_size();
        in0.reserve_back(leaf_tiles);
        if constexpr (logits_sharded) {
            const uint32_t tiles_per_shard = get_arg_val<uint32_t>(8);
            const uint32_t dst = in0.get_write_ptr();
            for (uint32_t j = 0; j < half_tiles; ++j) {
                const uint32_t w = first_tile + j;
                const uint32_t shard = w / tiles_per_shard;
                const uint64_t src = get_noc_addr(
                    get_arg_val<uint32_t>(9 + 2 * shard),
                    get_arg_val<uint32_t>(10 + 2 * shard),
                    logits_addr + (w - shard * tiles_per_shard) * tile_bytes);
                noc_async_read(src, dst + j * tile_bytes, tile_bytes);  // on this RISC's NoC: the barrier below
            }
        } else {
            for (uint32_t j = 0; j < half_tiles; ++j) {
                noc.async_read(
                    logits,
                    in0,
                    tile_bytes,
                    {.page_id = tile_row * Wt + first_tile + j},
                    {.offset_bytes = j * tile_bytes});
            }
        }

        // softmax reader: MAX and SUM scalers (1.0 in row 0 of every face); reduce reader: the SUM scaler 1.0
        dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
            cb_max_scaler,
            ckernel::PoolType::MAX,
            ckernel::ReduceDim::REDUCE_ROW>();
        dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
            cb_sum_scaler,
            ckernel::PoolType::SUM,
            ckernel::ReduceDim::REDUCE_ROW>();
        dataflow_kernel_lib::
            prepare_reduce_scaler<cb_norm_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);

        noc.async_read_barrier();
        {
            DataflowBuffer in_half(cb_in_half);
            in_half.wait_front(1);
            in_half.pop_front(1);
        }
        in0.push_back(leaf_tiles);

        // the uint32 index tiles' own page size (4 KB): bf16 logits tiles are half that
        const uint32_t index_bytes = index.get_entry_size();
        index.reserve_back(leaf_tiles);
        for (uint32_t j = 0; j < leaf_tiles; ++j) {
            noc.async_read(
                index_template, index, index_bytes, {.page_id = first_tile + j}, {.offset_bytes = j * index_bytes});
        }
        noc.async_read_barrier();
        index.push_back(leaf_tiles);
    }

    // The live token rows of a tile, in the order of token_mask's bits (at most 32).
    uint32_t live[32];
    uint32_t live_count = 0;
    for (uint32_t row = 0; row < rows_in_tile; ++row) {
        if ((token_mask >> row) & 1u) {
            live[live_count++] = row;
        }
    }
    // Element (r, c) of a 32 x 32 tile in its four 16 x 16 faces.
    auto at = [](uint32_t r, uint32_t c) -> uint32_t {
        return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
    };

    DataflowBuffer kvals(cb_kvals);
    kvals.reserve_back(1);  // this core produces the [token, k] values tile; until then its page is the transpose scratch
    if (live_count == 1) {
        // topk.cpp's transpose of each probabilities tile, for the live token row only, in place: row t of tile w
        // becomes column t (32-bit moves, the bits the 32-bit DST transpose lands). The other columns are tokens
        // this core never writes; the sort's columns are independent. The compute pops cb_probs after its last load.
        // With more live tokens the scalar moves outlast the sort, and the compute transposes (compute_router_tail).
        DataflowBuffer probs(cb_probs);
        DataflowBuffer probs_ready(cb_probs_ready);
        const uint32_t tile_bytes = probs.get_entry_size();
        const uint32_t base =
            probs.get_read_ptr();  // this core never pops cb_probs: page w is at base + w * tile_bytes
        uint32_t* const scratch = reinterpret_cast<uint32_t*>(kvals.get_write_ptr());
        for (uint32_t w = 0; w < leaf_tiles; ++w) {
            probs.wait_front(w + 1);
            asm volatile("" ::: "memory");  // the tile's words are read after the wait
            uint32_t* const tile = reinterpret_cast<uint32_t*>(base + w * tile_bytes);
            for (uint32_t i = 0; i < live_count; ++i) {
                const uint32_t* row = tile + at(live[i], 0);  // columns 0..15 (face 0 / 2); 16..31 at + 256
                uint32_t* const out = scratch + i * 32;
                for (uint32_t e = 0; e < 16; ++e) {
                    out[e] = row[e];
                    out[16 + e] = row[256 + e];
                }
            }
            for (uint32_t i = 0; i < live_count; ++i) {
                const uint32_t t = live[i];
                const uint32_t* const in = scratch + i * 32;
                uint32_t* const column = tile + at(0, t);  // rows 0..15 (face 0 / 1); rows 16..31 at + 512
                for (uint32_t e = 0; e < 16; ++e) {
                    column[e * 16] = in[e];
                    column[512 + e * 16] = in[16 + e];
                }
            }
            asm volatile("" ::: "memory");  // the words land before the token
            probs_ready.reserve_back(1);
            probs_ready.push_back(1);
        }
    }

    if (leaf != 0) {
        return;  // a leaf: its writer sends the sorted top 32 to the merge core
    }
    if (merge_inputs != 0) {
        // the other leaves wrote their top-32 tiles into this core's cb_leaf_v / cb_leaf_i pages (the CBs sit at
        // one address on every core of the tree) and then incremented the semaphore
        volatile tt_l1_ptr uint32_t* const sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
        noc_semaphore_wait(sem, merge_inputs);
        noc_semaphore_set(sem, 0);
        DataflowBuffer leaf_v(cb_leaf_v);
        DataflowBuffer leaf_i(cb_leaf_i);
        leaf_v.reserve_back(merge_inputs);
        leaf_i.reserve_back(merge_inputs);
        leaf_v.push_back(merge_inputs);
        leaf_i.push_back(merge_inputs);
    }

    // transpose_and_pack(result_prep_val -> output_val): the sorted [k, token] logits tile as the [token, k] tile, for
    // the rows this core writes only, columns >= top_k padded with -1e30 (exp -> 0 in the compute's softmax over the
    // k winners; every stage after is row-local and the writer reads only these rows)
    {
        DataflowBuffer vals_t(cb_vals_t);
        vals_t.wait_front(1);
        const CoreLocalMem<volatile uint32_t> sorted(vals_t.get_read_ptr());
        DataflowBuffer kmax(cb_kmax);
        kmax.reserve_back(1);
        const CoreLocalMem<volatile uint32_t> kv(kvals.get_write_ptr());
        const CoreLocalMem<volatile uint32_t> km(kmax.get_write_ptr());
        constexpr uint32_t pad = 0xF149F2CAu;  // -1e30f
        for (uint32_t i = 0; i < live_count; ++i) {
            const uint32_t t = live[i];
            const uint32_t top = sorted[at(0, t)];  // the row's largest logit (the sort is descending)
            for (uint32_t k = 0; k < top_k; ++k) {
                kv[at(t, k)] = sorted[at(k, t)];
            }
            for (uint32_t c = top_k; c < 32; ++c) {
                kv[at(t, c)] = pad;
            }
            for (uint32_t c = 0; c < 32; ++c) {
                km[at(t, c)] = top;
            }
        }
        kvals.push_back(1);
        kmax.push_back(1);
        vals_t.pop_front(1);
    }

    // binary_ng col-bcast reader, in place on the sums tile: columns 1..15 of faces 0 and 2 take column 0 (the
    // quotient's columns >= top_k are never read, so faces 1 and 3 stay as the reduce packed them)
    {
        DataflowBuffer sums(cb_sums);
        DataflowBuffer sums_ready(cb_sums_ready);
        sums.wait_front(1);
        {
            // the rows this core writes, and the quotient columns the writer reads (1..top_k-1)
            const CoreLocalMem<volatile uint32_t> tile(sums.get_read_ptr());
            for (uint32_t row = 0; row < rows_in_tile; ++row) {
                if (((token_mask >> row) & 1u) == 0) {
                    continue;
                }
                const uint32_t base = (row >> 4) * 2 * 256 + (row & 15) * 16;
                const uint32_t value = tile[base];
                for (uint32_t col = 1; col < top_k; ++col) {
                    tile[base + col] = value;
                }
            }
        }
        sums_ready.reserve_back(1);
        sums_ready.push_back(1);
    }
}
