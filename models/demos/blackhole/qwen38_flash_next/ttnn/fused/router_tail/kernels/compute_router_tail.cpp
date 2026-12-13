// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail, compute: one 32-row tile of logits -> the top-10 renormalized bf16 scores ([token, k] tile) and their
// uint32 indices ([k, token] tile).  Each phase issues the instruction sequence of the ttnn op it replaces (the chain of
// router_tail.topk_softmax_chain), on CBs of the same data format and unpack mode, so the arithmetic (and the top-k tie
// order) is the chain's:
//   the raw logits copied into cb_probs (fp32; a bf16 logit is exact)                       -> cb_probs
//   topk.cpp single-core insertion sort, Wt=16, one output tile, unstable                 -> cb_vals_t / cb_idx_t
//   the reader: the sorted values as the [token, k] tile (cb_kvals, columns >= k -1e30) and its column 0 (cb_kmax)
//   binary_ng SFPU SUB (v - v[0]) then the precise exp                                     -> cb_vals + cb_pad_div
//   reduce.cpp SUM REDUCE_ROW, accurate fp32 SFPU path, on cb_vals                         -> cb_sums
//   eltwise_binary_sfpu.cpp DIV (in0 * recip(in1)) then typecast fp32->bf16, faces 0/2 only -> cb_scores
// The index tiles arrive pre-transposed and are copied into DST: the same DST content the kernel's transpose produces.
// On a core with one live token the reader also transposes that token's row of each probabilities tile, which is
// then copied the same way (the same DST content in the live column).
//
// Runtime arg 0, pass_mask: bits 0..3 run only those passes of the LLK's four-pass local sort (topk_lanes.h); the
// other columns are left unsorted and never read.
// Runtime arg 1, token_mask: the token rows this core produces; the precise exp runs only on their vector pairs.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/topk.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/softmax.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "topk_lanes.h"
#include "../../kernels/source_reciprocal.h"
#include "exp_live.h"

// One tile of the insertion chain into DST: the probabilities tile transposed into value slot `slot`, its
// pre-transposed index tile copied into slot + 2 (topk.cpp loads both the same way).
FORCE_INLINE void frt_load_tile(uint32_t cb_probs, uint32_t cb_index, uint32_t w, uint32_t slot) {
    reconfig_data_format_srca(cb_probs);
    transpose_init(cb_probs);
    transpose_tile(cb_probs, w, slot);
    reconfig_data_format_srca(cb_index);
    copy_init(cb_index);
    copy_tile(cb_index, w, slot + 2);
}

// The same DST content when the reader already transposed the tile's live token row in place (a core with one live
// token, kernels/reader_router_tail.cpp): a 32-bit copy lands the column topk.cpp's transpose produces; the other
// columns are tokens this core never writes. copy_init ran once before the loop; only the source format switches.
FORCE_INLINE void frt_copy_tile(uint32_t cb_probs, uint32_t cb_index, uint32_t w, uint32_t slot) {
    reconfig_data_format_srca(cb_index, cb_probs);
    copy_tile(cb_probs, w, slot);
    reconfig_data_format_srca(cb_probs, cb_index);
    copy_tile(cb_index, w, slot + 2);
}

// div_binary_tile and typecast_tile<Float32, Float16_b> (the APIs' SFPU calls) over faces 0 and 2 only
// (VectorMode::C): the quotient's columns 0..15, which hold every k < top_k the writer reads. Elementwise, so each
// element computed is the full-tile call's.
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void div_binary_tile_cols(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sfpu_binary_div,
        (APPROX, ckernel::BinaryOp::DIV, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
        idst0,
        idst1,
        odst,
        VectorMode::C)));
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void typecast_fp32_to_fp16b_cols(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_typecast_fp32_to_fp16b,
        (APPROX, 8 /* ITERATIONS */),
        idst,
        VectorMode::C));
}

void kernel_main() {
    const uint32_t pass_mask = get_arg_val<uint32_t>(0);
    const uint32_t token_mask = get_arg_val<uint32_t>(1);
    // the tree: this core sorts leaf_tiles logits tiles (one quarter of the row); the merge core (merge_inputs > 0)
    // then inserts the other leaves' sorted top-32 tiles (cb_leaf_v / cb_leaf_i) and runs the tail; a leaf core
    // (leaf_only) hands its top 32 to the merge core through cb_vals_t / cb_idx_t (its writer) and stops
    const uint32_t merge_inputs = get_arg_val<uint32_t>(2);
    const uint32_t leaf_only = get_arg_val<uint32_t>(3);
    const uint32_t live_pairs = exp_live_pairs(token_mask);
    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t cb_max_scaler = get_named_compile_time_arg_val("cb_max_scaler");
    constexpr uint32_t cb_sum_scaler = get_named_compile_time_arg_val("cb_sum_scaler");
    constexpr uint32_t cb_norm_scaler = get_named_compile_time_arg_val("cb_norm_scaler");
    constexpr uint32_t cb_max = get_named_compile_time_arg_val("cb_max");
    constexpr uint32_t cb_exps = get_named_compile_time_arg_val("cb_exps");
    constexpr uint32_t cb_recip = get_named_compile_time_arg_val("cb_recip");
    constexpr uint32_t cb_probs = get_named_compile_time_arg_val("cb_probs");
    constexpr uint32_t cb_index = get_named_compile_time_arg_val("cb_index");
    constexpr uint32_t cb_probs_ready = get_named_compile_time_arg_val("cb_probs_ready");
    constexpr uint32_t cb_vals_t = get_named_compile_time_arg_val("cb_vals_t");
    constexpr uint32_t cb_idx_t = get_named_compile_time_arg_val("cb_idx_t");
    constexpr uint32_t cb_vals = get_named_compile_time_arg_val("cb_vals");
    constexpr uint32_t cb_pad_div = get_named_compile_time_arg_val("cb_pad_div");
    constexpr uint32_t cb_sums = get_named_compile_time_arg_val("cb_sums");
    constexpr uint32_t cb_sums_ready = get_named_compile_time_arg_val("cb_sums_ready");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
    constexpr uint32_t leaf_tiles = get_named_compile_time_arg_val("leaf_tiles");
    constexpr uint32_t cb_leaf_v = get_named_compile_time_arg_val("cb_leaf_v");
    constexpr uint32_t cb_leaf_i = get_named_compile_time_arg_val("cb_leaf_i");
    constexpr uint32_t ndst = leaf_tiles < 4 ? leaf_tiles : 4;  // copy block size under fp32 dest
    static_assert(leaf_tiles % ndst == 0, "the copy blocks must tile the leaf");
    static_assert(leaf_tiles >= 2, "a leaf sorts at least two tiles (its top 32 must come out of a sort)");
    constexpr uint32_t topk_tiles = leaf_tiles;

    DataflowBuffer in0(cb_in0);
    DataflowBuffer max_scaler(cb_max_scaler);
    DataflowBuffer sum_scaler(cb_sum_scaler);
    DataflowBuffer maxv(cb_max);
    DataflowBuffer exps(cb_exps);
    DataflowBuffer recips(cb_recip);
    DataflowBuffer probs(cb_probs);

    {
        // ---- the raw logits into cb_probs (fp32): the top-k sorts the logits themselves (softmax is monotonic, so the
        // same comparisons pick the same experts); the softmax runs over the k winners only, after the sort ----
        compute_kernel_hw_startup(cb_in0, cb_probs);
        max_scaler.wait_front(1);
        sum_scaler.wait_front(1);
        copy_init(cb_in0);
        pack_reconfig_data_format(cb_probs);
        in0.wait_front(leaf_tiles);
        for (uint32_t wt = 0; wt < leaf_tiles; wt += ndst) {
            tile_regs_acquire();
            for (uint32_t wt8 = 0; wt8 < ndst; wt8++) {
                copy_tile(cb_in0, wt + wt8, wt8);
            }
            tile_regs_commit();
            probs.reserve_back(ndst);
            tile_regs_wait();
            for (uint32_t wt8 = 0; wt8 < ndst; wt8++) {
                pack_tile(wt8, cb_probs);
            }
            tile_regs_release();
            probs.push_back(ndst);
        }
        in0.pop_front(leaf_tiles);
        max_scaler.pop_front(1);
        sum_scaler.pop_front(1);
    }

    // ---- topk.cpp single core, Wt tiles, output_tiles 1, largest, stable_sort false ----
    // The running top 32 stays in DST 0 (values) / DST 2 (indices) instead of the kernel's result_prep CB round
    // trip; every new tile lands in DST 1 / DST 3 as the kernel's insertion loads it.
    DataflowBuffer index(cb_index);
    DataflowBuffer vals_t(cb_vals_t);
    DataflowBuffer idx_t(cb_idx_t);
    DataflowBuffer probs_ready(cb_probs_ready);
    // One live token: the reader transposes its row of each tile while this core sorts (cheaper than the unpacker
    // transpose); more: the reader's scalar moves would outlast the sort, so the unpacker transposes (topk.cpp's way).
    const bool reader_transpose = (token_mask & (token_mask - 1)) == 0;  // one bit (a core holds >= 1 token)
    compute_kernel_hw_startup(cb_probs, cb_index, cb_vals_t);
    ckernel::topk_tile_init();
    if (reader_transpose) {
        copy_init(cb_probs);  // one datacopy init for both 32-bit unpack-to-dest CBs; the loads switch the format only
        reconfig_data_format_srca(cb_probs, cb_index);
    }
    probs.wait_front(leaf_tiles);
    index.wait_front(leaf_tiles);
    {
        tile_regs_acquire();
        for (uint32_t w = 0; w < topk_tiles; ++w) {
            const uint32_t slot = (w == 0) ? 0 : 1;
            if (reader_transpose) {
                probs_ready.wait_front(w + 1);  // the reader transposed tile w
                frt_copy_tile(cb_probs, cb_index, w, slot);
            } else {
                frt_load_tile(cb_probs, cb_index, w, slot);
            }
            if (w != 0) {
                // the chain's sort of the 64 values in DST 0/1 (indices 2/3): topk.cpp's local sort call (unstable
                // network, largest, end phase 5), this core's token passes only
                topk_local_sort_lanes<false>(0, 0 /* largest */, 5 /* end_phase */, pass_mask);
            }
        }
        if (merge_inputs != 0) {
            // the merge: the other leaves' top-32 tiles, packed from their DST 0 / 2, land in DST 1 / 3 bit for bit
            // (32-bit unpack to dest) and go through the same insertion step, leaf by leaf
            DataflowBuffer leaf_v(cb_leaf_v);
            DataflowBuffer leaf_i(cb_leaf_i);
            leaf_v.wait_front(merge_inputs);
            leaf_i.wait_front(merge_inputs);
            for (uint32_t l = 0; l < merge_inputs; ++l) {
                reconfig_data_format_srca(cb_leaf_v);
                copy_init(cb_leaf_v);
                copy_tile(cb_leaf_v, l, 1);
                reconfig_data_format_srca(cb_leaf_v, cb_leaf_i);
                copy_init(cb_leaf_i);
                copy_tile(cb_leaf_i, l, 3);
                topk_local_sort_lanes<false>(0, 0 /* largest */, 5 /* end_phase */, pass_mask);
            }
            leaf_v.pop_front(merge_inputs);
            leaf_i.pop_front(merge_inputs);
        }
        tile_regs_commit();
    }
    probs.pop_front(leaf_tiles);
    if (reader_transpose) {
        probs_ready.pop_front(leaf_tiles);
    }
    index.pop_front(leaf_tiles);
    vals_t.reserve_back(1);
    idx_t.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_vals_t);
    pack_tile(0, cb_vals_t);
    pack_reconfig_data_format(cb_idx_t);
    pack_tile(2, cb_idx_t);
    tile_regs_release();
    vals_t.push_back(1);
    idx_t.push_back(1);
    if (leaf_only) {
        return;  // the writer sends this leaf's top 32 to the merge core
    }

    // transpose_and_pack(result_prep_val -> output_val): the reader writes the [token, k] tile of the rows this core
    // produces from cb_vals_t into cb_kvals, padded with -1e30
    DataflowBuffer pad_div(cb_pad_div);

    {
        // ---- the softmax over the k winners, as the composed chain's ops issue it: e = exp(v - v[0]) (binary_ng's
        // SFPU subtract of the fp32 [token, k] values tile and its column 0 broadcast, both written by the reader;
        // the values' columns >= top_k are -1e30, so their e is 0), then the precise exp; into the sum's input
        // (cb_vals) and the division's numerator (cb_pad_div) ----
        constexpr uint32_t cb_kvals = get_named_compile_time_arg_val("cb_kvals");
        constexpr uint32_t cb_kmax = get_named_compile_time_arg_val("cb_kmax");
        DataflowBuffer kvals(cb_kvals);
        DataflowBuffer kmax(cb_kmax);
        DataflowBuffer vals(cb_vals);
        compute_kernel_hw_startup(cb_kvals, cb_pad_div);
        kvals.wait_front(1);
        kmax.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_kvals);
        copy_init(cb_kvals);
        copy_tile(cb_kvals, 0, 0);
        reconfig_data_format_srca(cb_kvals, cb_kmax);
        copy_init(cb_kmax);
        copy_tile(cb_kmax, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        exp_tile_init<false>();
        exp_tile_live(0, live_pairs);
        tile_regs_commit();
        pad_div.reserve_back(1);
        vals.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_pad_div);
        pack_tile(0, cb_pad_div);
        pack_reconfig_data_format(cb_vals);
        pack_tile(0, cb_vals);
        tile_regs_release();
        pad_div.push_back(1);
        vals.push_back(1);
        kvals.pop_front(1);
        kmax.pop_front(1);
    }

    {
        // ---- reduce.cpp: SUM REDUCE_ROW, Ht 1, Wt 1, NC 1, enable_fp32_sfpu 1 (ttnn.sum on fp32 with fp32 dest) ----
        DataflowBuffer norm_scaler(cb_norm_scaler);
        compute_kernel_hw_startup(cb_vals, cb_norm_scaler, cb_sums);
        compute_kernel_lib::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            cb_vals,
            cb_norm_scaler,
            cb_sums,
            compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
            ReduceFp32Mode::Accurate>(
            compute_kernel_lib::ReduceInputBlockShape::of(1, 1, 1),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            compute_kernel_lib::NoOp{});
        norm_scaler.pop_front(1);
    }

    // ---- eltwise_binary_sfpu.cpp DIV (lhs DST 0, rhs DST 1: the sums tile with column 0 broadcast in place by the
    // reader), then the typecast op's fp32 -> bf16 ----
    {
        DataflowBuffer sums(cb_sums);
        DataflowBuffer sums_ready(cb_sums_ready);
        DataflowBuffer scores(cb_scores);
        compute_kernel_hw_startup(cb_pad_div, cb_scores);
        copy_init(cb_pad_div);
        div_binary_tile_init();
        pad_div.wait_front(1);
        sums_ready.wait_front(1);
        scores.reserve_back(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_sums, cb_pad_div);
        copy_init(cb_pad_div);
        copy_tile(cb_pad_div, 0, 0);
        reconfig_data_format_srca(cb_pad_div, cb_sums);
        copy_init(cb_sums);
        copy_tile(cb_sums, 0, 1);
        div_binary_tile_cols(0, 1, 0);
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        typecast_fp32_to_fp16b_cols(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_scores);
        pack_tile(0, cb_scores);
        tile_regs_release();
        scores.push_back(1);
        pad_div.pop_front(1);
        sums.pop_front(1);
        sums_ready.pop_front(1);
    }
}
