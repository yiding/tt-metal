// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill qk_tail program N, reader: the 1.0 reduce scaler, the eps tile and both gammas once; per item the eight
// tiles of its head: query head j from the qg projection rows (head j's first 256 of its 512 columns), the key / the
// value from the [k | v] projection rows. Zero-head items read nothing.
// Compile-time args: TensorAccessorArgs qg, kv, q_gamma, k_gamma. Named: kinds, qg_row_tiles, eps_bits.
// Runtime args: 0 qg, 1 kv, 2 q_gamma, 3 k_gamma addresses, 4 first item, 5 items, 6 qg tile-row base, 7 kv base.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "qk_cbs.h"

using namespace qk_tail;

template <typename Accessor>
inline void read_tiles(const Noc& noc, const Accessor& src, uint32_t cb, uint32_t first_page, uint32_t tiles) {
    CircularBuffer(cb).reserve_back(tiles);
    for (uint32_t t = 0; t < tiles; ++t) {
        noc.async_read(
            src, CircularBuffer(cb), src.get_aligned_page_size(), {.page_id = first_page + t}, {.offset_bytes = t * tile_bytes});
    }
    noc.async_read_barrier();
    CircularBuffer(cb).push_back(tiles);
}

void kernel_main() {
    const uint32_t qg_addr = get_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_arg_val<uint32_t>(1);
    const uint32_t q_gamma_addr = get_arg_val<uint32_t>(2);
    const uint32_t k_gamma_addr = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t items = get_arg_val<uint32_t>(5);
    const uint32_t qg_base = get_arg_val<uint32_t>(6);
    const uint32_t kv_base = get_arg_val<uint32_t>(7);
    constexpr uint32_t kinds = get_named_compile_time_arg_val("kinds");
    constexpr uint32_t qg_row_tiles = get_named_compile_time_arg_val("qg_row_tiles");
    constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
    constexpr auto qg_args = TensorAccessorArgs<0>();
    constexpr auto kv_args = TensorAccessorArgs<qg_args.next_compile_time_args_offset()>();
    constexpr auto q_gamma_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto k_gamma_args = TensorAccessorArgs<q_gamma_args.next_compile_time_args_offset()>();
    const auto qg = TensorAccessor(qg_args, qg_addr);
    const auto kv = TensorAccessor(kv_args, kv_addr);
    const auto q_gamma = TensorAccessor(q_gamma_args, q_gamma_addr);
    const auto k_gamma = TensorAccessor(k_gamma_args, k_gamma_addr);
    const Noc noc;

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);
    read_tiles(noc, q_gamma, cb_q_gamma, 0, head_tiles);
    read_tiles(noc, k_gamma, cb_k_gamma, 0, head_tiles);

    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t r = item / kinds, j = item % kinds;
        if (j < local_heads) {
            read_tiles(noc, qg, cb_x, (qg_base + r) * qg_row_tiles + j * 2 * head_tiles, head_tiles);
        } else if (j == key_item) {
            read_tiles(noc, kv, cb_x, (kv_base + r) * 2 * head_tiles, head_tiles);
        } else if (j == value_item) {
            read_tiles(noc, kv, cb_x, (kv_base + r) * 2 * head_tiles + head_tiles, head_tiles);
        }
    }
}
