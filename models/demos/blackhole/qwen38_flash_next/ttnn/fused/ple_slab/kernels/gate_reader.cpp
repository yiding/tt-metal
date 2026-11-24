// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_slab gate reader. Unit u = (branch u / row_tiles, row tile u % row_tiles) of the branch-major slab: the key and
// query global norms' global_tiles tiles of that tile row (bf16 [1, 4, rows, 2560]) into CBs 0 / 1, and the value
// projection's local_tiles tiles of the row tile (bf16 [1, 1, rows, 2560 / TP]) into CB 9 (the chain's value repeat
// over the branches: every branch reads the token's value row). Once per core: the scale tile (fp32, every element
// 2560^-0.5) into CB 5 and the reduce scaler into CB 3 (waited on, ignored by the accurate fold).
// Named compile-time args: global_tiles, local_tiles, row_tiles. Compile-time args: TensorAccessorArgs of key, query,
// value, scale, chained from 0. Runtime args: 0 key, 1 query, 2 value, 3 scale addresses, 4 first unit, 5 units.
#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

constexpr uint32_t global_tiles = get_named_compile_time_arg_val("global_tiles");
constexpr uint32_t local_tiles = get_named_compile_time_arg_val("local_tiles");
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;
constexpr uint32_t cb_key = 0, cb_query = 1, cb_scaler = 3, cb_scale = 5, cb_value = 9;

template <typename Accessor>
FORCE_INLINE void read_tiles(const Accessor& tensor, DataflowBuffer& buffer, uint32_t tiles, uint32_t first) {
    const Noc noc;
    for (uint32_t t = 0; t < tiles; ++t) {
        noc.async_read(
            tensor, buffer, bf16_tile_bytes, {.page_id = first + t, .offset_bytes = 0}, {.offset_bytes = t * bf16_tile_bytes});
    }
}

void kernel_main() {
    constexpr auto key_args = TensorAccessorArgs<0>();
    constexpr auto query_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    const auto key = TensorAccessor(key_args, get_arg_val<uint32_t>(0));
    const auto query = TensorAccessor(query_args, get_arg_val<uint32_t>(1));
    const auto value = TensorAccessor(value_args, get_arg_val<uint32_t>(2));
    const auto scale = TensorAccessor(scale_args, get_arg_val<uint32_t>(3));
    const uint32_t first_unit = get_arg_val<uint32_t>(4);
    const uint32_t units = get_arg_val<uint32_t>(5);
    const Noc noc;
    DataflowBuffer key_dfb(cb_key), query_dfb(cb_query), scale_dfb(cb_scale), value_dfb(cb_value);
    scale_dfb.reserve_back(1);
    noc.async_read(scale, scale_dfb, fp32_tile_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    scale_dfb.push_back(1);
    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t m = u % row_tiles;
        key_dfb.reserve_back(global_tiles);
        query_dfb.reserve_back(global_tiles);
        read_tiles(key, key_dfb, global_tiles, u * global_tiles);
        read_tiles(query, query_dfb, global_tiles, u * global_tiles);
        noc.async_read_barrier();
        key_dfb.push_back(global_tiles);
        query_dfb.push_back(global_tiles);
        value_dfb.reserve_back(local_tiles);
        read_tiles(value, value_dfb, local_tiles, m * local_tiles);
        noc.async_read_barrier();
        value_dfb.push_back(local_tiles);
    }
}
