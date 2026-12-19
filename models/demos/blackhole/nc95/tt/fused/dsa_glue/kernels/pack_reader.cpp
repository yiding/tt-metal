// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DSA prefill glue (N26), pack reader: bf16 TILE sources -> the compute's untilize blocks.
//   mode 0 (q pack): unit u < real_units: (row tile rt = u / hq, head h = u % hq): q tiles (rt, h * 8 + j), j < 8;
//                    zero units (u >= real_units) read nothing (the writer writes zero rows). cb_zero: 8 zero tiles,
//                    filled once (the [0 | q] row's first half).
//   mode 1 (kv pack): unit u = row tile rt: v tiles (rt, j) then k tiles (rt, j), j < 8.
// Named args: mode, hq, nt (column tiles of the source), real_units. Runtime: src0 (q or v), src1 (k), u0, nu.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr uint32_t hq = get_named_compile_time_arg_val("hq");
constexpr uint32_t nt = get_named_compile_time_arg_val("nt");
constexpr uint32_t real_units = get_named_compile_time_arg_val("real_units");
constexpr uint32_t cb_in = 0, cb_zero = 2;
constexpr uint32_t tile_bytes = 2048;

template <typename A>
FORCE_INLINE void read8(const A& src, uint32_t first) {
    cb_reserve_back(cb_in, 8);
    const uint32_t l1 = get_write_ptr(cb_in);
    for (uint32_t j = 0; j < 8; ++j) {
        noc_async_read(src.get_noc_addr(first + j), l1 + j * tile_bytes, tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, 8);
}
}  // namespace

void kernel_main() {
    const uint32_t a0 = get_arg_val<uint32_t>(0);
    const uint32_t a1 = get_arg_val<uint32_t>(1);
    const uint32_t u0 = get_arg_val<uint32_t>(2);
    const uint32_t nu = get_arg_val<uint32_t>(3);
    constexpr auto args0 = TensorAccessorArgs<0>();
    constexpr auto args1 = TensorAccessorArgs<args0.next_compile_time_args_offset()>();
    const auto S0 = TensorAccessor(args0, a0);
    const auto S1 = TensorAccessor(args1, a1);
    if constexpr (mode == 0) {
        cb_reserve_back(cb_zero, 8);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
        for (uint32_t i = 0; i < 8 * tile_bytes / 4; ++i) {
            z[i] = 0;
        }
        cb_push_back(cb_zero, 8);
    }
    for (uint32_t u = u0; u < u0 + nu && u < real_units; ++u) {
        if constexpr (mode == 0) {
            const uint32_t rt = u / hq, h = u % hq;
            read8(S0, rt * nt + h * 8);
        } else {
            read8(S0, u * nt);
            read8(S1, u * nt);
        }
    }
}
