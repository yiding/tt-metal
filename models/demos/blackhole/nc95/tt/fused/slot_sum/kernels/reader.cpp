// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 indexed-experts slot sum, reader. o fp32 [1, S, 1, L] (slot s = t*k + j in row 0 of tile row s), slot weights
// fp32 [1, 1, S, 1]. Per column tile c of this core and rank j: P_j = tile with row t = o[t*k + j] (row 0 of each
// face column, 64 B, 64 B aligned) and once W_j = tile with row t = ws[t*k + j] on every column.
// Compile-time args: 0 T, 1 k, 2 LT (column tiles), 3 ws tiles; TensorAccessorArgs of o, ws.
// Runtime args: o, ws addresses, c0, nc.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "../../kernels/gdp_dm.h"

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t KK = get_compile_time_arg_val(1);
constexpr uint32_t LT = get_compile_time_arg_val(2);
constexpr uint32_t WST = get_compile_time_arg_val(3);
constexpr uint32_t cb_p = 0, cb_w = 1, cb_raw = 2;
constexpr uint32_t tile_bytes = 4096;
static_assert(T <= 16, "rows inside the top faces");
}  // namespace

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t ws_addr = get_arg_val<uint32_t>(1);
    const uint32_t c0 = get_arg_val<uint32_t>(2);
    const uint32_t nc = get_arg_val<uint32_t>(3);
    constexpr auto o_args = TensorAccessorArgs<4>();
    constexpr auto ws_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto O = TensorAccessor(o_args, o_addr);
    const auto WS = TensorAccessor(ws_args, ws_addr);

    CircularBuffer(cb_raw).reserve_back(WST);
    const uint32_t raw = CircularBuffer(cb_raw).get_write_ptr();
    for (uint32_t i = 0; i < WST; ++i) {
        noc_async_read(WS.get_noc_addr(i), raw + i * tile_bytes, tile_bytes);
    }
    noc_async_read_barrier();
    // N21: zero padding. Rows >= T (and the lower faces) of the P / W tiles are never written below; left as L1
    // leftovers they made the output padding rows garbage (often non-finite), which reached consumers that mix rows
    // (0 * NaN). Both CBs are zeroed once: rows < T are overwritten every column, the rest stays 0, so the output
    // padding rows are exactly 0.
    gdp_dm::fill_words(CircularBuffer(cb_p).get_write_ptr(), 2 * KK * tile_bytes / 4, 0);
    CircularBuffer(cb_w).reserve_back(KK);
    gdp_dm::fill_words(CircularBuffer(cb_w).get_write_ptr(), KK * tile_bytes / 4, 0);
    {
        CoreLocalMem<volatile uint32_t> r(raw);
        CoreLocalMem<volatile uint32_t> w(CircularBuffer(cb_w).get_write_ptr());
        for (uint32_t j = 0; j < KK; ++j) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t s = t * KK + j;
                const uint32_t v = r[(s >> 5) * 1024 + gdp_dm::face_element(s & 31, 0)];
                const uint32_t b = j * 1024 + t * 16;
                for (uint32_t c = 0; c < 16; ++c) {
                    w[b + c] = v;
                    w[b + 256 + c] = v;
                }
            }
        }
    }
    CircularBuffer(cb_w).push_back(KK);

    for (uint32_t c = c0; c < c0 + nc; ++c) {
        CircularBuffer(cb_p).reserve_back(KK);
        const uint32_t l1 = CircularBuffer(cb_p).get_write_ptr();
        for (uint32_t j = 0; j < KK; ++j) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t s = t * KK + j;
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(O.get_noc_addr(s * LT + c, f * 1024), l1 + j * tile_bytes + f * 1024 + t * 64, 64);
                }
            }
        }
        noc_async_read_barrier();
        CircularBuffer(cb_p).push_back(KK);
    }
}
