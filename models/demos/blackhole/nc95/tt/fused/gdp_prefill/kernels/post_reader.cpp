// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill post rows, reader. Unit u = (token row tile b of the span, head h): the chunk op's head-major o
// [H, 3N, 64] fp32 row tiles 3b..3b+2 of head h, rows 3t+2 (o_t) gathered into the unit's 2 dv tiles (token rows);
// z (P column tiles of the head) and o_norm. Compile-time: heads, pw, z_t (z's first column tile in P);
// TensorAccessorArgs of o, P, o_norm.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows.h"
#include "cbs.h"

using namespace gdp_post;
using namespace gdp_rows_dm;

namespace {
constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
constexpr uint32_t pw = get_named_compile_time_arg_val("pw");
constexpr uint32_t z_t = get_named_compile_time_arg_val("z_t");
constexpr uint32_t bt = 2048, ft = 4096;
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t p_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t ncores = get_arg_val<uint32_t>(a++);
    const uint32_t nunits = get_arg_val<uint32_t>(a++);
    const uint32_t tb0 = get_arg_val<uint32_t>(a++);
    const uint32_t rt3 = get_arg_val<uint32_t>(a++);  // row tiles of o per head (3N / 32)

    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto p_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    const auto O = TensorAccessor(o_args, o_addr);
    const auto P = TensorAccessor(p_args, p_addr);
    const auto OW = TensorAccessor(w_args, w_addr);

    cb_reserve_back(cb_one, 1);
    fill_words(get_write_ptr(cb_one), ft / 4, 0x3F800000u);
    cb_push_back(cb_one, 1);
    cb_reserve_back(cb_ost, 6);
    const uint32_t ost = get_write_ptr(cb_ost);

    for (uint32_t u = me; u < nunits; u += ncores) {
        const uint32_t b = u / heads, h = u % heads;
        for (uint32_t m = 0; m < 3; ++m) {
            for (uint32_t c = 0; c < 2; ++c) {
                noc_async_read(O.get_noc_addr((h * rt3 + 3 * b + m) * 2 + c), ost + (m * 2 + c) * ft, ft);
            }
        }
        cb_reserve_back(cb_z, dv_tiles);
        cb_reserve_back(cb_w, dv_tiles);
        const uint32_t zl = get_write_ptr(cb_z), wl = get_write_ptr(cb_w);
        for (uint32_t c = 0; c < dv_tiles; ++c) {
            noc_async_read(P.get_noc_addr((tb0 + b) * pw + z_t + h * dv_tiles + c), zl + c * bt, bt);
            noc_async_read(OW.get_noc_addr(h * dv_tiles + c), wl + c * ft, ft);
        }
        noc_async_read_barrier();
        cb_push_back(cb_z, dv_tiles);
        cb_push_back(cb_w, dv_tiles);
        cb_reserve_back(cb_o, dv_tiles);
        const uint32_t ol = get_write_ptr(cb_o);
        for (uint32_t t = 0; t < 32; ++t) {
            const uint32_t idx = 3 * t + 2, m = idx / 32, r = idx % 32;
            for (uint32_t c = 0; c < dv_tiles; ++c) {
                copy_row<4>(ol + c * ft, t, ost + (m * 2 + c) * ft, r);
            }
        }
        cb_push_back(cb_o, dv_tiles);
    }
}
