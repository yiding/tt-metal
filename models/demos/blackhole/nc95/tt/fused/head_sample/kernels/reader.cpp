// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 head sample (N23), reader: this core's logit tiles [g0, g0 + ng), the rows the writer samples (faces 0 and 1,
// rows < 16), pushed in batches into one CB that holds the whole slice (the writer scans it twice). Page = [face 0
// rows | face 1 rows] (V rows: V * 128 bytes).
//   MODE 0 (rows): rows 0..T-1 of lg (V = T).
//   MODE 1 (residual): per lane l with a_l = abuf[l] < K: lg row l*R + a_l and qcache row l*K + a_l (V = 2B: virtual
//   row 2l = target, 2l + 1 = draft); a lane with a_l >= K reads nothing (its rows are left unread, never scanned).
// Compile-time args: 0 MODE, 1 T, 2 B, 3 R, 4 K, 5 batch; TensorAccessorArgs of lg, qc.
// Runtime args: lg, qc, abuf, g0, ng, qbase (N45b: the first draft-law slot / qcache row of lane 0; a lane's B=1
// decoder shares the lane-major draft laws of the two-lane decoder at qbase = lane * K).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t T = get_compile_time_arg_val(1);
constexpr uint32_t B = get_compile_time_arg_val(2);
constexpr uint32_t R = get_compile_time_arg_val(3);
constexpr uint32_t K = get_compile_time_arg_val(4);
constexpr uint32_t batch = get_compile_time_arg_val(5);
constexpr uint32_t V = MODE == 0 ? T : 2 * B;
constexpr uint32_t cb_lg = 0, cb_rd = 5;  // (cb 4 is the writer's scratch)
constexpr uint32_t row_bytes = 64, face_bytes = 1024, page = V * 2 * row_bytes;
}  // namespace

void kernel_main() {
    const uint32_t lg_addr = get_arg_val<uint32_t>(0);
    const uint32_t qc_addr = get_arg_val<uint32_t>(1);
    const uint32_t abuf = get_arg_val<uint32_t>(2);
    const uint32_t g0 = get_arg_val<uint32_t>(3);
    const uint32_t ng = get_arg_val<uint32_t>(4);
    const uint32_t qbase = get_arg_val<uint32_t>(5);
    constexpr auto lg_args = TensorAccessorArgs<6>();
    constexpr auto qc_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
    const auto LG = TensorAccessor(lg_args, lg_addr);
    const auto QC = TensorAccessor(qc_args, qc_addr);
    uint32_t a[B > 0 ? B : 1];
    if constexpr (MODE == 1) {
        const uint32_t s = CircularBuffer(cb_rd).get_write_ptr();
        const InterleavedAddrGen<true> A = {.bank_base_address = abuf, .page_size = 128};
        noc_async_read(A.get_noc_addr(0), s, 128);
        noc_async_read_barrier();
        for (uint32_t l = 0; l < B; ++l) {
            a[l] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s)[l];
        }
    }
    for (uint32_t b = 0; b < ng; b += batch) {
        const uint32_t n = ng - b < batch ? ng - b : batch;
        CircularBuffer(cb_lg).reserve_back(n);
        const uint32_t l1 = CircularBuffer(cb_lg).get_write_ptr();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t g = g0 + b + i;
            const uint32_t dst = l1 + i * page;
            if constexpr (MODE == 0) {
                noc_async_read(LG.get_noc_addr(g, 0), dst, T * row_bytes);
                noc_async_read(LG.get_noc_addr(g, face_bytes), dst + T * row_bytes, T * row_bytes);
            } else {
                for (uint32_t l = 0; l < B; ++l) {
                    if (a[l] >= K) {
                        continue;
                    }
                    const uint32_t rp = (l * R + a[l]) * row_bytes, rq = (qbase + l * K + a[l]) * row_bytes;
                    noc_async_read(LG.get_noc_addr(g, rp), dst + 2 * l * row_bytes, row_bytes);
                    noc_async_read(LG.get_noc_addr(g, face_bytes + rp), dst + (V + 2 * l) * row_bytes, row_bytes);
                    noc_async_read(QC.get_noc_addr(g, rq), dst + (2 * l + 1) * row_bytes, row_bytes);
                    noc_async_read(QC.get_noc_addr(g, face_bytes + rq), dst + (V + 2 * l + 1) * row_bytes, row_bytes);
                }
            }
        }
        noc_async_read_barrier();
        CircularBuffer(cb_lg).push_back(n);
    }
}
