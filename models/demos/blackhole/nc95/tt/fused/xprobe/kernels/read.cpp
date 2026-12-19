// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N16 read-rate probe (tools/n16_read_probe.py): expert-weight read patterns, data discarded into an L1 ring.
// Runs on the reader (NoC0) and optionally the writer (NoC1) RISC with half of the slots each.
//   mode 0 (interleaved pages): per slot e, per column n in [n0, n0 + ncols): pages e * LT * HT + kt * sk + n * sn for kt
//          in [0, LT); a barrier after every `bar` columns (bar = 1: the experts_idx reader's pattern).
//   mode 1 (bank direct): per slot e: `runs` reads of run_bytes from bank `bank` at base + e * bank_expert_bytes +
//          core_off + r * stride_bytes; a barrier after every `bar` runs.
// Runtime args: buf_addr, n0 | bank, core_off, nslots_here, slot ids...

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr uint32_t LT = get_named_compile_time_arg_val("lt");
constexpr uint32_t HT = get_named_compile_time_arg_val("ht");
constexpr uint32_t ncols = get_named_compile_time_arg_val("ncols");
constexpr uint32_t sk = get_named_compile_time_arg_val("sk");
constexpr uint32_t sn = get_named_compile_time_arg_val("sn");
constexpr uint32_t bar = get_named_compile_time_arg_val("bar");
constexpr uint32_t runs = get_named_compile_time_arg_val("runs");
constexpr uint32_t run_bytes = get_named_compile_time_arg_val("run_bytes");
constexpr uint32_t stride_bytes = get_named_compile_time_arg_val("stride_bytes");
constexpr uint32_t bank_expert_bytes = get_named_compile_time_arg_val("bank_expert_bytes");
constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
constexpr uint32_t ring_bytes = get_named_compile_time_arg_val("ring_bytes");

void kernel_main() {
    uint32_t a = 0;
    const uint32_t buf = get_arg_val<uint32_t>(a++);
    const uint32_t n0 = get_arg_val<uint32_t>(a++);  // mode 0: first column; mode 1: bank id
    const uint32_t core_off = get_arg_val<uint32_t>(a++);
    const uint32_t nslots = get_arg_val<uint32_t>(a++);
    const uint32_t ring = get_write_ptr(0);
    uint32_t w = 0;
    if constexpr (mode == 0) {
        const auto acc = TensorAccessor(TensorAccessorArgs<0>(), buf, tile_bytes);
        uint32_t cols = 0;
        for (uint32_t s = 0; s < nslots; ++s) {
            const uint32_t e = get_arg_val<uint32_t>(a + s);
            for (uint32_t c = 0; c < ncols; ++c) {
                const uint32_t base = e * LT * HT + (n0 + c) * sn;
                for (uint32_t kt = 0; kt < LT; ++kt) {
                    noc_async_read(acc.get_noc_addr(base + kt * sk), ring + w, tile_bytes);
                    w += tile_bytes;
                    if (w + tile_bytes > ring_bytes) {
                        w = 0;
                    }
                }
                if (++cols == bar) {
                    noc_async_read_barrier();
                    cols = 0;
                }
            }
        }
    } else {
        uint32_t n = 0;
        for (uint32_t s = 0; s < nslots; ++s) {
            const uint32_t e = get_arg_val<uint32_t>(a + s);
            const uint32_t base = buf + e * bank_expert_bytes + core_off;
            for (uint32_t r = 0; r < runs; ++r) {
                noc_async_read(get_noc_addr_from_bank_id<true>(n0, base + r * stride_bytes), ring + w, run_bytes);
                w += run_bytes;
                if (w + run_bytes > ring_bytes) {
                    w = 0;
                }
                if (++n == bar) {
                    noc_async_read_barrier();
                    n = 0;
                }
            }
        }
    }
    noc_async_read_barrier();
}
