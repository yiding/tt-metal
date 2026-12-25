// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 grammar mask (N53), one data-movement RISC per core: logit tiles [g0, g0 + ng) of the fp32 tile tensor lg, rows
// 0..rows-1 (faces 0 and 1), in place. Row r's table slot address is word r of idx (0: the row is not touched). Slot
// word g covers the 32 columns of tile g (LSB first, 1 = allowed): its low half is the row's face 0 segment, its high
// half the face 1 segment (16 fp32 = 64 bytes each). A segment is skipped (all allowed), overwritten with -inf (none
// allowed), or read, patched and written back. Allowed columns keep their bits.
// Named compile-time: rows, ng, page_words, queue. TensorAccessorArgs of lg, idx, slot. Runtime: lg, idx addresses, g0.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t ng = get_named_compile_time_arg_val("ng");
constexpr uint32_t page_words = get_named_compile_time_arg_val("page_words");
constexpr uint32_t queue = get_named_compile_time_arg_val("queue");
constexpr uint32_t seg = 64, face_bytes = 1024, NEG_INF = 0xFF800000u;

inline volatile tt_l1_ptr uint32_t* w(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }

uint64_t q_addr[queue];
uint32_t q_bits[queue];
uint32_t q_n = 0;

void flush(uint32_t buf) {
    if (q_n == 0) {
        return;
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < q_n; ++i) {
        volatile tt_l1_ptr uint32_t* p = w(buf + i * seg);
        uint32_t bits = q_bits[i];
        for (uint32_t c = 0; c < 16; ++c, bits >>= 1) {
            if (!(bits & 1)) {
                p[c] = NEG_INF;
            }
        }
        noc_async_write(buf + i * seg, q_addr[i], seg);
    }
    noc_async_writes_flushed();  // the queue's L1 is reused
    q_n = 0;
}
}  // namespace

void kernel_main() {
    const uint32_t lg_addr = get_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_arg_val<uint32_t>(1);
    const uint32_t g0 = get_arg_val<uint32_t>(2);
    constexpr auto lg_args = TensorAccessorArgs<0>();
    constexpr auto idx_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
    constexpr auto slot_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    const auto LG = TensorAccessor(lg_args, lg_addr);
    const auto IDX = TensorAccessor(idx_args, idx_addr);

    q_n = 0;
    const uint32_t l1 = CircularBuffer(0).get_write_ptr();
    const uint32_t inf = l1 + 128, bits_l1 = inf + seg, buf = bits_l1 + rows * ng * 4;
    noc_async_read(IDX.get_noc_addr(0), l1, 128);
    noc_async_read_barrier();
    bool any = false;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t slot = w(l1)[r];
        if (slot) {
            const auto SLOT = TensorAccessor(slot_args, slot);
            noc_async_read(SLOT.get_noc_addr(g0 / page_words, (g0 % page_words) * 4), bits_l1 + r * ng * 4, ng * 4);
            any = true;
        }
    }
    if (!any) {
        return;
    }
    for (uint32_t c = 0; c < 16; ++c) {
        w(inf)[c] = NEG_INF;
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < rows; ++r) {
        if (!w(l1)[r]) {
            continue;
        }
        volatile tt_l1_ptr uint32_t* bits = w(bits_l1 + r * ng * 4);
        for (uint32_t g = 0; g < ng; ++g) {
            const uint32_t v = bits[g];
            if (v == 0xFFFFFFFFu) {
                continue;
            }
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t h = f ? v >> 16 : v & 0xFFFFu;
                if (h == 0xFFFFu) {
                    continue;
                }
                const uint64_t a = LG.get_noc_addr(g0 + g, f * face_bytes + r * seg);
                if (h == 0) {
                    noc_async_write(inf, a, seg);
                    continue;
                }
                noc_async_read(a, buf + q_n * seg, seg);
                q_addr[q_n] = a;
                q_bits[q_n] = h;
                if (++q_n == queue) {
                    flush(buf);
                }
            }
        }
    }
    flush(buf);
    noc_async_write_barrier();
}
