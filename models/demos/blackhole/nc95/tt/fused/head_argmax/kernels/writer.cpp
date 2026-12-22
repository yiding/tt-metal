// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 head argmax, writer: per row t < T the first maximum of this core's logit columns (ascending index, strict
// greater: the first index among equal maxima, -0 == +0), as (fp32 bits, local column). Cores > 0 send their (value,
// column) rows to slot `core` of the owner's cb_part (+ semaphore); the owner merges the slots in core order (ranges
// are ascending, so strict greater keeps the first maximum overall) and writes the [T, 2] pair tile: column 0 the
// maximum, column 1 card offset + column as fp32 (the composed max / where(eq) / min / concat).
// Compile-time args: 0 T, 1 batch, 2 cores; TensorAccessorArgs of the output.
// Runtime args: out address, g0, ng, core index, owner NoC (4: NoC 0 x, y, NoC 1 x, y), sem id.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#if defined(SAMP_LOOP)  // I3 stage A: skip blocks of 8 logits that cannot beat the running maximum
#include "../../kernels/samp_scan.h"
#endif
#if defined(SAMP_ZONES)  // measurement only
#include "api/debug/kernel_profiler.hpp"
#endif

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(1);
constexpr uint32_t cores = get_compile_time_arg_val(2);
constexpr uint32_t cb_lg = 0, cb_part = 1, cb_out = 2, cb_misc = 3;
constexpr uint32_t page_words = T * 32, slot_bytes = 128;  // slot: T <= 16 rows of (key, column)

// order-preserving signed key of an fp32 bit pattern (-0 -> +0)
inline int32_t key_of(uint32_t b) {
    if (b == 0x80000000u) {
        b = 0;
    }
    return static_cast<int32_t>(b ^ ((static_cast<uint32_t>(static_cast<int32_t>(b) >> 31)) & 0x7fffffffu));
}
inline uint32_t bits_of(int32_t k) {
    const uint32_t u = static_cast<uint32_t>(k);
    return u ^ ((static_cast<uint32_t>(k >> 31)) & 0x7fffffffu);
}
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t g0 = get_arg_val<uint32_t>(1);
    const uint32_t ng = get_arg_val<uint32_t>(2);
    const uint32_t me = get_arg_val<uint32_t>(3);
    const uint32_t owner_x = get_arg_val<uint32_t>(4 + 2 * noc_index), owner_y = get_arg_val<uint32_t>(5 + 2 * noc_index);
    const uint32_t sem = get_arg_val<uint32_t>(8);
    constexpr auto out_args = TensorAccessorArgs<3>();
    const auto OUT = TensorAccessor(out_args, out_addr);

    int32_t best[T];
    uint32_t col[T];
    for (uint32_t t = 0; t < T; ++t) {
        best[t] = static_cast<int32_t>(0x80000000u);
        col[t] = 0xffffffffu;
    }
#if defined(SAMP_ZONES)
    {
    DeviceZoneScopedN("s-argmax");
#endif
    for (uint32_t b = 0; b < ng; b += batch) {
        const uint32_t n = ng - b < batch ? ng - b : batch;
        CircularBuffer(cb_lg).wait_front(n);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_lg).get_read_ptr());
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t base_col = (g0 + b + i) * 32;
            for (uint32_t t = 0; t < T; ++t) {
                int32_t bk = best[t];
                uint32_t bc = col[t];
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* r = p + i * page_words + f * T * 16 + t * 16;
#if defined(SAMP_LOOP)
                    // the block test stays outside the element loop: inside it every element pays for it
                    for (uint32_t h = 0; h < 16; h += 8) {
                        // strictly above bk: key >= bk + 1 (bk = the largest key wraps to the smallest: a full scan)
                        const int32_t thr = static_cast<int32_t>(static_cast<uint32_t>(bk) + 1u);
                        if (!samp::any_pass(const_cast<const tt_l1_ptr uint32_t*>(r) + h, thr)) {
                            continue;
                        }
                        for (uint32_t c = h; c < h + 8; ++c) {
                            const int32_t k = key_of(r[c]);
                            if (k > bk) {
                                bk = k;
                                bc = base_col + f * 16 + c;
                            }
                        }
                    }
#else
                    for (uint32_t c = 0; c < 16; ++c) {
                        const int32_t k = key_of(r[c]);
                        if (k > bk) {
                            bk = k;
                            bc = base_col + f * 16 + c;
                        }
                    }
#endif
                }
                best[t] = bk;
                col[t] = bc;
            }
        }
        CircularBuffer(cb_lg).pop_front(n);
    }
#if defined(SAMP_ZONES)
    }
#endif

    const uint32_t part = CircularBuffer(cb_part).get_write_ptr();  // the same L1 address on every core
    if (me != 0) {
        CircularBuffer(cb_out).reserve_back(1);  // staging
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_out).get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {
            s[2 * t] = static_cast<uint32_t>(best[t]);
            s[2 * t + 1] = col[t];
        }
        noc_async_write(CircularBuffer(cb_out).get_write_ptr(), get_noc_addr(owner_x, owner_y, part + me * slot_bytes), slot_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(owner_x, owner_y, get_semaphore(sem)), 1);
        noc_async_atomic_barrier();
        return;
    }
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));
    noc_semaphore_wait(sp, cores - 1);
    noc_semaphore_set(sp, 0);
    volatile tt_l1_ptr uint32_t* parts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part);
    for (uint32_t c = 1; c < cores; ++c) {
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t k = static_cast<int32_t>(parts[c * slot_bytes / 4 + 2 * t]);
            if (k > best[t]) {
                best[t] = k;
                col[t] = parts[c * slot_bytes / 4 + 2 * t + 1];
            }
        }
    }
    CircularBuffer(cb_misc).wait_front(1);
    const float offset = *reinterpret_cast<volatile tt_l1_ptr float*>(CircularBuffer(cb_misc).get_read_ptr());
    CircularBuffer(cb_out).reserve_back(1);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_out).get_write_ptr());
    for (uint32_t w = 0; w < 1024; ++w) {
        o[w] = 0;
    }
    for (uint32_t t = 0; t < T; ++t) {  // face 0 row t: column 0 = maximum, column 1 = global index
        o[t * 16] = bits_of(best[t]);
        const float idx = offset + static_cast<float>(col[t]);
        uint32_t ib;
        __builtin_memcpy(&ib, &idx, 4);
        o[t * 16 + 1] = ib;
    }
    noc_async_write(CircularBuffer(cb_out).get_write_ptr(), OUT.get_noc_addr(0), 4096);
    noc_async_write_barrier();
}
