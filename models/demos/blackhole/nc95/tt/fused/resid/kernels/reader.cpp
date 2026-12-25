// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused residual-stream program, reader: this core's K hidden tiles of the 3 streams, of the written block output
// (a write) and of each read's norm weight (rows replicated); the ones tile; then, per read, waits until all N cores
// have delivered their partial (semaphore r) and hands the gathered tiles to compute.
// Compile-time args: 0 K, 1 N, 2 write, 3 reads, 4 D tiles, 5 y page bytes; TensorAccessorArgs of S, y (a fold's
// addend), nw0, nw1, z.
// Runtime args: addresses of S, y, nw0, nw1; first hidden tile k0; semaphore ids of reads 0, 1; address of z.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "cbs.h"
#include "resid_zone.h"  // NX1 measurement zones (off by default)

using namespace resid;

namespace {
constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr bool do_write = get_compile_time_arg_val(2) != 0;
constexpr uint32_t reads = get_compile_time_arg_val(3);
constexpr uint32_t DT = get_compile_time_arg_val(4);
constexpr uint32_t y_bytes = get_compile_time_arg_val(5);
constexpr uint32_t G = (N + 3) / 4;
#ifndef RESID_NS
#define RESID_NS 3
#endif
constexpr uint32_t NS = RESID_NS;
#ifndef RESID_YP
#define RESID_YP 1
#endif
constexpr uint32_t YP = RESID_YP;  // y parts: the TP cards' gathered partials [YP, 1, rows, D] (summed in order)
#ifndef RESID_SP
#define RESID_SP 1
#endif
constexpr uint32_t SP = RESID_SP;  // S parts (one stream only): gathered partials [SP, 1, rows, D] summed in order (N18)
#ifndef RESID_Z
#define RESID_Z 0
#endif
constexpr bool has_z = RESID_Z != 0;  // a write's (or a fold's) replicated term z [1, 1, rows, D] fp32 (N18)
#ifndef RESID_A
#define RESID_A 0
#endif
// N49 one-stream fold: the addend a [1, 1, rows, D] fp32 TILE comes in as y (cb_y, K tiles), z as for a write
constexpr bool fold1 = RESID_A != 0;
constexpr bool y_in = do_write || fold1;
#ifndef RESID_ROWS
#define RESID_ROWS 16
#endif
#ifndef RESID_Y_RM
#define RESID_Y_RM 0
#endif
#ifndef RESID_S_RM
#define RESID_S_RM 0
#endif
// N39 AR rows: y parts / S parts as row-major fp32 [P, 1, rows, D] (page p * rows + r = row r of part p): rows r < rows
// go to faces 0 / 1 row r of the tile slot, the padding rows (faces 0 / 1 rows >= rows, faces 2 / 3) are zeros.
constexpr bool y_rm = RESID_Y_RM != 0;
constexpr bool s_rm = RESID_S_RM != 0;
constexpr uint32_t live_rows = RESID_ROWS;
static_assert(!(y_rm || s_rm) || (live_rows >= 1 && live_rows <= 16), "rows parts: live rows inside the top faces");

#ifndef RESID_ONES_LATE
#define RESID_ONES_LATE 0
#endif
// T1 (NC95_RESID_T1): the 1.0 tile is filled after the inputs are pushed, not before their barrier (it is first used by
// the statistic, after the exchange), so its 1024 stores leave the path the compute waits on
constexpr bool ones_late = RESID_ONES_LATE != 0;
#ifndef RESID_XC
#define RESID_XC 0
#endif
constexpr bool xc = RESID_XC != 0;  // C3 (NC95_RESID_C3): the gather through the root (writer.cpp)

inline void fill_ones() {
    CircularBuffer(cb_one).reserve_back(1);
    CoreLocalMem<volatile uint32_t> one(CircularBuffer(cb_one).get_write_ptr());
    QZB("rs-rd-one")
    for (uint32_t i = 0; i < fp32_tile_bytes / 4; ++i) {
        one[i] = 0x3F800000u;
    }
    QZE
    CircularBuffer(cb_one).push_back(1);
}

inline void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes > 0) {
        const uint32_t n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(z, dst, n);
        dst += n;
        bytes -= n;
    }
}

// fp32 tile slot dst <- hidden tile `col` (32 columns) of rows part `part` of a row-major [P, 1, live_rows, D] tensor
template <typename Acc>
inline void read_rows_tile(const Acc& A, uint32_t part, uint32_t col, uint32_t dst) {
    constexpr uint32_t row_bytes = 64, face = 1024;
    for (uint32_t r = 0; r < live_rows; ++r) {
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(A.get_noc_addr(part * live_rows + r, col * 2 * row_bytes + f * row_bytes),
                           dst + f * face + r * row_bytes, row_bytes);
        }
    }
    if constexpr (live_rows < 16) {
        zero_l1(dst + live_rows * row_bytes, (16 - live_rows) * row_bytes);
        zero_l1(dst + face + live_rows * row_bytes, (16 - live_rows) * row_bytes);
    }
    zero_l1(dst + 2 * face, 2 * face);
}

#ifndef RESID_ROWS_FAST
#define RESID_ROWS_FAST 0
#endif
// T2 (NC95_RESID_T2): read_rows_tile for all K hidden tiles of one part at once: per row one address computation and one
// stateful set-up (the row's 2K pieces of 64 B lie in one DRAM page), then 2K stateful one-packet reads. Same bytes in
// the same slots; the padding zero fills follow in zero_rows_pad (a plain read re-programs the read command buffer).
constexpr bool rows_fast = RESID_ROWS_FAST != 0;

template <typename Acc>
inline void read_rows_part(const Acc& A, uint32_t part, uint32_t col0, uint32_t dst0, uint32_t tile_bytes) {
    constexpr uint32_t row_bytes = 64, face = 1024;
    for (uint32_t r = 0; r < live_rows; ++r) {
        const uint64_t base = A.get_noc_addr(part * live_rows + r, col0 * 2 * row_bytes);
        noc_async_read_one_packet_set_state(base, row_bytes);
        const uint32_t lo = static_cast<uint32_t>(base);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t d = dst0 + k * tile_bytes + r * row_bytes;
            noc_async_read_one_packet_with_state(lo + k * 2 * row_bytes, d);
            noc_async_read_one_packet_with_state(lo + k * 2 * row_bytes + row_bytes, d + face);
        }
    }
}

inline void zero_rows_pad(uint32_t dst) {
    constexpr uint32_t row_bytes = 64, face = 1024;
    if constexpr (live_rows < 16) {
        zero_l1(dst + live_rows * row_bytes, (16 - live_rows) * row_bytes);
        zero_l1(dst + face + live_rows * row_bytes, (16 - live_rows) * row_bytes);
    }
    zero_l1(dst + 2 * face, 2 * face);
}
}  // namespace

void kernel_main() {
    QZONE("rs-rd-all")
    uint32_t a = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nw_addr[2] = {get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1)};
    a += 2;
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t sem[2] = {get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1)};
    a += 2;
    const uint32_t z_addr = get_arg_val<uint32_t>(a++);

    constexpr auto s_args = TensorAccessorArgs<6>();
    constexpr auto y_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto n0_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto n1_args = TensorAccessorArgs<n0_args.next_compile_time_args_offset()>();
    const auto S = TensorAccessor(s_args, s_addr);
    const auto Y = TensorAccessor(y_args, y_addr);
    const auto NW0 = TensorAccessor(n0_args, nw_addr[0]);
    const auto NW1 = TensorAccessor(n1_args, nw_addr[1]);
    constexpr auto z_args = TensorAccessorArgs<n1_args.next_compile_time_args_offset()>();
    const auto Z = TensorAccessor(z_args, z_addr);

    QZB("rs-rd-in")
    CircularBuffer(cb_s).reserve_back(NS * SP * K);
    const uint32_t ls = CircularBuffer(cb_s).get_write_ptr();
    for (uint32_t s = 0; s < NS * SP; ++s) {
        if constexpr (s_rm && rows_fast) {
            read_rows_part(S, s, k0, ls + s * K * fp32_tile_bytes, fp32_tile_bytes);
            for (uint32_t k = 0; k < K; ++k) {
                zero_rows_pad(ls + (s * K + k) * fp32_tile_bytes);
            }
            continue;
        }
        for (uint32_t k = 0; k < K; ++k) {
            if constexpr (s_rm) {
                read_rows_tile(S, s, k0 + k, ls + (s * K + k) * fp32_tile_bytes);
            } else {
                noc_async_read(S.get_noc_addr(s * DT + k0 + k), ls + (s * K + k) * fp32_tile_bytes, fp32_tile_bytes);
            }
        }
    }
    if constexpr (y_in) {
        CircularBuffer(cb_y).reserve_back(YP * K);
        const uint32_t ly = CircularBuffer(cb_y).get_write_ptr();
        for (uint32_t p = 0; p < YP; ++p) {
            if constexpr (y_rm && rows_fast) {
                read_rows_part(Y, p, k0, ly + p * K * y_bytes, y_bytes);
                for (uint32_t k = 0; k < K; ++k) {
                    zero_rows_pad(ly + (p * K + k) * y_bytes);
                }
                continue;
            }
            for (uint32_t k = 0; k < K; ++k) {
                if constexpr (y_rm) {
                    read_rows_tile(Y, p, k0 + k, ly + (p * K + k) * y_bytes);
                } else {
                    noc_async_read(Y.get_noc_addr(p * DT + k0 + k), ly + (p * K + k) * y_bytes, y_bytes);
                }
            }
        }
        if constexpr (has_z) {
            CircularBuffer(cb_z).reserve_back(K);
            const uint32_t lz = CircularBuffer(cb_z).get_write_ptr();
            for (uint32_t k = 0; k < K; ++k) {
                noc_async_read(Z.get_noc_addr(k0 + k), lz + k * fp32_tile_bytes, fp32_tile_bytes);
            }
        }
    }
    if constexpr (reads > 0) {
        CircularBuffer(cb_nw).reserve_back(reads * K);
        const uint32_t ln = CircularBuffer(cb_nw).get_write_ptr();
        for (uint32_t k = 0; k < K; ++k) {
            noc_async_read(NW0.get_noc_addr(k0 + k), ln + k * fp32_tile_bytes, fp32_tile_bytes);
            if constexpr (reads > 1) {
                noc_async_read(NW1.get_noc_addr(k0 + k), ln + (K + k) * fp32_tile_bytes, fp32_tile_bytes);
            }
        }
        if constexpr (!ones_late) {
            fill_ones();
        }
    }
    noc_async_read_barrier();
    CircularBuffer(cb_s).push_back(NS * SP * K);
    if constexpr (y_in) {
        CircularBuffer(cb_y).push_back(YP * K);
        if constexpr (has_z) {
            CircularBuffer(cb_z).push_back(K);
        }
    }
    if constexpr (reads > 0) {
        CircularBuffer(cb_nw).push_back(reads * K);
    }
    QZE
    if constexpr (ones_late && reads > 0) {
        fill_ones();  // T1: first used by the statistic, after the exchange
    }
    if constexpr (xc && reads > 0) {
        // C3: the root's flag (semaphore 1) follows its acknowledged broadcast of every read's gathered partials
        QZONE("rs-rd-gwait")
        CircularBuffer(cb_gat).reserve_back(reads * G);
        volatile tt_l1_ptr uint32_t* fp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem[1]));
        noc_semaphore_wait(fp, 1);
        noc_semaphore_set(fp, 0);
        CircularBuffer(cb_gat).push_back(reads * G);
    }
    for (uint32_t r = 0; r < (xc ? 0 : reads); ++r) {
        QZONE("rs-rd-gwait")  // every core's partial of read r landed (the exchange)
        CircularBuffer(cb_gat).reserve_back(G);
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem[r]));
        noc_semaphore_wait(sp, N);
        noc_semaphore_set(sp, 0);
        CircularBuffer(cb_gat).push_back(G);
    }
}
