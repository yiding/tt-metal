// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped GEMM, reader (RISCV_0). One grid column of G cores computes one local expert at a time over the
// expert's row tiles (its job), every core a fixed slice of the expert's N (layout.core_plan).
// - The column's job list (schedule page `column`) -> cb_ctl for the compute kernel.
// - Per job: this core's slice of the expert's BF4 W0/W1 (w01_tiles) and W2 (w2_tiles) tiles from moe_compute's ring
//   layout -> cb_w01 / cb_w2, one job ahead (two slots each).
// - Per row tile: the x row tile (hidden_tiles bf16 tiles of the expert-sorted rows) gathered column-wide: core c
//   reads K tiles [c * piece, (c + 1) * piece) from DRAM into its own cb_x slot and multicasts them into every other
//   column core's slot. Monotonic counters: x_free (every core raises every core's by one when its slot for row tile
//   t is reserved; the pieces of t go out at G * (t + 1)), x_landed (raised after a core's piece landed everywhere;
//   cb_x is pushed at G * (t + 1)).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_w01 = get_named_compile_time_arg_val("cb_w01");
constexpr uint32_t cb_w2 = get_named_compile_time_arg_val("cb_w2");
constexpr uint32_t cb_ctl = get_named_compile_time_arg_val("cb_ctl");
constexpr uint32_t column_cores = get_named_compile_time_arg_val("column_cores");
constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t x_piece = hidden_tiles / column_cores;
constexpr uint32_t w01_tiles = get_named_compile_time_arg_val("w01_tiles");
constexpr uint32_t w2_tiles = get_named_compile_time_arg_val("w2_tiles");
constexpr uint32_t w01_expert_tiles = get_named_compile_time_arg_val("w01_expert_tiles");  // per bank run
constexpr uint32_t w2_expert_tiles = get_named_compile_time_arg_val("w2_expert_tiles");
constexpr uint32_t sched_page_bytes = get_named_compile_time_arg_val("sched_page_bytes");
constexpr uint32_t sem_x_free_id = get_named_compile_time_arg_val("sem_x_free");
constexpr uint32_t sem_x_landed_id = get_named_compile_time_arg_val("sem_x_landed");
constexpr uint32_t ring = get_named_compile_time_arg_val("ring");
constexpr uint32_t x_tile_bytes = 2048;
constexpr uint32_t w_tile_bytes = 576;
static_assert(x_piece * column_cores == hidden_tiles, "the column splits the x row tile evenly");

struct WeightRun {
    uint32_t pos, start, count, dst_tile;
};

struct Column {
    uint32_t noc_x, y_first, y_last;  // the column rectangle
    uint32_t ys[column_cores];
    uint32_t self;
    uint64_t multicast(uint32_t l1_addr) const {
        // NOC_1 runs from the far corner
        return noc_index == 0 ? get_noc_multicast_addr(noc_x, y_first, noc_x, y_last, l1_addr)
                              : get_noc_multicast_addr(noc_x, y_last, noc_x, y_first, l1_addr);
    }
    void raise_all(uint32_t sem_l1) const {
        for (uint32_t i = 0; i < column_cores; ++i) {
            noc_semaphore_inc(get_noc_addr(noc_x, ys[i], sem_l1), 1);
        }
    }
};

}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sched_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t column_index = get_arg_val<uint32_t>(arg++);
    Column column{};
    column.self = get_arg_val<uint32_t>(arg++);
    column.noc_x = get_arg_val<uint32_t>(arg++);
    for (uint32_t i = 0; i < column_cores; ++i) {
        column.ys[i] = get_arg_val<uint32_t>(arg++);
    }
    column.y_first = column.ys[0];
    column.y_last = column.ys[column_cores - 1];
    const uint32_t slot_width = get_arg_val<uint32_t>(arg++);  // experts per weight slot
    const uint32_t w01_slot_addr[2] = {get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg + 1)};
    arg += 2;
    const uint32_t w2_slot_addr[2] = {get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg + 1)};
    arg += 2;
    uint32_t w01_banks[ring], w2_banks[ring];
    for (uint32_t i = 0; i < ring; ++i) {
        w01_banks[i] = get_arg_val<uint32_t>(arg++);
    }
    for (uint32_t i = 0; i < ring; ++i) {
        w2_banks[i] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t w01_runs = get_arg_val<uint32_t>(arg++);
    const uint32_t w01_runs_arg = arg;
    arg += 4 * w01_runs;
    const uint32_t w2_runs = get_arg_val<uint32_t>(arg++);
    const uint32_t w2_runs_arg = arg;

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto sched_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x_sorted = TensorAccessor(x_args, x_addr, x_tile_bytes);
    const auto sched = TensorAccessor(sched_args, sched_addr, sched_page_bytes);

    // the job list for the compute kernel, and this RISC's view of it
    cb_reserve_back(cb_ctl, 1);
    const uint32_t ctl_l1 = get_write_ptr(cb_ctl);
    noc_async_read(sched.get_noc_addr(column_index), ctl_l1, sched_page_bytes);
    noc_async_read_barrier();
    cb_push_back(cb_ctl, 1);
    volatile tt_l1_ptr uint32_t* jobs_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctl_l1);
    const uint32_t jobs = jobs_words[0];
    if (jobs == 0) {
        return;
    }

    volatile tt_l1_ptr uint32_t* x_free =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x_free_id));
    volatile tt_l1_ptr uint32_t* x_landed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x_landed_id));

    auto load_weights = [&](uint32_t job) {
        const uint32_t expert = jobs_words[2 + 3 * job];
        const uint32_t slot = expert / slot_width, local = expert % slot_width;
        const uint32_t w01_base = w01_slot_addr[slot] + local * w01_expert_tiles * w_tile_bytes;
        const uint32_t w2_base = w2_slot_addr[slot] + local * w2_expert_tiles * w_tile_bytes;
        cb_reserve_back(cb_w01, w01_tiles);
        const uint32_t w01_l1 = get_write_ptr(cb_w01);
        for (uint32_t r = 0; r < w01_runs; ++r) {
            const uint32_t a = w01_runs_arg + 4 * r;
            const uint32_t pos = get_arg_val<uint32_t>(a), start = get_arg_val<uint32_t>(a + 1);
            const uint32_t count = get_arg_val<uint32_t>(a + 2), dst = get_arg_val<uint32_t>(a + 3);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(w01_banks[pos], w01_base + start * w_tile_bytes),
                w01_l1 + dst * w_tile_bytes,
                count * w_tile_bytes);
        }
        cb_reserve_back(cb_w2, w2_tiles);
        const uint32_t w2_l1 = get_write_ptr(cb_w2);
        for (uint32_t r = 0; r < w2_runs; ++r) {
            const uint32_t a = w2_runs_arg + 4 * r;
            const uint32_t pos = get_arg_val<uint32_t>(a), start = get_arg_val<uint32_t>(a + 1);
            const uint32_t count = get_arg_val<uint32_t>(a + 2), dst = get_arg_val<uint32_t>(a + 3);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(w2_banks[pos], w2_base + start * w_tile_bytes),
                w2_l1 + dst * w_tile_bytes,
                count * w_tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_w01, w01_tiles);
        cb_push_back(cb_w2, w2_tiles);
    };

    load_weights(0);
    uint32_t t = 0;  // row tiles of this column so far
    for (uint32_t job = 0; job < jobs; ++job) {
        const uint32_t first_row_tile = jobs_words[2 + 3 * job + 1];
        const uint32_t rows = jobs_words[2 + 3 * job + 2];
        const uint32_t row_tiles = (rows + 31) / 32;
        for (uint32_t i = 0; i < row_tiles; ++i, ++t) {
            cb_reserve_back(cb_x, hidden_tiles);
            const uint32_t slot_l1 = get_write_ptr(cb_x);
            column.raise_all(get_semaphore(sem_x_free_id));
            const uint32_t piece_l1 = slot_l1 + column.self * x_piece * x_tile_bytes;
            const uint32_t first_page = (first_row_tile + i) * hidden_tiles + column.self * x_piece;
            for (uint32_t k = 0; k < x_piece; ++k) {
                noc_async_read(x_sorted.get_noc_addr(first_page + k), piece_l1 + k * x_tile_bytes, x_tile_bytes);
            }
            noc_async_read_barrier();
            noc_semaphore_wait_min(x_free, column_cores * (t + 1));
            noc_async_write_multicast(
                piece_l1, column.multicast(piece_l1), x_piece * x_tile_bytes, column_cores - 1);
            noc_async_write_barrier();
            column.raise_all(get_semaphore(sem_x_landed_id));
            noc_semaphore_wait_min(x_landed, column_cores * (t + 1));
            cb_push_back(cb_x, hidden_tiles);
            if (i == 0 && job + 1 < jobs) {
                load_weights(job + 1);
            }
        }
    }
    noc_async_atomic_barrier();
}
