// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped GEMM, writer (RISCV_1). Per row tile t of the column (in job order):
// - the intermediate exchange: this core's activated tiles (cb_act, one per intermediate column it owns) into every
//   column core's cb_inter at the column's tile (cb_inter holds the row tile's intermediate_tiles columns in order).
//   Counters as the reader's x: inter_free (a core's cb_inter slot for t is reserved), inter_landed;
// - the expert rows of row tile t - 1: the compute's out_tiles bf16 tiles (this core's down groups, in plan order)
//   untilized on this RISC (an exact byte copy) and written to the expert-sorted ROW_MAJOR output, real rows only.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/dprint.h"

namespace {

constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
constexpr uint32_t cb_inter = get_named_compile_time_arg_val("cb_inter");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_wctl = get_named_compile_time_arg_val("cb_wctl");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t column_cores = get_named_compile_time_arg_val("column_cores");
constexpr uint32_t intermediate_tiles = get_named_compile_time_arg_val("intermediate_tiles");
constexpr uint32_t act_tiles = get_named_compile_time_arg_val("act_tiles");  // activated tiles of this core
constexpr uint32_t out_tiles = get_named_compile_time_arg_val("out_tiles");  // output tiles of this core
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden");
constexpr uint32_t sched_page_bytes = get_named_compile_time_arg_val("sched_page_bytes");
constexpr uint32_t sem_free_id = get_named_compile_time_arg_val("sem_inter_free");
constexpr uint32_t sem_landed_id = get_named_compile_time_arg_val("sem_inter_landed");
constexpr uint32_t ablate = get_named_compile_time_arg_val("ablate");
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t row_bytes = hidden * 2;
constexpr uint32_t stage_row_bytes = out_tiles * 64;  // one row of this core's output tiles

// debug (named arg `timing`): wall-clock laps per phase, printed once at the end
constexpr uint32_t timing = get_named_compile_time_arg_val("timing");
struct Laps {
    uint32_t acc[10] = {};
    uint32_t last = 0;
    FORCE_INLINE void start() {
        if constexpr (timing != 0) {
            last = get_timestamp_32b();
        }
    }
    FORCE_INLINE void lap(uint32_t phase) {
        if constexpr (timing != 0) {
            const uint32_t now = get_timestamp_32b();
            acc[phase] += now - last;
            last = now;
        }
    }
};

struct Column {
    uint32_t noc_x, y_first, y_last;
    uint32_t ys[column_cores];
    uint64_t multicast(uint32_t l1_addr) const {
        return noc_index == 0 ? get_noc_multicast_addr(noc_x, y_first, noc_x, y_last, l1_addr)
                              : get_noc_multicast_addr(noc_x, y_last, noc_x, y_first, l1_addr);
    }
    void raise_all(uint32_t sem_l1) const {
        for (uint32_t i = 0; i < column_cores; ++i) {
            noc_semaphore_inc(get_noc_addr(noc_x, ys[i], sem_l1), 1);
        }
    }
};

// Row r of the out_tiles tiles at `tiles_l1` (bf16, 4 faces of 16 x 16) -> one staged row of out_tiles * 32 values.
FORCE_INLINE void untilize_row(uint32_t tiles_l1, uint32_t r, uint32_t row_l1) {
    const uint32_t face = r < 16 ? 0 : 2;
    const uint32_t face_row = r & 15;
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1);
    for (uint32_t tile = 0; tile < out_tiles; ++tile) {
        const uint32_t base = tiles_l1 + tile * tile_bytes + face * 512 + face_row * 32;
        const uint32_t* left = reinterpret_cast<const uint32_t*>(base);
        const uint32_t* right = reinterpret_cast<const uint32_t*>(base + 512);
        uint32_t v[16];
#pragma GCC unroll 8
        for (uint32_t w = 0; w < 8; ++w) {
            v[w] = left[w];
            v[8 + w] = right[w];
        }
#pragma GCC unroll 16
        for (uint32_t w = 0; w < 16; ++w) {
            dst[w] = v[w];
        }
        dst += 16;
    }
}

// T10 (named arg `t10`): the compute packs the down output ROW_MAJOR (pack_untilize_dest): cb_out holds the row
// tile's 32 rows of this core's out_tiles columns (row r at r * stage_row_bytes), written as they are.
constexpr uint32_t t10 = get_named_compile_time_arg_val("t10");

}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sched_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t column_index = get_arg_val<uint32_t>(arg++);  // the schedule page: pass * columns + column
    Column column{};
    column.noc_x = get_arg_val<uint32_t>(arg++);
    for (uint32_t i = 0; i < column_cores; ++i) {
        column.ys[i] = get_arg_val<uint32_t>(arg++);
    }
    column.y_first = column.ys[0];
    column.y_last = column.ys[column_cores - 1];
    uint32_t act_columns[act_tiles];
    for (uint32_t i = 0; i < act_tiles; ++i) {
        act_columns[i] = get_arg_val<uint32_t>(arg++);
    }
    // this core's down groups: (tiles, first output tile), consecutive in the staged row
    const uint32_t groups = get_arg_val<uint32_t>(arg++);
    const uint32_t groups_arg = arg;

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto sched_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, row_bytes);
    const auto sched = TensorAccessor(sched_args, sched_addr, sched_page_bytes);

    cb_reserve_back(cb_wctl, 1);
    const uint32_t ctl_l1 = get_write_ptr(cb_wctl);
    noc_async_read(sched.get_noc_addr(column_index), ctl_l1, sched_page_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* jobs_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctl_l1);
    const uint32_t jobs = jobs_words[0];
    const uint32_t total = jobs_words[1];  // row tiles of the column
    if (jobs == 0) {
        return;
    }
    volatile tt_l1_ptr uint32_t* inter_free =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_free_id));
    volatile tt_l1_ptr uint32_t* inter_landed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_landed_id));
    cb_reserve_back(cb_stage, 1);
    const uint32_t stage_l1 = get_write_ptr(cb_stage);
    Laps laps;
    // the output side walks the jobs one row tile behind
    uint32_t out_job = 0, out_tile_in_job = 0;
    auto write_rows = [&]() {
        const uint32_t first_row_tile = jobs_words[2 + 3 * out_job + 1];
        const uint32_t rows = jobs_words[2 + 3 * out_job + 2];
        const uint32_t row_tiles = (rows + 31) / 32;
        const uint32_t row_tile = first_row_tile + out_tile_in_job;
        const uint32_t real = out_tile_in_job + 1 < row_tiles ? 32 : rows - 32 * out_tile_in_job;
        laps.lap(0);
        cb_wait_front(cb_out, out_tiles);
        laps.lap(6);
        const uint32_t tiles_l1 = get_read_ptr(cb_out);
        if constexpr (t10 == 0) {
            invalidate_l1_cache();  // the packer wrote the tiles; the untilize reads them through the RISC's cache
        }
        for (uint32_t r = 0; r < real && !(ablate & 2); ++r) {
            uint32_t row_l1 = tiles_l1 + r * stage_row_bytes;  // t10: cb_out is ROW_MAJOR already
            if constexpr (t10 == 0) {
                row_l1 = stage_l1 + r * stage_row_bytes;
                untilize_row(tiles_l1, r, row_l1);
            }
            uint32_t offset = 0;
            for (uint32_t g = 0; g < groups; ++g) {
                const uint32_t tiles = get_arg_val<uint32_t>(groups_arg + 2 * g);
                const uint32_t first = get_arg_val<uint32_t>(groups_arg + 2 * g + 1);
                noc_async_write(
                    row_l1 + offset, out.get_noc_addr(row_tile * 32 + r, first * 64), tiles * 64);
                offset += tiles * 64;
            }
        }
        noc_async_write_barrier();
        laps.lap(7);
        cb_pop_front(cb_out, out_tiles);
        if (++out_tile_in_job == row_tiles) {
            out_tile_in_job = 0;
            ++out_job;
        }
    };

    laps.start();
    for (uint32_t t = 0; t <= total; ++t) {
        if (t < total) {
            laps.lap(0);
            cb_reserve_back(cb_inter, intermediate_tiles);
            laps.lap(1);
            const uint32_t slot_l1 = get_write_ptr(cb_inter);
            column.raise_all(get_semaphore(sem_free_id));
            cb_wait_front(cb_act, act_tiles);
            laps.lap(2);
            const uint32_t act_l1 = get_read_ptr(cb_act);
            noc_semaphore_wait_min(inter_free, column_cores * (t + 1));
            laps.lap(3);
            for (uint32_t i = 0; i < act_tiles && !(ablate & 32); ++i) {
                const uint32_t dst = slot_l1 + act_columns[i] * tile_bytes;
                noc_async_write_multicast_loopback_src(
                    act_l1 + i * tile_bytes, column.multicast(dst), tile_bytes, column_cores);
            }
            noc_async_write_barrier();
            laps.lap(4);
            column.raise_all(get_semaphore(sem_landed_id));
            cb_pop_front(cb_act, act_tiles);
            noc_semaphore_wait_min(inter_landed, column_cores * (t + 1));
            laps.lap(5);
            cb_push_back(cb_inter, intermediate_tiles);
        }
        if (t > 0) {
            write_rows();
        }
    }
    noc_async_atomic_barrier();
    if constexpr (timing != 0) {
        DPRINT("MGT W {} {} {} {} {} {} {} {} {} {}\n", column_index, total, laps.acc[0], laps.acc[1], laps.acc[2],
               laps.acc[3], laps.acc[4], laps.acc[5], laps.acc[6], laps.acc[7]);
    }
}
