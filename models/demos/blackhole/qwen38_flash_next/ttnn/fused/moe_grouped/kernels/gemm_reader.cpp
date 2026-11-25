// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped GEMM, reader (RISCV_0). One grid column of G cores computes one local expert at a time over the
// expert's row tiles (its job), every core a fixed slice of the expert's N (layout.core_plan).
// - The column's job list (schedule page `column`) -> cb_ctl for the compute kernel.
// - Per job: this core's slice of the expert's BF4 W0/W1 (w01_tiles) and W2 (w2_tiles) tiles from moe_compute's ring
//   layout -> cb_w01 / cb_w2, one job ahead (two slots each).
// - Per row tile: the x row tile (hidden_tiles bf16 tiles of the expert-sorted rows) gathered column-wide: core c
//   reads columns [c * piece, (c + 1) * piece) tiles of the row tile's 32 tokens (sorted_tokens page = row tile) from
//   the ROW_MAJOR hidden rows, tilizes them on this RISC (a byte copy) into its own cb_x slot and multicasts them into
//   every other column core's slot. Monotonic counters: x_free (every core raises every core's by one when its slot for row tile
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
constexpr uint32_t cb_xstage = get_named_compile_time_arg_val("cb_xstage");
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden");
constexpr uint32_t piece_row_bytes = x_piece * 64;  // one token's piece: x_piece tiles x 32 bf16
constexpr uint32_t no_token = 0xFFFFFFFFu;
constexpr uint32_t ablate = get_named_compile_time_arg_val("ablate");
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

// The staged 32 rows (piece_row_bytes each) -> x_piece bf16 tiles at dst (faces of 16 x 16, row-major in a face).
FORCE_INLINE void tilize_piece(uint32_t stage_l1, uint32_t dst_l1) {
    for (uint32_t tile = 0; tile < x_piece; ++tile) {
        for (uint32_t face = 0; face < 4; ++face) {
            const uint32_t row0 = (face >> 1) * 16;
            const uint32_t col_bytes = (tile * 32 + (face & 1) * 16) * 2;
            volatile tt_l1_ptr uint32_t* out =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1 + tile * x_tile_bytes + face * 512);
            for (uint32_t r = 0; r < 16; ++r) {
                volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    stage_l1 + (row0 + r) * piece_row_bytes + col_bytes);
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    out[w] = in[w];
                }
                out += 8;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sched_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tokens_addr = get_arg_val<uint32_t>(arg++);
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
    constexpr auto tokens_args = TensorAccessorArgs<sched_args.next_compile_time_args_offset()>();
    const auto sorted_tokens = TensorAccessor(tokens_args, tokens_addr, 128);
    const auto hidden_rows = TensorAccessor(x_args, x_addr, hidden * 2);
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
        if (ablate & 16) {
            cb_reserve_back(cb_w2, w2_tiles);
            cb_push_back(cb_w01, w01_tiles);
            cb_push_back(cb_w2, w2_tiles);
            return;
        }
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

    cb_reserve_back(cb_xstage, 1);
    const uint32_t stage_l1 = get_write_ptr(cb_xstage);
    const uint32_t tokens_l1 = stage_l1 + 32 * piece_row_bytes;
    volatile tt_l1_ptr uint32_t* tokens = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tokens_l1);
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
            noc_async_read(sorted_tokens.get_noc_addr(first_row_tile + i), tokens_l1, 128);
            noc_async_read_barrier();
            for (uint32_t r = 0; r < 32 && !(ablate & 1); ++r) {
                const uint32_t token = tokens[r];
                if (token != no_token) {
                    noc_async_read(
                        hidden_rows.get_noc_addr(token, column.self * piece_row_bytes),
                        stage_l1 + r * piece_row_bytes,
                        piece_row_bytes);
                }
            }
            noc_async_read_barrier();
            if (!(ablate & 1)) {
                tilize_piece(stage_l1, piece_l1);
            }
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
