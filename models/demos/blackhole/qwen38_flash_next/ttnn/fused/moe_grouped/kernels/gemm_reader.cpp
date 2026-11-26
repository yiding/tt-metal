// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped GEMM, reader (RISCV_0). One grid column of G cores computes one local expert at a time over the
// expert's row tiles (its job), every core a fixed slice of the expert's N (layout.core_plan).
// - The column's job list (schedule page `column`) -> cb_ctl for the compute kernel.
// - Per job: this core's slice of the expert's BF4 W0/W1 (w01_tiles) and W2 (w2_tiles) tiles from moe_compute's ring
//   layout -> cb_w01 / cb_w2, one job ahead (two slots each). The reads are issued as soon as both slots are free and
//   complete in the background (NOC transaction id `weight_trid`; the x gather waits on `x_trid` only); they are
//   pushed before the job's first row tile.
// - Per row tile: the x row tile (hidden_tiles bf16 tiles of the expert-sorted rows) gathered column-wide: core c
//   reads columns [c * piece, (c + 1) * piece) tiles of the row tile's 32 tokens (sorted_tokens page = row tile) from
//   the ROW_MAJOR hidden rows, tilizes them on this RISC (a byte copy) into its own cb_x slot and multicasts them into
//   every other column core's slot. Monotonic counters: x_free (every core raises every core's by one when its slot for row tile
//   t is reserved; the pieces of t go out at G * (t + 1)), x_landed (raised after a core's piece landed everywhere;
//   cb_x is pushed at G * (t + 1)).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/dprint.h"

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
constexpr uint32_t weight_trid = 1;
constexpr uint32_t weight_chunk = get_named_compile_time_arg_val("weight_chunk");  // tiles per row tile
constexpr uint32_t x_trid = 2;  // and 3: the two gather stages
constexpr uint32_t token_trid = 4;
constexpr uint32_t token_ring = 64;  // sorted_tokens pages
constexpr uint32_t token_block = 32;
static_assert(x_piece * column_cores == hidden_tiles, "the column splits the x row tile evenly");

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
    invalidate_l1_cache();
    for (uint32_t tile = 0; tile < x_piece; ++tile) {
        for (uint32_t face = 0; face < 4; ++face) {
            const uint32_t row0 = (face >> 1) * 16;
            const uint32_t col_bytes = (tile * 32 + (face & 1) * 16) * 2;
            volatile tt_l1_ptr uint32_t* out =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1 + tile * x_tile_bytes + face * 512);
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t* in = reinterpret_cast<const uint32_t*>(stage_l1 + (row0 + r) * piece_row_bytes + col_bytes);
                uint32_t v[8];
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    v[w] = in[w];
                }
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    out[w] = v[w];
                }
                out += 8;
            }
        }
    }
}

// T10 (named arg `x_tilize`): 1 = the compute tilizes the piece (tilize_block cb_xrm -> cb_xt, an exact copy, see
// gemm_compute.cpp) and this RISC multicasts cb_xt into every column core's cb_x slot, itself included. The gather
// reads whole token rows (5 KB requests; 512-byte piece reads ran the DRAM at a fraction of its rate next to the
// weight stream): core c reads rows c, c + G, ... of row tile t two row tiles ahead (once its compute tilized t - 2)
// and, at the top of step t, writes their pieces into the owners' cb_xrm slots t % 2 (pushed when every core's rows
// landed, ahead of any wait on the compute). 0 = this RISC gathers its piece and tilizes it (tilize_piece).
constexpr uint32_t x_tilize = get_named_compile_time_arg_val("x_tilize");
constexpr uint32_t cb_xrm = get_named_compile_time_arg_val("cb_xrm");
constexpr uint32_t cb_xt = get_named_compile_time_arg_val("cb_xt");
constexpr uint32_t cb_xrows = get_named_compile_time_arg_val("cb_xrows");
constexpr uint32_t sem_xrm_free_id = get_named_compile_time_arg_val("sem_xrm_free");
constexpr uint32_t sem_rows_landed_id = get_named_compile_time_arg_val("sem_rows_landed");
constexpr uint32_t row_bytes = hidden * 2;
constexpr uint32_t xrows_slot_bytes = (32 + column_cores - 1) / column_cores * row_bytes;  // a core's rows

}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sched_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tokens_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t column_index = get_arg_val<uint32_t>(arg++);  // the schedule page: pass * columns + column
    const uint32_t token_page0 = get_arg_val<uint32_t>(arg++);   // the pass's first sorted_tokens page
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
    noc_async_read_set_trid(x_trid);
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

    // weights: issue job j's reads into the free slots (in the background), then complete (wait + push) before job j
    // weights: job j's reads go into the free slots in chunks of at most weight_chunk tiles per row tile (a whole
    // expert at once floods the NOC ahead of the x gather), the rest when job j starts (wait + push)
    uint32_t w_base[2] = {0, 0}, w_l1[2] = {0, 0};
    uint32_t w_run = 0, w_done = 0;  // cursor: run (W0/W1 runs then W2 runs), tiles of it issued
    auto begin_weights = [&](uint32_t job) {
        const uint32_t expert = jobs_words[2 + 3 * job];
        const uint32_t slot = expert / slot_width, local = expert % slot_width;
        w_base[0] = w01_slot_addr[slot] + local * w01_expert_tiles * w_tile_bytes;
        w_base[1] = w2_slot_addr[slot] + local * w2_expert_tiles * w_tile_bytes;
        cb_reserve_back(cb_w01, w01_tiles);
        cb_reserve_back(cb_w2, w2_tiles);
        w_l1[0] = get_write_ptr(cb_w01);
        w_l1[1] = get_write_ptr(cb_w2);
        w_run = (ablate & 16) ? w01_runs + w2_runs : 0;
        w_done = 0;
    };
    auto pump_weights = [&](uint32_t budget) {
        if (w_run == w01_runs + w2_runs) {
            return;
        }
        noc_async_read_set_trid(weight_trid);
        while (budget > 0 && w_run < w01_runs + w2_runs) {
            const uint32_t which = w_run < w01_runs ? 0 : 1;
            const uint32_t a = which == 0 ? w01_runs_arg + 4 * w_run : w2_runs_arg + 4 * (w_run - w01_runs);
            const uint32_t pos = get_arg_val<uint32_t>(a), start = get_arg_val<uint32_t>(a + 1);
            const uint32_t count = get_arg_val<uint32_t>(a + 2), dst = get_arg_val<uint32_t>(a + 3);
            const uint32_t n = count - w_done < budget ? count - w_done : budget;
            const uint32_t bank = which == 0 ? w01_banks[pos] : w2_banks[pos];
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, w_base[which] + (start + w_done) * w_tile_bytes),
                w_l1[which] + (dst + w_done) * w_tile_bytes,
                n * w_tile_bytes);
            budget -= n;
            w_done += n;
            if (w_done == count) {
                ++w_run;
                w_done = 0;
            }
        }
        noc_async_read_set_trid(x_trid);
    };
    auto issue_weights = [&](uint32_t job) {
        begin_weights(job);
        pump_weights(weight_chunk);
    };
    auto complete_weights = [&]() {
        pump_weights(0xFFFFFFFFu);
        noc_async_read_barrier_with_trid(weight_trid);
        cb_push_back(cb_w01, w01_tiles);
        cb_push_back(cb_w2, w2_tiles);
    };

    // cb_xstage: two gather stages (row tile t gathers into stage t % 2 while t - 1 is tilized) and a ring of the
    // column's sorted_tokens pages, read token_block row tiles at a time
    cb_reserve_back(cb_xstage, 1);
    const uint32_t stage_bytes = 32 * piece_row_bytes;
    const uint32_t stage_l1 = get_write_ptr(cb_xstage);
    const uint32_t tokens_l1 = stage_l1 + 2 * stage_bytes;
    const uint32_t xrm_l1 = x_tilize != 0 ? get_write_ptr(cb_xrm) : 0;  // slot t % 2 (pushes of x_piece pages)
    uint32_t xrows_l1 = 0;
    if constexpr (x_tilize != 0) {
        cb_reserve_back(cb_xrows, 1);
        xrows_l1 = get_write_ptr(cb_xrows);
    }
    volatile tt_l1_ptr uint32_t* xrm_free =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xrm_free_id));
    volatile tt_l1_ptr uint32_t* rows_landed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rows_landed_id));
    volatile tt_l1_ptr uint32_t* tokens = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tokens_l1);
    const uint32_t total = jobs_words[1];

    uint32_t fill_job = 0, fill_i = 0, filled = 0;  // row tiles whose token pages are in the ring
    auto fill_tokens = [&]() {
        noc_async_read_set_trid(token_trid);
        for (uint32_t n = 0; n < token_block && filled < total; ++n, ++filled) {
            noc_async_read(
                sorted_tokens.get_noc_addr(token_page0 + jobs_words[2 + 3 * fill_job + 1] + fill_i),
                tokens_l1 + (filled % token_ring) * 128,
                128);
            if (++fill_i == (jobs_words[2 + 3 * fill_job + 2] + 31) / 32) {
                fill_i = 0;
                ++fill_job;
            }
        }
        noc_async_read_barrier_with_trid(token_trid);
    };
    auto issue_gather = [&](uint32_t step) {
        if (filled <= step) {
            fill_tokens();
        }
        const uint32_t page = (step % token_ring) * 32;
        if constexpr (x_tilize != 0) {
            // this core's rows of the row tile (r = self, self + G, ...) whole into cb_xrows slot step % 2; they are
            // cut into the column's stages by distribute(step)
            cb_reserve_back(cb_xrm, x_piece);  // the compute tilized step - 2 (only step - 1's slot is outstanding)
            column.raise_all(get_semaphore(sem_xrm_free_id));
            if (ablate & 1) {
                return;
            }
            noc_async_read_set_trid(x_trid + (step & 1));
            const uint32_t rows = xrows_l1 + (step & 1) * xrows_slot_bytes;
            for (uint32_t r = column.self, n = 0; r < 32; r += column_cores, ++n) {
                const uint32_t token = tokens[page + r];
                if (token != no_token) {
                    noc_async_read(hidden_rows.get_noc_addr(token, 0), rows + n * row_bytes, row_bytes);
                }
            }
            return;
        }
        if (ablate & 1) {
            return;
        }
        const uint32_t stage = stage_l1 + (step & 1) * stage_bytes;
        noc_async_read_set_trid(x_trid + (step & 1));
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t token = tokens[page + r];
            if (token != no_token) {
                noc_async_read(
                    hidden_rows.get_noc_addr(token, column.self * piece_row_bytes),
                    stage + r * piece_row_bytes,
                    piece_row_bytes);
            }
        }
    };
    // x_tilize: row tile t's gathered rows -> piece p of each into column core p's cb_xrm slot t % 2 at the row (its
    // ROW_MAJOR stage), once every core freed that slot; pushed when every core's rows landed
    auto distribute = [&](uint32_t t) {
        noc_async_read_barrier_with_trid(x_trid + (t & 1));
        noc_semaphore_wait_min(xrm_free, column_cores * (t + 1));
        const uint32_t page = (t % token_ring) * 32;
        const uint32_t rows = xrows_l1 + (t & 1) * xrows_slot_bytes;
        const uint32_t stage = xrm_l1 + (t & 1) * stage_bytes;
        for (uint32_t r = column.self, n = 0; r < 32; r += column_cores, ++n) {
            if (tokens[page + r] != no_token) {
                for (uint32_t p = 0; p < column_cores; ++p) {
                    noc_async_write(
                        rows + n * row_bytes + p * piece_row_bytes,
                        get_noc_addr(column.noc_x, column.ys[p], stage + r * piece_row_bytes),
                        piece_row_bytes);
                }
            }
        }
        noc_async_write_barrier();
        column.raise_all(get_semaphore(sem_rows_landed_id));
        noc_semaphore_wait_min(rows_landed, column_cores * (t + 1));
        cb_push_back(cb_xrm, x_piece);
    };

    Laps laps;
    laps.start();
    issue_weights(0);
    uint32_t issued = 1;  // jobs whose weight reads are issued
    issue_gather(0);
    if constexpr (x_tilize != 0) {
        if (total > 1) {
            issue_gather(1);  // two row tiles ahead: slot t % 2 is refilled once the compute tilized t
        }
    }
    laps.lap(0);
    uint32_t job = 0, i = 0;  // the job of row tile t, and t's index in it
    uint32_t job_row_tiles = (jobs_words[2 + 2] + 31) / 32;
    for (uint32_t t = 0; t < total; ++t) {
        if constexpr (x_tilize != 0) {
            // row tile t's rows to the compute before anything here can wait on it (the weights below wait for the
            // compute's down of t - 2, which it runs after tilizing t)
            distribute(t);
        }
        if (i == 0) {
            if (issued == job) {
                issue_weights(job);
                ++issued;
            }
            laps.lap(0);
            complete_weights();
            laps.lap(1);
        }
        // the next job's weights as soon as its slots are free (the compute is done with job - 1)
        if (issued == job + 1 && issued < jobs && cb_pages_reservable_at_back(cb_w01, w01_tiles) &&
            cb_pages_reservable_at_back(cb_w2, w2_tiles)) {
            issue_weights(issued);
            ++issued;
        } else if (issued == job + 2) {
            pump_weights(weight_chunk);
        }
        laps.lap(0);
        cb_reserve_back(cb_x, hidden_tiles);
        laps.lap(2);
        const uint32_t slot_l1 = get_write_ptr(cb_x);
        column.raise_all(get_semaphore(sem_x_free_id));
        const uint32_t piece_l1 = slot_l1 + column.self * x_piece * x_tile_bytes;
        if (x_tilize == 0 && t + 1 < total) {
            issue_gather(t + 1);
        }
        laps.lap(3);
        if constexpr (x_tilize != 0) {
            laps.lap(4);
            cb_wait_front(cb_xt, x_piece);
            if (t + 2 < total) {
                issue_gather(t + 2);
            }
            laps.lap(5);
            noc_semaphore_wait_min(x_free, column_cores * (t + 1));
            laps.lap(6);
            noc_async_write_multicast_loopback_src(
                get_read_ptr(cb_xt), column.multicast(piece_l1), x_piece * x_tile_bytes, column_cores);
            noc_async_write_barrier();
            cb_pop_front(cb_xt, x_piece);
        } else {
            noc_async_read_barrier_with_trid(x_trid + (t & 1));
            laps.lap(4);
            if (!(ablate & 1)) {
                tilize_piece(stage_l1 + (t & 1) * stage_bytes, piece_l1);
            }
            laps.lap(5);
            noc_semaphore_wait_min(x_free, column_cores * (t + 1));
            laps.lap(6);
            noc_async_write_multicast(piece_l1, column.multicast(piece_l1), x_piece * x_tile_bytes, column_cores - 1);
            noc_async_write_barrier();
        }
        laps.lap(7);
        column.raise_all(get_semaphore(sem_x_landed_id));
        noc_semaphore_wait_min(x_landed, column_cores * (t + 1));
        laps.lap(8);
        cb_push_back(cb_x, hidden_tiles);
        if (++i == job_row_tiles) {
            i = 0;
            if (++job < jobs) {
                job_row_tiles = (jobs_words[2 + 3 * job + 2] + 31) / 32;
            }
        }
    }
    noc_async_read_barrier();
    noc_async_atomic_barrier();
    if constexpr (timing != 0) {
        DPRINT("MGT R {} {} {} {} {} {} {} {} {} {} {} {}\n", column_index, column.self, total, laps.acc[0], laps.acc[1],
               laps.acc[2], laps.acc[3], laps.acc[4], laps.acc[5], laps.acc[6], laps.acc[7], laps.acc[8]);
    }
}
