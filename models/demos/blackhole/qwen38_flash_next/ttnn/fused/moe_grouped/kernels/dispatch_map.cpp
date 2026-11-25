// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped dispatch, step 2 of 2 (one RISC per core, the chunk cores of step 1). Every core reads all chunk
// histograms and derives the same plan:
// - passes: the chunks in order, greedily grouped so that a pass's expert-sorted rows (each local expert's rows padded
//   to row tiles) fit `cap_tiles` row tiles. One pass in the common case; the host enqueues `max_passes` GEMM /
//   combine passes, the ones past the plan's are empty;
// - per pass: each local expert's rows (its pairs of the pass's chunks, chunk order = token order) from a row tile
//   `first[e]` on, the experts in ascending order.
// Core i then writes
// - the row map pages of its tokens: page token = the pass-local sorted row of each owned slot (0xFFFFFFFF else);
// - per pass, the sorted_tokens pages of the pass's row tiles r = i (mod cores): page pass * cap_tiles + r, the
//   token of each sorted row (0xFFFFFFFF: pad), read from the counting-sorted lists of step 1;
// - core k % cores: pass k's schedule (column pages pass * columns + n: job count, row tiles, then per job (expert,
//   first row tile, rows); the active experts dealt longest first to the least loaded column, cost row tiles + 3,
//   each column's jobs in expert order: host_dispatch's deal);
// - core 0: the pass table (page k: first row, end row of pass k; both 0 for an empty pass).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/dprint.h"

namespace {
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
constexpr uint32_t cores = get_named_compile_time_arg_val("cores");  // chunks
constexpr uint32_t list_page_bytes = get_named_compile_time_arg_val("list_page_bytes");
constexpr uint32_t cap_tiles = get_named_compile_time_arg_val("cap_tiles");
constexpr uint32_t max_passes = get_named_compile_time_arg_val("max_passes");
constexpr uint32_t columns = get_named_compile_time_arg_val("columns");
constexpr uint32_t sched_words = get_named_compile_time_arg_val("sched_words");
constexpr uint32_t map_words = get_named_compile_time_arg_val("map_words");
constexpr uint32_t job_cost = 3;
constexpr uint32_t hist_page_bytes = local_experts * 4;
constexpr uint32_t unowned = 0xFFFFFFFFu;
static_assert(chunk % 32 == 0, "passes split at row tiles");

// the L1 arrays are plain memory: keep the compiler from moving their accesses across the NOC traffic
FORCE_INLINE void l1_fence() { asm volatile("" ::: "memory"); }

FORCE_INLINE uint32_t tiles_of(uint32_t rows) { return (rows + 31) >> 5; }

// debug (named arg `timing`): wall-clock laps per phase, printed once at the end
constexpr uint32_t timing = get_named_compile_time_arg_val("timing");
struct Laps {
    uint32_t acc[8] = {};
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
}  // namespace

void kernel_main() {
    const uint32_t hist_addr = get_arg_val<uint32_t>(0);
    const uint32_t list_addr = get_arg_val<uint32_t>(1);
    const uint32_t map_addr = get_arg_val<uint32_t>(2);
    const uint32_t tokens_addr = get_arg_val<uint32_t>(3);
    const uint32_t sched_addr = get_arg_val<uint32_t>(4);
    const uint32_t passes_addr = get_arg_val<uint32_t>(5);
    const uint32_t me = get_arg_val<uint32_t>(6);
    const uint32_t rows = get_arg_val<uint32_t>(7);  // tokens of the row group

    constexpr auto hist_args = TensorAccessorArgs<0>();
    constexpr auto list_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    constexpr auto map_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();
    constexpr auto tokens_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    constexpr auto sched_args = TensorAccessorArgs<tokens_args.next_compile_time_args_offset()>();
    constexpr auto passes_args = TensorAccessorArgs<sched_args.next_compile_time_args_offset()>();
    const auto hist_in = TensorAccessor(hist_args, hist_addr, hist_page_bytes);
    const auto list_in = TensorAccessor(list_args, list_addr, list_page_bytes);
    const auto map_out = TensorAccessor(map_args, map_addr, map_words * 4);
    const auto tokens_out = TensorAccessor(tokens_args, tokens_addr, 128);
    const auto sched_out = TensorAccessor(sched_args, sched_addr, sched_words * 4);
    const auto passes_out = TensorAccessor(passes_args, passes_addr, 64);

    Laps laps;
    laps.start();
    // ---- L1 ----
    cb_reserve_back(cb_scratch, 1);
    uint32_t l1 = get_write_ptr(cb_scratch);
    auto carve = [&](uint32_t bytes) {
        const uint32_t at = l1;
        l1 += (bytes + 63) & ~63u;
        return at;
    };
    uint32_t* hist = reinterpret_cast<uint32_t*>(carve(cores * hist_page_bytes));  // [cores][local_experts]
    uint32_t* count = reinterpret_cast<uint32_t*>(carve(hist_page_bytes));          // the pass's rows per expert
    uint32_t* first = reinterpret_cast<uint32_t*>(carve(hist_page_bytes));          // the pass's first row tile
    uint32_t* before = reinterpret_cast<uint32_t*>(carve(hist_page_bytes));         // rows of earlier chunks
    uint32_t* order = reinterpret_cast<uint32_t*>(carve(hist_page_bytes));          // LPT order
    uint32_t* column_of = reinterpret_cast<uint32_t*>(carve(hist_page_bytes));
    uint32_t* list = reinterpret_cast<uint32_t*>(carve(list_page_bytes));
    uint32_t* map = reinterpret_cast<uint32_t*>(carve(chunk * map_words * 4));
    uint32_t* window = reinterpret_cast<uint32_t*>(carve(320));
    uint32_t* page = reinterpret_cast<uint32_t*>(carve(sched_words * 4));  // a tokens or schedule page
    uint32_t pass_start[max_passes + 1];

    for (uint32_t j = 0; j < cores; ++j) {
        noc_async_read(hist_in.get_noc_addr(j), reinterpret_cast<uint32_t>(hist) + j * hist_page_bytes, hist_page_bytes);
    }
    noc_async_read(list_in.get_noc_addr(me), reinterpret_cast<uint32_t>(list), list_page_bytes);
    noc_async_read_barrier();
    l1_fence();

    laps.lap(0);
    // ---- passes: greedy over the chunks ----
    uint32_t passes = 1;
    pass_start[0] = 0;
    {
        for (uint32_t e = 0; e < local_experts; ++e) {
            count[e] = 0;
        }
        uint32_t tiles = 0;
        for (uint32_t j = 0; j < cores; ++j) {
            const uint32_t* h = hist + j * local_experts;
            uint32_t grow = 0;
            for (uint32_t e = 0; e < local_experts; ++e) {
                grow += tiles_of(count[e] + h[e]) - tiles_of(count[e]);
            }
            if (tiles + grow > cap_tiles && j > pass_start[passes - 1] && passes < max_passes) {
                pass_start[passes++] = j;
                tiles = 0;
                for (uint32_t e = 0; e < local_experts; ++e) {
                    count[e] = h[e];
                    tiles += tiles_of(h[e]);
                }
            } else {
                for (uint32_t e = 0; e < local_experts; ++e) {
                    count[e] += h[e];
                }
                tiles += grow;
            }
        }
        pass_start[passes] = cores;
    }

    // a pass's expert rows and first row tiles; `before` = rows of the pass's chunks before `upto`
    auto plan_pass = [&](uint32_t pass, uint32_t upto) -> uint32_t {
        for (uint32_t e = 0; e < local_experts; ++e) {
            count[e] = 0;
            before[e] = 0;
        }
        for (uint32_t j = pass_start[pass]; j < pass_start[pass + 1]; ++j) {
            const uint32_t* h = hist + j * local_experts;
            for (uint32_t e = 0; e < local_experts; ++e) {
                count[e] += h[e];
            }
            if (j + 1 == upto) {
                for (uint32_t e = 0; e < local_experts; ++e) {
                    before[e] = count[e];
                }
            }
        }
        uint32_t tiles = 0;
        for (uint32_t e = 0; e < local_experts; ++e) {
            first[e] = tiles;
            tiles += tiles_of(count[e]);
        }
        return tiles;
    };

    laps.lap(1);
    // ---- the row map of this chunk's tokens ----
    const uint32_t first_token = me * chunk;
    const uint32_t tokens = first_token >= rows ? 0 : (rows - first_token < chunk ? rows - first_token : chunk);
    {
        uint32_t my_pass = 0;
        while (pass_start[my_pass + 1] <= me) {
            ++my_pass;
        }
        plan_pass(my_pass, me);  // before[e] = rows of the pass's chunks ahead of this one
        for (uint32_t w = 0; w < tokens * map_words; ++w) {
            map[w] = unowned;
        }
        const uint32_t* h = hist + me * local_experts;
        uint32_t at = 0;
        for (uint32_t e = 0; e < local_experts; ++e) {
            const uint32_t base = first[e] * 32 + before[e];
            for (uint32_t q = 0; q < h[e]; ++q, ++at) {
                const uint32_t entry = list[at];
                map[((entry >> 4) - first_token) * map_words + (entry & 15)] = base + q;
            }
        }
        for (uint32_t t = 0; t < tokens; ++t) {
            l1_fence();
            noc_async_write(
                reinterpret_cast<uint32_t>(map) + t * map_words * 4, map_out.get_noc_addr(first_token + t), map_words * 4);
        }
    }

    laps.lap(2);
    // ---- per pass: sorted_tokens pages, schedule, pass table ----
    uint32_t* entry_page = window;
    for (uint32_t pass = 0; pass < max_passes; ++pass) {
        const bool real = pass < passes;
        const uint32_t tiles = real ? plan_pass(pass, 0) : 0;
        uint32_t e = 0;
        for (uint32_t r = me; r < tiles; r += cores) {
            while (first[e] + tiles_of(count[e]) <= r) {
                ++e;
            }
            const uint32_t rank0 = (r - first[e]) * 32;
            const uint32_t rank1 = rank0 + 32 < count[e] ? rank0 + 32 : count[e];
            noc_async_write_barrier();  // `page` is free again
            for (uint32_t w = 0; w < 32; ++w) {
                page[w] = unowned;
            }
            // ranks [rank0, rank1) of expert e: chunk by chunk, each chunk's run of e in its list
            uint32_t rank = rank0, seen = 0;
            for (uint32_t j = pass_start[pass]; j < pass_start[pass + 1] && rank < rank1; ++j) {
                const uint32_t* h = hist + j * local_experts;
                if (rank >= seen + h[e]) {
                    seen += h[e];
                    continue;
                }
                uint32_t offset = 0;  // e's run in chunk j's list
                for (uint32_t x = 0; x < e; ++x) {
                    offset += h[x];
                }
                const uint32_t end = rank1 < seen + h[e] ? rank1 : seen + h[e];
                const uint32_t word0 = offset + (rank - seen), n = end - rank;
                const uint32_t byte0 = (word0 * 4) & ~63u;
                const uint32_t bytes = ((word0 + n) * 4 + 63 - byte0) & ~63u;
                noc_async_read(list_in.get_noc_addr(j, byte0), reinterpret_cast<uint32_t>(entry_page), bytes);
                noc_async_read_barrier();
    l1_fence();
                const uint32_t* entries = entry_page + (word0 * 4 - byte0) / 4;
                for (uint32_t w = 0; w < n; ++w) {
                    page[rank - rank0 + w] = entries[w] >> 4;
                }
                rank = end;
                seen += h[e];
            }
            l1_fence();
            noc_async_write(reinterpret_cast<uint32_t>(page), tokens_out.get_noc_addr(pass * cap_tiles + r), 128);
        }
        noc_async_write_barrier();

        laps.lap(3);
        if (pass % cores == me) {
            // host_dispatch's deal: active experts by (row tiles descending, expert), least loaded column first
            uint32_t active = 0;
            for (uint32_t x = 0; real && x < local_experts; ++x) {
                if (count[x] == 0) {
                    continue;
                }
                uint32_t at = active++;
                while (at > 0 && tiles_of(count[order[at - 1]]) < tiles_of(count[x])) {
                    order[at] = order[at - 1];
                    --at;
                }
                order[at] = x;
            }
            uint32_t load[columns];
            for (uint32_t c = 0; c < columns; ++c) {
                load[c] = 0;
            }
            for (uint32_t a = 0; a < active; ++a) {
                uint32_t best = 0;
                for (uint32_t c = 1; c < columns; ++c) {
                    if (load[c] < load[best]) {
                        best = c;
                    }
                }
                column_of[order[a]] = best;
                load[best] += tiles_of(count[order[a]]) + job_cost;
            }
            for (uint32_t c = 0; c < columns; ++c) {
                for (uint32_t w = 0; w < sched_words; ++w) {
                    page[w] = 0;
                }
                uint32_t jobs = 0, row_tiles = 0;
                for (uint32_t x = 0; real && x < local_experts; ++x) {
                    if (count[x] != 0 && column_of[x] == c) {
                        page[2 + 3 * jobs] = x;
                        page[3 + 3 * jobs] = first[x];
                        page[4 + 3 * jobs] = count[x];
                        ++jobs;
                        row_tiles += tiles_of(count[x]);
                    }
                }
                page[0] = jobs;
                page[1] = row_tiles;
                l1_fence();
            noc_async_write(reinterpret_cast<uint32_t>(page), sched_out.get_noc_addr(pass * columns + c), sched_words * 4);
                noc_async_write_barrier();
            }
        }
        if (me == 0) {
            for (uint32_t w = 0; w < 16; ++w) {
                window[w] = 0;
            }
            if (real) {
                const uint32_t start_row = pass_start[pass] * chunk, end_chunk_row = pass_start[pass + 1] * chunk;
                window[0] = start_row;
                window[1] = end_chunk_row < rows ? end_chunk_row : rows;
            }
            l1_fence();
            noc_async_write(reinterpret_cast<uint32_t>(window), passes_out.get_noc_addr(pass), 64);
            noc_async_write_barrier();
        }
    }
    noc_async_write_barrier();
    laps.lap(4);
    if constexpr (timing != 0) {
        DPRINT("MGD M {} {} {} {} {} {}\n", me, laps.acc[0], laps.acc[1], laps.acc[2], laps.acc[3], laps.acc[4]);
    }
    cb_push_back(cb_scratch, 1);
}
