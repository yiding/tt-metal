// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped dispatch, step 3 of 3 (one RISC per core, the chunk cores). Every core derives the same plan:
// - passes: the chunks in order, grouped greedily so that a pass's bound on its expert-sorted row tiles,
//   ceil(owned pairs / 32) + local_experts (each expert pads at most one row tile), fits `cap_tiles`. One pass in the
//   common case; the host enqueues `max_passes` GEMM / combine passes, the ones past the plan are empty;
// - per pass: each local expert's rows (its pairs of the pass's chunks, chunk order = token order) from row tile
//   `first[e]` on, the experts in ascending order.
// Inputs: the chunk hist pages (dispatch_count.cpp: counts, list offsets, owned total) and the expert pages
// (dispatch_expert.cpp: cumulative pairs per chunk, list offsets). Core i writes
// - the row map pages of its chunk's tokens: the pass-local sorted row of each owned slot (0xFFFFFFFF else);
// - per pass, the sorted_tokens pages of its experts e = i, i + cores, ... (page pass * cap_tiles + row tile: the
//   token of each sorted row, 0xFFFFFFFF pad), from the chunks' counting-sorted lists;
// - core k % cores: pass k's schedule (column pages pass * columns + n: job count, row tiles, then per job (expert,
//   first row tile, rows); the active experts dealt longest first, ties by expert, to the least loaded column, cost
//   row tiles + 3; each column's jobs in expert order: host_dispatch's deal);
// - core 0: the pass table (page k: first row, end row of pass k; both 0 for an empty pass).
// nc95 N9 (named arg `job_tiles`, 0 = the q38fn deal above, unchanged): each active expert's row tiles cut into jobs
// of at most `job_tiles` row tiles (one GEMM sub-job each), so a hot expert's rows spread over many columns; the jobs
// dealt longest first (the full ones, then the remainders by size), ties by (expert, piece), to the least loaded
// column (cost row tiles + 3); each column's jobs in deal order.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/dprint.h"

namespace {
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
constexpr uint32_t cores = get_named_compile_time_arg_val("cores");  // chunks
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");    // tokens of the row group
constexpr uint32_t list_page_bytes = get_named_compile_time_arg_val("list_page_bytes");
constexpr uint32_t cap_tiles = get_named_compile_time_arg_val("cap_tiles");
constexpr uint32_t max_passes = get_named_compile_time_arg_val("max_passes");
constexpr uint32_t columns = get_named_compile_time_arg_val("columns");
constexpr uint32_t sched_words = get_named_compile_time_arg_val("sched_words");
constexpr uint32_t map_words = get_named_compile_time_arg_val("map_words");
constexpr uint32_t job_cost = 3;
constexpr uint32_t job_tiles = get_named_compile_time_arg_val("job_tiles");
constexpr uint32_t max_pieces = job_tiles ? cap_tiles + local_experts : 1;  // >= sum ceil(tiles_e / job_tiles)
constexpr uint32_t hist_page_bytes = local_experts * 8 + 64;
constexpr uint32_t expert_page_bytes = ((2 * cores + 1) * 4 + 63) & ~63u;
constexpr uint32_t max_expert_tiles = (rows + 31) / 32;  // an expert has at most one pair per token
constexpr uint32_t unowned = 0xFFFFFFFFu;
static_assert(chunk % 32 == 0, "passes split at row tiles");

// the L1 arrays are plain memory: keep the compiler from moving their accesses across the NOC traffic
FORCE_INLINE void l1_fence() { asm volatile("" ::: "memory"); }
FORCE_INLINE uint32_t tiles_of(uint32_t n) { return (n + 31) >> 5; }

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
    const uint32_t experts_addr = get_arg_val<uint32_t>(1);
    const uint32_t list_addr = get_arg_val<uint32_t>(2);
    const uint32_t map_addr = get_arg_val<uint32_t>(3);
    const uint32_t tokens_addr = get_arg_val<uint32_t>(4);
    const uint32_t sched_addr = get_arg_val<uint32_t>(5);
    const uint32_t passes_addr = get_arg_val<uint32_t>(6);
    const uint32_t me = get_arg_val<uint32_t>(7);

    constexpr auto hist_args = TensorAccessorArgs<0>();
    constexpr auto experts_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<experts_args.next_compile_time_args_offset()>();
    constexpr auto map_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();
    constexpr auto tokens_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    constexpr auto sched_args = TensorAccessorArgs<tokens_args.next_compile_time_args_offset()>();
    constexpr auto passes_args = TensorAccessorArgs<sched_args.next_compile_time_args_offset()>();
    const auto hist_in = TensorAccessor(hist_args, hist_addr, hist_page_bytes);
    const auto experts_in = TensorAccessor(experts_args, experts_addr, expert_page_bytes);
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
    const uint32_t words_l1 = carve(3 * local_experts * 64);  // per expert up to three 64-byte windows
    const uint32_t totals_l1 = carve(cores * 64);
    uint32_t* my_hist = reinterpret_cast<uint32_t*>(carve(hist_page_bytes));
    uint32_t* my_list = reinterpret_cast<uint32_t*>(carve(list_page_bytes));
    uint32_t* count = reinterpret_cast<uint32_t*>(carve(local_experts * 4));
    uint32_t* first = reinterpret_cast<uint32_t*>(carve(local_experts * 4));
    uint32_t* base = reinterpret_cast<uint32_t*>(carve(local_experts * 4));
    uint32_t* order = reinterpret_cast<uint32_t*>(carve(local_experts * 4));
    uint32_t* column_of = reinterpret_cast<uint32_t*>(carve(local_experts * 4));
    uint32_t* bucket = reinterpret_cast<uint32_t*>(carve((max_expert_tiles + 2) * 4));
    uint32_t* expert_page = reinterpret_cast<uint32_t*>(carve(expert_page_bytes));
    uint32_t* map = reinterpret_cast<uint32_t*>(carve(chunk * map_words * 4));
    uint32_t* page = reinterpret_cast<uint32_t*>(carve(sched_words * 4));
    uint32_t* table = reinterpret_cast<uint32_t*>(carve(64));
    uint32_t* tokens = reinterpret_cast<uint32_t*>(carve(max_expert_tiles * 128));
    const uint32_t runs_l1 = carve(rows * 4 + cores * 128 + 64);  // one expert's list runs (64-byte windows)
    uint32_t* piece_e = reinterpret_cast<uint32_t*>(carve(max_pieces * 4));    // job_tiles > 0: (expert, piece)
    uint32_t* piece_k = reinterpret_cast<uint32_t*>(carve(max_pieces * 4));
    uint32_t* piece_col = reinterpret_cast<uint32_t*>(carve(max_pieces * 4));
    uint32_t* col_order = reinterpret_cast<uint32_t*>(carve(max_pieces * 4));  // pieces by column
    uint32_t* col_start = reinterpret_cast<uint32_t*>(carve((columns + 1) * 4));

    for (uint32_t j = 0; j < cores; ++j) {
        noc_async_read(hist_in.get_noc_addr(j, local_experts * 8), totals_l1 + j * 64, 64);
    }
    noc_async_read(hist_in.get_noc_addr(me), reinterpret_cast<uint32_t>(my_hist), hist_page_bytes);
    noc_async_read(list_in.get_noc_addr(me), reinterpret_cast<uint32_t>(my_list), list_page_bytes);
    noc_async_read_barrier();
    l1_fence();
    laps.lap(0);

    // ---- passes: greedy over the chunks' owned pairs ----
    uint32_t pass_start[max_passes + 1];
    uint32_t passes = 1;
    pass_start[0] = 0;
    {
        uint32_t owned = 0;
        for (uint32_t j = 0; j < cores; ++j) {
            const uint32_t t = reinterpret_cast<const uint32_t*>(totals_l1 + j * 64)[0];
            if (j > pass_start[passes - 1] && tiles_of(owned + t) + local_experts > cap_tiles && passes < max_passes) {
                pass_start[passes++] = j;
                owned = t;
            } else {
                owned += t;
            }
        }
        pass_start[passes] = cores;
    }
    uint32_t my_pass = 0;
    while (pass_start[my_pass + 1] <= me) {
        ++my_pass;
    }

    // word w of every expert page -> window slot s
    auto read_words = [&](uint32_t w, uint32_t slot) {
        for (uint32_t e = 0; e < local_experts; ++e) {
            noc_async_read(
                experts_in.get_noc_addr(e, (w * 4) & ~63u), words_l1 + (slot * local_experts + e) * 64, 64);
        }
    };
    auto word = [&](uint32_t w, uint32_t slot, uint32_t e) -> uint32_t {
        return reinterpret_cast<const uint32_t*>(words_l1 + (slot * local_experts + e) * 64)[((w * 4) & 63) / 4];
    };
    laps.lap(1);

    const uint32_t first_token = me * chunk;
    const uint32_t my_tokens = first_token >= rows ? 0 : (rows - first_token < chunk ? rows - first_token : chunk);
    for (uint32_t pass = 0; pass < max_passes; ++pass) {
        const bool real = pass < passes;
        const uint32_t a = real ? pass_start[pass] : 0, b = real ? pass_start[pass + 1] : 0;
        uint32_t tiles = 0;
        if (real) {
            // the pass's rows per expert: cumulative pairs at b minus at a
            read_words(b, 0);
            if (a > 0) {
                read_words(a, 1);
            }
            if (pass == my_pass) {
                read_words(me, 2);
            }
            noc_async_read_barrier();
            l1_fence();
            for (uint32_t e = 0; e < local_experts; ++e) {
                count[e] = word(b, 0, e) - (a > 0 ? word(a, 1, e) : 0);
                first[e] = tiles;
                tiles += tiles_of(count[e]);
            }
        } else {
            for (uint32_t e = 0; e < local_experts; ++e) {
                count[e] = 0;
            }
        }
        laps.lap(2);

        // ---- the row map of this chunk's tokens ----
        if (real && pass == my_pass) {
            for (uint32_t e = 0; e < local_experts; ++e) {
                base[e] = first[e] * 32 + word(me, 2, e) - (a > 0 ? word(a, 1, e) : 0);
            }
            for (uint32_t w = 0; w < my_tokens * map_words; ++w) {
                map[w] = unowned;
            }
            uint32_t at = 0;
            for (uint32_t e = 0; e < local_experts; ++e) {
                const uint32_t n = my_hist[e];
                for (uint32_t q = 0; q < n; ++q, ++at) {
                    const uint32_t entry = my_list[at];
                    map[((entry >> 4) - first_token) * map_words + (entry & 15)] = base[e] + q;
                }
            }
            l1_fence();
            for (uint32_t t = 0; t < my_tokens; ++t) {
                noc_async_write(
                    reinterpret_cast<uint32_t>(map) + t * map_words * 4,
                    map_out.get_noc_addr(first_token + t),
                    map_words * 4);
            }
        }
        laps.lap(3);

        // ---- sorted_tokens pages of this core's experts ----
        for (uint32_t e = me; real && e < local_experts; e += cores) {
            if (count[e] == 0) {
                continue;
            }
            noc_async_read(experts_in.get_noc_addr(e), reinterpret_cast<uint32_t>(expert_page), expert_page_bytes);
            noc_async_read_barrier();
            l1_fence();
            // the expert's run in each chunk of the pass, each into a 64-byte-aligned window
            uint32_t cursor = runs_l1;
            for (uint32_t j = a; j < b; ++j) {
                const uint32_t n = expert_page[j + 1] - expert_page[j];
                if (n == 0) {
                    continue;
                }
                const uint32_t byte0 = expert_page[cores + 1 + j] * 4;
                const uint32_t lo = byte0 & ~63u, hi = (byte0 + n * 4 + 63) & ~63u;
                noc_async_read(list_in.get_noc_addr(j, lo), cursor, hi - lo);
                cursor += hi - lo;
            }
            noc_async_read_barrier();
            l1_fence();
            cursor = runs_l1;
            uint32_t q = 0;
            for (uint32_t j = a; j < b; ++j) {
                const uint32_t n = expert_page[j + 1] - expert_page[j];
                if (n == 0) {
                    continue;
                }
                const uint32_t byte0 = expert_page[cores + 1 + j] * 4;
                const uint32_t lo = byte0 & ~63u, hi = (byte0 + n * 4 + 63) & ~63u;
                const uint32_t* run = reinterpret_cast<const uint32_t*>(cursor + (byte0 - lo));
                for (uint32_t w = 0; w < n; ++w) {
                    tokens[q++] = run[w] >> 4;
                }
                cursor += hi - lo;
            }
            const uint32_t expert_tiles = tiles_of(count[e]);
            for (; q < expert_tiles * 32; ++q) {
                tokens[q] = unowned;
            }
            l1_fence();
            for (uint32_t r = 0; r < expert_tiles; ++r) {
                noc_async_write(
                    reinterpret_cast<uint32_t>(tokens) + r * 128,
                    tokens_out.get_noc_addr(pass * cap_tiles + first[e] + r),
                    128);
            }
            noc_async_write_barrier();  // `tokens` is reused by the next expert
        }
        laps.lap(4);

        // ---- the pass's schedule ----
        if constexpr (job_tiles != 0) {
            if (pass % cores == me) {
                // pieces: all full pieces (expert ascending, piece ascending), then the remainders by size descending
                uint32_t np = 0;
                for (uint32_t e = 0; e < local_experts; ++e) {
                    const uint32_t full = tiles_of(count[e]) / job_tiles;
                    for (uint32_t k = 0; k < full; ++k, ++np) {
                        piece_e[np] = e;
                        piece_k[np] = k;
                    }
                }
                for (uint32_t rem = job_tiles - 1; rem >= 1; --rem) {
                    for (uint32_t e = 0; e < local_experts; ++e) {
                        if (count[e] != 0 && tiles_of(count[e]) % job_tiles == rem) {
                            piece_e[np] = e;
                            piece_k[np] = tiles_of(count[e]) / job_tiles;
                            ++np;
                        }
                    }
                }
                uint32_t load[columns];
                for (uint32_t c = 0; c <= columns; ++c) {
                    col_start[c] = 0;
                }
                for (uint32_t c = 0; c < columns; ++c) {
                    load[c] = 0;
                }
                for (uint32_t i = 0; i < np; ++i) {
                    uint32_t best = 0;
                    for (uint32_t c = 1; c < columns; ++c) {
                        if (load[c] < load[best]) {
                            best = c;
                        }
                    }
                    piece_col[i] = best;
                    const uint32_t t = tiles_of(count[piece_e[i]]) - piece_k[i] * job_tiles;
                    load[best] += (t < job_tiles ? t : job_tiles) + job_cost;
                    ++col_start[best + 1];
                }
                for (uint32_t c = 0; c < columns; ++c) {
                    col_start[c + 1] += col_start[c];
                }
                for (uint32_t c = 0; c < columns; ++c) {
                    load[c] = col_start[c];  // reused as the fill cursor
                }
                for (uint32_t i = 0; i < np; ++i) {
                    col_order[load[piece_col[i]]++] = i;
                }
                for (uint32_t c = 0; c < columns; ++c) {
                    for (uint32_t w = 0; w < sched_words; ++w) {
                        page[w] = 0;
                    }
                    uint32_t jobs = 0, row_tiles = 0;
                    for (uint32_t j = col_start[c]; j < col_start[c + 1]; ++j) {
                        const uint32_t i = col_order[j], e = piece_e[i], k0 = piece_k[i] * job_tiles;
                        const uint32_t rows_left = count[e] - k0 * 32;
                        const uint32_t n = rows_left < job_tiles * 32 ? rows_left : job_tiles * 32;
                        page[2 + 3 * jobs] = e;
                        page[3 + 3 * jobs] = first[e] + k0;
                        page[4 + 3 * jobs] = n;
                        ++jobs;
                        row_tiles += tiles_of(n);
                    }
                    page[0] = jobs;
                    page[1] = row_tiles;
                    l1_fence();
                    noc_async_write(
                        reinterpret_cast<uint32_t>(page), sched_out.get_noc_addr(pass * columns + c), sched_words * 4);
                    noc_async_write_barrier();
                }
            }
        } else if (pass % cores == me) {
            // active experts by (row tiles descending, expert ascending): a counting sort on the row tiles
            for (uint32_t v = 0; v <= max_expert_tiles + 1; ++v) {
                bucket[v] = 0;
            }
            uint32_t active = 0;
            for (uint32_t e = 0; e < local_experts; ++e) {
                if (count[e] != 0) {
                    ++bucket[tiles_of(count[e])];
                    ++active;
                }
            }
            uint32_t at = 0;
            for (uint32_t v = max_expert_tiles + 1; v-- > 1;) {
                const uint32_t n = bucket[v];
                bucket[v] = at;
                at += n;
            }
            for (uint32_t e = 0; e < local_experts; ++e) {
                if (count[e] != 0) {
                    order[bucket[tiles_of(count[e])]++] = e;
                }
            }
            uint32_t load[columns];
            for (uint32_t c = 0; c < columns; ++c) {
                load[c] = 0;
            }
            for (uint32_t i = 0; i < active; ++i) {
                uint32_t best = 0;
                for (uint32_t c = 1; c < columns; ++c) {
                    if (load[c] < load[best]) {
                        best = c;
                    }
                }
                column_of[order[i]] = best;
                load[best] += tiles_of(count[order[i]]) + job_cost;
            }
            for (uint32_t c = 0; c < columns; ++c) {
                for (uint32_t w = 0; w < sched_words; ++w) {
                    page[w] = 0;
                }
                uint32_t jobs = 0, row_tiles = 0;
                for (uint32_t e = 0; e < local_experts; ++e) {
                    if (count[e] != 0 && column_of[e] == c) {
                        page[2 + 3 * jobs] = e;
                        page[3 + 3 * jobs] = first[e];
                        page[4 + 3 * jobs] = count[e];
                        ++jobs;
                        row_tiles += tiles_of(count[e]);
                    }
                }
                page[0] = jobs;
                page[1] = row_tiles;
                l1_fence();
                noc_async_write(
                    reinterpret_cast<uint32_t>(page), sched_out.get_noc_addr(pass * columns + c), sched_words * 4);
                noc_async_write_barrier();
            }
        }
        if (me == 0) {
            for (uint32_t w = 0; w < 16; ++w) {
                table[w] = 0;
            }
            if (real) {
                const uint32_t end_row = b * chunk;
                table[0] = a * chunk;
                table[1] = end_row < rows ? end_row : rows;
            }
            l1_fence();
            noc_async_write(reinterpret_cast<uint32_t>(table), passes_out.get_noc_addr(pass), 64);
            noc_async_write_barrier();
        }
        laps.lap(5);
    }
    noc_async_write_barrier();
    if constexpr (timing != 0) {
        DPRINT("MGD M {} {} {} {} {} {} {}\n", me, laps.acc[0], laps.acc[1], laps.acc[2], laps.acc[3], laps.acc[4],
               laps.acc[5]);
    }
    cb_push_back(cb_scratch, 1);
}
