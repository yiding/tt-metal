// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader (RISCV_0) of one expert group core.
// 1. Routing: each core turns its share of the tokens into local (expert, token, score, k) entries with moe_compute's
//    mapping rules, one per (token, k), and sends them to the root core (core 0). The root sorts them by local expert
//    into the routing table, splits each expert's rows into jobs dealt to the expert groups, writes the table block to
//    DRAM for the placement program, and signals the other cores to read the table back. Prefill-sized calls build the
//    same table in parallel instead (parallel_routing_table): the cores scan their per-expert counts, place their own
//    entries, and only gather the result at the root. Small calls (decode) route every token on every core and build
//    the same table there (replicated_routing): no gather, no ready signal, no read back; the root still writes the
//    table block.
// 2. Streams this core's W0/W1 column groups and W2 output groups of each job into cb_w in compute order, from
//    moe_compute's prepared weight layout. Weight-stationary units are gate/up chunk-major, down group-major, each
//    padded to the same number of CB blocks.
// 3. Weight-stationary jobs: between weight reads, writes the job rows the compute packed into cb_rows to the row
//    buffer as row-major rows (OutputRows), off the writer, which their x pieces and exchanges keep busy. With one row
//    tile per job the writer writes them (rows_writer.cpp).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "expert_rows_common.h"

namespace {

using expert_rows::GroupRun;
using expert_rows::JobRecord;

constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t block_packets = get_named_compile_time_arg_val("block_packets");
constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
constexpr uint32_t block_slots = get_named_compile_time_arg_val("block_slots");
constexpr uint32_t blocks_in_flight = get_named_compile_time_arg_val("blocks_in_flight");
constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t global_experts = get_named_compile_time_arg_val("global_experts");
constexpr uint32_t index_page_bytes = get_named_compile_time_arg_val("index_page_bytes");
constexpr uint32_t mapping_page_bytes = get_named_compile_time_arg_val("mapping_page_bytes");
constexpr uint32_t tokens_per_source = get_named_compile_time_arg_val("tokens_per_source");
constexpr uint32_t expert_groups = get_named_compile_time_arg_val("expert_groups");
constexpr uint32_t job_rows = get_named_compile_time_arg_val("job_rows");
constexpr uint32_t grid_w = get_named_compile_time_arg_val("grid_w");
constexpr uint32_t grid_h = get_named_compile_time_arg_val("grid_h");
constexpr uint32_t mask_words = get_named_compile_time_arg_val("mask_words");
constexpr uint32_t sem_entries = get_named_compile_time_arg_val("sem_entries");
constexpr uint32_t sem_table = get_named_compile_time_arg_val("sem_table");
constexpr uint32_t l1_alignment = get_named_compile_time_arg_val("l1_alignment");
constexpr uint32_t dram_alignment = get_named_compile_time_arg_val("dram_alignment");
// cb_routing byte offsets (RoutingLayout, moe_expert_rows_plan.hpp)
constexpr uint32_t routing_own_mapping = get_named_compile_time_arg_val("routing_own_mapping");
constexpr uint32_t routing_source_mappings = get_named_compile_time_arg_val("routing_source_mappings");
constexpr uint32_t routing_token_ids = get_named_compile_time_arg_val("routing_token_ids");
constexpr uint32_t routing_token_scores = get_named_compile_time_arg_val("routing_token_scores");
constexpr uint32_t routing_ctl = get_named_compile_time_arg_val("routing_ctl");
constexpr uint32_t routing_active_experts = get_named_compile_time_arg_val("routing_active_experts");
constexpr uint32_t routing_expert_rows = get_named_compile_time_arg_val("routing_expert_rows");
constexpr uint32_t routing_expert_first_rows = get_named_compile_time_arg_val("routing_expert_first_rows");
constexpr uint32_t routing_table = get_named_compile_time_arg_val("routing_table");  // the table block
constexpr uint32_t routing_jobs = get_named_compile_time_arg_val("routing_jobs");
constexpr uint32_t routing_entry_areas = get_named_compile_time_arg_val("routing_entry_areas");
// every core routes every token and builds the whole routing table itself (RoutingLayout, moe_expert_rows_plan.hpp)
constexpr bool replicated_routing = get_named_compile_time_arg_val("replicated_routing") == 1;
// prepared weight layout, in tiles (PreparedLayout, moe_expert_rows_plan.hpp)
constexpr uint32_t w0_w1_group_tiles = get_named_compile_time_arg_val("w0_w1_group_tiles");
constexpr uint32_t w0_w1_piece_tiles = get_named_compile_time_arg_val("w0_w1_piece_tiles");
constexpr uint32_t w2_group_tiles = get_named_compile_time_arg_val("w2_group_tiles");
constexpr uint32_t w2_slice_tiles = get_named_compile_time_arg_val("w2_slice_tiles");
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t chunk_tiles = get_named_compile_time_arg_val("chunk_tiles");
constexpr uint32_t chunk_blocks = get_named_compile_time_arg_val("chunk_blocks");
constexpr uint32_t w2_chunk_rows = get_named_compile_time_arg_val("w2_chunk_rows");
constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t intermediate_tiles = get_named_compile_time_arg_val("intermediate_tiles");
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") == 1;
constexpr uint32_t ctl_words = get_named_compile_time_arg_val("ctl_words");
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");  // 2 hidden_size
constexpr uint32_t chunk_piece_max = get_named_compile_time_arg_val("chunk_piece_max");
// Weight-stationary job cost in host-scaled cycles (JobCycles): weight stream, compute per row tile of a held job, and
// compute of a one-row-tile job.
constexpr uint32_t deal_stream = get_named_compile_time_arg_val("deal_stream");
constexpr uint32_t deal_row_tile = get_named_compile_time_arg_val("deal_row_tile");
constexpr uint32_t deal_single = get_named_compile_time_arg_val("deal_single");

constexpr uint32_t bias_rows = has_bias ? 1 : 0;  // the bias K row of the prepared weights
// jobs of several row tiles: held units, padded passes, per-job row tiles
constexpr bool weight_stationary = row_tiles > 1;
static_assert(!(replicated_routing && weight_stationary), "replicated routing lists one-row-tile jobs only");
constexpr expert_rows::TableLayout table_block =
    expert_rows::table_layout(tokens, top_k, local_experts, dram_alignment);
// what the other cores read of the ctl block (expert_rows::ctl_bytes)
constexpr uint32_t ctl_bytes = weight_stationary
                                   ? expert_rows::align_up(expert_rows::ctl_bytes(expert_groups), l1_alignment)
                                   : expert_rows::ctl_header_bytes;

constexpr uint32_t block_bytes = block_tiles * weight_tile_bytes;
constexpr uint32_t packet_tiles = expert_rows::div_up(block_tiles, block_packets);  // tiles per NoC packet of a block
static_assert(packet_tiles * weight_tile_bytes <= NOC_MAX_BURST_SIZE, "a block's packets fit a NoC burst each");
static_assert(top_k >= 1 && top_k <= 32, "top_k in 1..32 (kMaxTopK, moe_expert_rows_plan.hpp)");
constexpr uint32_t index_page_entries = index_page_bytes / expert_rows::u16_bytes;
constexpr uint16_t not_local = 0xFFFFu;

constexpr uint32_t single_chunk_tiles = expert_rows::single_chunk_tiles(chunk_tiles, row_tiles, hidden_tiles);
constexpr uint32_t gate_up_chunks = expert_rows::div_up(hidden_tiles, chunk_tiles);
constexpr uint32_t single_chunks = expert_rows::div_up(hidden_tiles, single_chunk_tiles);
constexpr uint32_t down_chunks = expert_rows::div_up(intermediate_tiles, w2_chunk_rows);
constexpr uint32_t unit_blocks = weight_stationary ? chunk_blocks : 1;
// one transaction id per block in flight, from 1; weight-stationary, the output rows' local copies take the last id
constexpr uint32_t copy_trid = NOC_MAX_TRANSACTION_ID;
constexpr uint32_t block_trids = weight_stationary ? copy_trid - 1 : NOC_MAX_TRANSACTION_ID;
constexpr uint32_t transaction_ids = block_slots < block_trids ? block_slots : block_trids;
static_assert(blocks_in_flight < transaction_ids, "blocks_in_flight < transaction_ids: one id per block in flight");

// common args: source count, mapping row of each source, virtual x / y of the grid, mask of the program's cores, bank
// of each W0/W1 piece (shard); the index of the first arg of each list
struct CommonArgs {
    uint32_t virtual_x_arg, virtual_y_arg, all_cores_mask_arg, piece_banks_arg;
};

FORCE_INLINE CommonArgs common_args() {
    const uint32_t virtual_x_arg = get_common_arg_val<uint32_t>(0) + 1;
    const uint32_t virtual_y_arg = virtual_x_arg + grid_w;
    const uint32_t all_cores_mask_arg = virtual_y_arg + grid_h;
    return {virtual_x_arg, virtual_y_arg, all_cores_mask_arg, all_cores_mask_arg + mask_words};
}

FORCE_INLINE uint32_t source_mapping_row(uint32_t source) { return get_common_arg_val<uint32_t>(1 + source); }

// The tokens this core routes, [first, end), and the sources (mapping rows) they come from.
struct TokenRange {
    uint32_t first, end;
    uint32_t first_source, sources;
};

FORCE_INLINE TokenRange token_range(uint32_t core_index, uint32_t program_cores) {
    const uint32_t first = core_index * tokens / program_cores, end = (core_index + 1) * tokens / program_cores;
    const uint32_t first_source = end > first ? first / tokens_per_source : 0;
    const uint32_t sources = end > first ? (end - 1) / tokens_per_source - first_source + 1 : 0;
    return {first, end, first_source, sources};
}

// Entry area of core i (routing_entry_areas, expert_rows::entry_area_bytes): u32 count, then u16 expert[capacity],
// token[capacity], score[capacity], k_index[capacity].
struct EntryArea {
    uint32_t addr;
    tt_l1_ptr uint16_t* expert;
    tt_l1_ptr uint16_t* token;
    tt_l1_ptr uint16_t* score;
    tt_l1_ptr uint16_t* k_index;
    FORCE_INLINE uint32_t count() const { return *reinterpret_cast<const tt_l1_ptr uint32_t*>(addr); }
};

FORCE_INLINE EntryArea entry_area(uint32_t routing, uint32_t core, uint32_t area_bytes, uint32_t capacity) {
    const uint32_t addr = routing + routing_entry_areas + core * area_bytes;
    tt_l1_ptr uint16_t* expert = reinterpret_cast<tt_l1_ptr uint16_t*>(addr + sizeof(uint32_t));
    return {addr, expert, expert + capacity, expert + 2 * capacity, expert + 3 * capacity};
}

// The device's own mapping row, the mapping rows of this core's sources, and its tokens' expert ids and scores.
template <typename MappingAccessor, typename IndicesAccessor, typename ScoresAccessor>
FORCE_INLINE void read_routing_inputs(
    const Noc& noc,
    const MappingAccessor& mapping,
    const IndicesAccessor& indices,
    const ScoresAccessor& scores,
    uint32_t routing,
    const TokenRange& range,
    uint32_t device_id) {
    // each row at the mapping's page stride: a DRAM read keeps its source address's alignment in L1
    constexpr uint32_t mapping_bytes = global_experts * expert_rows::u16_bytes;
    noc.async_read(
        mapping, CoreLocalMem<uint32_t>(routing + routing_own_mapping), mapping_bytes, {.page_id = device_id}, {});
    for (uint32_t source = 0; source < range.sources; ++source) {
        if (replicated_routing && source_mapping_row(range.first_source + source) == device_id) {
            continue;  // collect_entries_direct reads the own row for this source
        }
        noc.async_read(
            mapping,
            CoreLocalMem<uint32_t>(routing + routing_source_mappings + source * mapping_page_bytes),
            mapping_bytes,
            {.page_id = source_mapping_row(range.first_source + source)},
            {});
    }
    // The tokens' pages land at index_page_bytes each. When a tensor's pages of this range lie back to back on one core
    // (the drain core's one-core L1 shard: its page pitch is the aligned page, index_page_bytes) they come in one read
    // of the same bytes instead of a read per page: every core of the program reads them, and one read per token page
    // made that core's L1 a hot spot.
    const uint32_t range_tokens = range.end - range.first;
    if (range_tokens == 0) {
        noc.async_read_barrier();
        return;
    }
    const uint64_t range_bytes = uint64_t(range_tokens - 1) * index_page_bytes;
    const bool indices_contiguous =
        indices.get_noc_addr(range.end - 1) == indices.get_noc_addr(range.first) + range_bytes;
    const bool scores_contiguous = scores.get_noc_addr(range.end - 1) == scores.get_noc_addr(range.first) + range_bytes;
    if (indices_contiguous) {
        noc.async_read(
            indices,
            CoreLocalMem<uint32_t>(routing + routing_token_ids),
            range_tokens * index_page_bytes,
            {.page_id = range.first},
            {});
    }
    if (scores_contiguous) {
        noc.async_read(
            scores,
            CoreLocalMem<uint32_t>(routing + routing_token_scores),
            range_tokens * index_page_bytes,
            {.page_id = range.first},
            {});
    }
    for (uint32_t token = range.first; token < range.end; ++token) {
        if (!indices_contiguous) {
            noc.async_read(
                indices,
                CoreLocalMem<uint32_t>(routing + routing_token_ids + (token - range.first) * index_page_bytes),
                index_page_bytes,
                {.page_id = token},
                {});
        }
        if (!scores_contiguous) {
            noc.async_read(
                scores,
                CoreLocalMem<uint32_t>(routing + routing_token_scores + (token - range.first) * index_page_bytes),
                index_page_bytes,
                {.page_id = token},
                {});
        }
    }
    noc.async_read_barrier();
}

// The mapping rows in place: the own row becomes each global expert's local expert (not_local unless the device maps
// it to itself), each source's row the local expert of the experts that source sends to this device.
FORCE_INLINE void map_to_local_experts(uint32_t routing, uint32_t sources, uint32_t device_id) {
    // this RISC alone works on the scratch after the reads: plain pointers
    tt_l1_ptr uint16_t* local_expert = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_own_mapping);
    uint32_t next_local_expert = 0;
    for (uint32_t expert = 0; expert < global_experts; ++expert) {
        local_expert[expert] = local_expert[expert] == device_id ? next_local_expert++ : not_local;
    }
    for (uint32_t source = 0; source < sources; ++source) {
        tt_l1_ptr uint16_t* source_expert =
            reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_source_mappings + source * mapping_page_bytes);
        for (uint32_t expert = 0; expert < global_experts; ++expert) {
            source_expert[expert] = source_expert[expert] == device_id ? local_expert[expert] : not_local;
        }
    }
}

// This core's local entries (local expert, token, score, k) in token order, then k order, into its entry area.
FORCE_INLINE void collect_local_entries(uint32_t routing, const EntryArea& area, const TokenRange& range) {
    const tt_l1_ptr uint16_t* token_ids = reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_token_ids);
    const tt_l1_ptr uint16_t* token_scores =
        reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_token_scores);
    uint32_t entry_count = 0;
    for (uint32_t token = range.first; token < range.end; ++token) {
        const tt_l1_ptr uint16_t* source_expert = reinterpret_cast<const tt_l1_ptr uint16_t*>(
            routing + routing_source_mappings + (token / tokens_per_source - range.first_source) * mapping_page_bytes);
        const tt_l1_ptr uint16_t* ids = token_ids + (token - range.first) * index_page_entries;
        for (uint32_t k_index = 0; k_index < top_k; ++k_index) {
            const uint32_t id = ids[k_index];
            const uint32_t expert = id < global_experts ? source_expert[id] : not_local;
            if (expert < local_experts) {
                area.expert[entry_count] = expert;
                area.token[entry_count] = token;
                area.score[entry_count] = token_scores[(token - range.first) * index_page_entries + k_index];
                area.k_index[entry_count] = k_index;
                ++entry_count;
            }
        }
    }
    *reinterpret_cast<tt_l1_ptr uint32_t*>(area.addr) = entry_count;
    asm volatile("" ::: "memory");  // the area's stores are issued before a NoC command reads it
}

// Replicated routing: the same entries as map_to_local_experts + collect_local_entries for the tokens of `range`, with
// each id's local expert counted from the device's own mapping row instead of mapping all global experts first. The
// local expert of a global expert is the number of earlier experts the own row maps to this device: counted in one pass
// over the own row up to the last local id, block_experts at a time; a block holding a local id is walked pair by pair
// and notes each local id's count as it passes it, any other block is only counted.
constexpr uint32_t block_experts = 32;
constexpr uint32_t block_words = block_experts / 2;
constexpr uint32_t mapping_blocks = expert_rows::div_up(global_experts, block_experts);

// this device's experts in one block of the own row (block_words u16 pairs)
FORCE_INLINE uint32_t count_own_block(const tt_l1_ptr uint32_t* words, uint32_t device_pair) {
    uint32_t count = 0;
#pragma GCC unroll 4
    for (uint32_t pair = 0; pair < block_words; pair += 4) {
        const uint32_t w0 = words[pair] ^ device_pair, w1 = words[pair + 1] ^ device_pair;
        const uint32_t w2 = words[pair + 2] ^ device_pair, w3 = words[pair + 3] ^ device_pair;
        count += ((w0 & 0xFFFFu) == 0) + ((w0 >> 16) == 0) + ((w1 & 0xFFFFu) == 0) + ((w1 >> 16) == 0) +
                 ((w2 & 0xFFFFu) == 0) + ((w2 >> 16) == 0) + ((w3 & 0xFFFFu) == 0) + ((w3 >> 16) == 0);
    }
    return count;
}

FORCE_INLINE void collect_entries_direct(
    uint32_t routing, const EntryArea& area, const TokenRange& range, uint32_t device_id) {
    const tt_l1_ptr uint16_t* own = reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_own_mapping);
    const tt_l1_ptr uint32_t* own_words = reinterpret_cast<const tt_l1_ptr uint32_t*>(routing + routing_own_mapping);
    const uint32_t device_pair = device_id | (device_id << 16);
    const tt_l1_ptr uint16_t* token_ids = reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_token_ids);
    const tt_l1_ptr uint16_t* token_scores =
        reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_token_scores);
    // the entries whose expert this device computes, with their global id in place of the local expert for now
    uint32_t entry_count = 0, last_id = 0;
    for (uint32_t token = range.first; token < range.end; ++token) {
        const uint32_t source = token / tokens_per_source;
        const tt_l1_ptr uint16_t* source_row =
            source_mapping_row(source) == device_id
                ? own
                : reinterpret_cast<const tt_l1_ptr uint16_t*>(
                      routing + routing_source_mappings + (source - range.first_source) * mapping_page_bytes);
        const tt_l1_ptr uint16_t* ids = token_ids + (token - range.first) * index_page_entries;
        for (uint32_t k_index = 0; k_index < top_k; ++k_index) {
            const uint32_t id = ids[k_index];
            if (id >= global_experts || own[id] != device_id || source_row[id] != device_id) {
                continue;
            }
            last_id = id > last_id ? id : last_id;
            area.expert[entry_count] = id;
            area.token[entry_count] = token;
            area.score[entry_count] = token_scores[(token - range.first) * index_page_entries + k_index];
            area.k_index[entry_count] = k_index;
            ++entry_count;
        }
    }
    // Each entry id's local expert (the own experts before it) in one pass over the own row up to the last id: the
    // wanted ids' ranks are written in place of their own-row entries (this RISC alone reads the row, and only here).
    if (entry_count) {
        uint32_t wanted[mapping_blocks];
        for (uint32_t block = 0; block < mapping_blocks; ++block) {
            wanted[block] = 0;
        }
        for (uint32_t entry = 0; entry < entry_count; ++entry) {
            const uint32_t id = area.expert[entry];
            wanted[id / block_experts] |= 1u << (id % block_experts);
        }
        tt_l1_ptr uint16_t* rank = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_own_mapping);
        uint32_t count = 0;
        const uint32_t last_block = last_id / block_experts;
        for (uint32_t block = 0; block <= last_block; ++block) {
            const uint32_t block_wanted = wanted[block];
            if (block_wanted == 0) {
                count += count_own_block(own_words + block * block_words, device_pair);  // no local id here
                continue;
            }
            // the last block only up to the last id: no count past it is needed
            const uint32_t first_pair = block * block_words;
            const uint32_t end_pair = block == last_block ? last_id / 2 + 1 : first_pair + block_words;
            for (uint32_t pair = first_pair; pair < end_pair; ++pair) {
                const uint32_t w = own_words[pair] ^ device_pair;
                const uint32_t low_own = (w & 0xFFFFu) == 0, high_own = (w >> 16) == 0;
                const uint32_t pair_wanted = (block_wanted >> ((pair - first_pair) * 2)) & 3u;
                if (pair_wanted & 1u) {
                    rank[2 * pair] = count;
                }
                if (pair_wanted & 2u) {
                    rank[2 * pair + 1] = count + low_own;
                }
                count += low_own + high_own;
            }
        }
    }
    // global id -> local expert; entries past local_experts are dropped as collect_local_entries drops them
    uint32_t kept = 0;
    for (uint32_t entry = 0; entry < entry_count; ++entry) {
        const uint32_t expert = own[area.expert[entry]];
        if (expert < local_experts) {
            area.expert[kept] = expert;
            area.token[kept] = area.token[entry];
            area.score[kept] = area.score[entry];
            area.k_index[kept] = area.k_index[entry];
            ++kept;
        }
    }
    *reinterpret_cast<tt_l1_ptr uint32_t*>(area.addr) = kept;
}

FORCE_INLINE void send_entries_to_root(
    const Noc& noc, const EntryArea& area, uint32_t area_bytes, uint32_t root_x, uint32_t root_y) {
    noc.async_write(
        CoreLocalMem<uint32_t>(area.addr),
        UnicastEndpoint{},
        area_bytes,
        {},
        {.noc_x = root_x, .noc_y = root_y, .addr = area.addr});
    noc.async_write_barrier();
    Semaphore<>(sem_entries).up(noc, root_x, root_y, 1);
    noc.async_atomic_barrier();
}

// The root's view of the routing scratch: per local expert its routed rows (count, then fill cursor) and first row,
// the local experts with rows ascending, the routed rows' tokens and the job table.
struct RoutingTable {
    uint16_t* expert_rows;  // in this RISC's local memory when they fit (root_counters_local), else in cb_routing
    uint16_t* expert_first_row;
    tt_l1_ptr uint16_t* active_experts;
    tt_l1_ptr uint16_t* row_tokens;
    tt_l1_ptr uint16_t* row_k;
    tt_l1_ptr JobRecord* jobs;
    uint32_t active = 0;  // local experts with rows
    uint32_t routed_rows = 0;
};

// The root's per-expert row counts and first rows, read and written once or twice per routed entry below: in this
// RISC's local memory (.bss, no L1 access latency) unless they would not fit next to its stack.
constexpr bool root_counters_local = local_experts <= 256;
uint16_t local_expert_rows[root_counters_local ? local_experts : 1];
uint16_t local_expert_first_rows[root_counters_local ? local_experts : 1];

// Rows per local expert over every core's entries, at most `tokens` each (its e_t page).
FORCE_INLINE void count_expert_rows(
    RoutingTable& table, uint32_t routing, uint32_t program_cores, uint32_t area_bytes, uint32_t capacity) {
    uint16_t* expert_rows = table.expert_rows;
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        expert_rows[expert] = 0;
    }
    for (uint32_t core = 0; core < program_cores; ++core) {
        const EntryArea area = entry_area(routing, core, area_bytes, capacity);
        const uint32_t entry_count = area.count();
        for (uint32_t entry = 0; entry < entry_count; ++entry) {
            const uint32_t expert = area.expert[entry];
            const uint32_t rows = expert_rows[expert];
            if (rows < tokens) {
                expert_rows[expert] = rows + 1;
            }
        }
    }
}

// The local experts with rows ascending and their first rows; each expert's count becomes its fill cursor.
FORCE_INLINE void lay_out_experts(RoutingTable& table) {
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        if (table.expert_rows[expert]) {
            table.active_experts[table.active++] = expert;
            table.expert_first_row[expert] = table.routed_rows;
            table.routed_rows += table.expert_rows[expert];
            table.expert_rows[expert] = 0;
        }
    }
}

// Walks the areas in core (= token) order into each expert's rows and the table's token-ordered entries. Entries past
// an expert's `tokens` rows are dropped, as in count_expert_rows.
FORCE_INLINE void fill_rows_and_entries(
    RoutingTable& table, uint32_t routing, uint32_t program_cores, uint32_t area_bytes, uint32_t capacity) {
    tt_l1_ptr uint16_t* entry_experts =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_experts);
    tt_l1_ptr uint16_t* entry_tokens =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_tokens);
    tt_l1_ptr uint16_t* entry_scores =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_scores);
    tt_l1_ptr uint16_t* entry_k = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_k);
    uint16_t* expert_rows = table.expert_rows;
    const uint16_t* expert_first_row = table.expert_first_row;
    uint32_t table_entry = 0;
    for (uint32_t core = 0; core < program_cores; ++core) {
        const EntryArea area = entry_area(routing, core, area_bytes, capacity);
        const uint32_t entry_count = area.count();
        for (uint32_t entry = 0; entry < entry_count; ++entry) {
            const uint32_t expert = area.expert[entry];
            const uint32_t rows = expert_rows[expert];
            if (rows == tokens) {
                continue;
            }
            const uint32_t token = area.token[entry], k_index = area.k_index[entry];
            const uint32_t row = expert_first_row[expert] + rows;
            expert_rows[expert] = rows + 1;
            table.row_tokens[row] = token;
            table.row_k[row] = k_index;
            entry_experts[table_entry] = expert;
            entry_tokens[table_entry] = token;
            entry_scores[table_entry] = area.score[entry];
            entry_k[table_entry] = k_index;
            ++table_entry;
        }
    }
}

// One row tile per job: every expert's rows in jobs of at most job_rows, in expert order. Returns the job count.
FORCE_INLINE uint32_t list_jobs_in_expert_order(const RoutingTable& table) {
    uint32_t count = 0;
    for (uint32_t active_slot = 0; active_slot < table.active; ++active_slot) {
        const uint32_t expert = table.active_experts[active_slot];
        for (uint32_t first = 0; first < table.expert_rows[expert]; first += job_rows) {
            JobRecord& job = table.jobs[count];
            job.expert = expert;
            job.first_row = table.expert_first_row[expert] + first;
            job.rows = table.expert_rows[expert] - first < job_rows ? table.expert_rows[expert] - first : job_rows;
            ++count;
        }
    }
    return count;
}

// A job's group, kept in the (already consumed) entry areas until the jobs are listed group by group.
struct Deal {
    uint16_t first_row;
    uint16_t expert;
    uint16_t rows;
    uint16_t group;
};

// Deals each job to the group with the earliest predicted finish, then the least matmul work, then the lowest index; at
// most ctl_words - 1 jobs per group (cb_ctl's list).
struct JobDealer {
    tt_l1_ptr Deal* deals;
    uint32_t finish[expert_groups], work[expert_groups], group_job_counts[expert_groups];

    explicit JobDealer(tt_l1_ptr Deal* deals) : deals(deals) {
#pragma GCC unroll 32
        for (uint32_t group = 0; group < expert_groups; ++group) {
            finish[group] = 0;
            work[group] = 0;
            group_job_counts[group] = 0;
        }
    }

    void deal(uint32_t job, uint32_t expert, uint32_t first_row, uint32_t rows) {
        const uint32_t job_row_tiles = expert_rows::row_tiles_of(rows);
        const uint32_t job_work = job_row_tiles > 1 ? job_row_tiles * deal_row_tile : deal_single;
        uint32_t best_group = expert_groups, best_finish = 0xFFFFFFFF, best_work = 0xFFFFFFFF;
#pragma GCC unroll 32
        for (uint32_t group = 0; group < expert_groups; ++group) {
            const uint32_t group_finish = finish[group], group_work = work[group];
            if (group_job_counts[group] + 1 < ctl_words &&
                (group_finish < best_finish || (group_finish == best_finish && group_work < best_work))) {
                best_group = group;
                best_finish = group_finish;
                best_work = group_work;
            }
        }
        ASSERT(best_group < expert_groups);  // expert_groups (ctl_words - 1) >= the most jobs of a call (host)
        finish[best_group] += job_work > deal_stream ? job_work : deal_stream;
        work[best_group] += job_work;
        ++group_job_counts[best_group];
        Deal& dealt = deals[job];
        dealt.first_row = first_row;
        dealt.expert = expert;
        dealt.rows = rows;
        dealt.group = best_group;
    }
};

// Weight-stationary: deals every expert's full jobs, then the partial jobs by row tiles descending, and lists the jobs
// group by group in expert order (group g's from group_first_job[g]). Returns the job count.
FORCE_INLINE uint32_t deal_jobs(const RoutingTable& table, uint32_t routing, tt_l1_ptr uint16_t* group_first_job) {
    static_assert(
        expert_groups <= 32, "expert_groups <= 32: the dealer's group loops are unrolled, its state on the stack");
    constexpr uint32_t list_end = 0xFFFF;
    // until the jobs are written: bucket lists of the experts with a partial job, that job's index
    tt_l1_ptr uint16_t* bucket_next = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_jobs);
    tt_l1_ptr uint16_t* partial_job = bucket_next + table.active;
    tt_l1_ptr Deal* deals = reinterpret_cast<tt_l1_ptr Deal*>(routing + routing_entry_areas);
    uint32_t bucket_head[row_tiles + 1];
    for (uint32_t bucket = 0; bucket <= row_tiles; ++bucket) {
        bucket_head[bucket] = list_end;
    }
    JobDealer dealer(deals);
    uint32_t count = 0;
    for (uint32_t active_slot = 0; active_slot < table.active; ++active_slot) {
        const uint32_t expert = table.active_experts[active_slot], rows = table.expert_rows[expert];
        const uint32_t first = table.expert_first_row[expert];
        const uint32_t full = rows / job_rows, remainder = rows - full * job_rows;
        for (uint32_t full_job = 0; full_job < full; ++full_job) {
            dealer.deal(count++, expert, first + full_job * job_rows, job_rows);
        }
        if (remainder) {
            const uint32_t tiles = expert_rows::row_tiles_of(remainder);
            bucket_next[active_slot] = bucket_head[tiles];
            bucket_head[tiles] = active_slot;
            partial_job[active_slot] = count++;
        }
    }
    for (uint32_t tiles = row_tiles; tiles >= 1; --tiles) {
        for (uint32_t active_slot = bucket_head[tiles]; active_slot != list_end;
             active_slot = bucket_next[active_slot]) {
            const uint32_t expert = table.active_experts[active_slot], rows = table.expert_rows[expert];
            const uint32_t remainder = rows % job_rows;
            dealer.deal(partial_job[active_slot], expert, table.expert_first_row[expert] + rows - remainder, remainder);
        }
    }
    group_first_job[0] = 0;
    for (uint32_t group = 0; group < expert_groups; ++group) {
        group_first_job[group + 1] = group_first_job[group] + dealer.group_job_counts[group];
        dealer.group_job_counts[group] = group_first_job[group];  // write cursor
    }
    for (uint32_t job = 0; job < count; ++job) {
        const Deal dealt = deals[job];
        JobRecord& record = table.jobs[dealer.group_job_counts[dealt.group]++];
        record.expert = dealt.expert;
        record.first_row = dealt.first_row;
        record.rows = dealt.rows;
    }
    return count;
}

// The ctl block (job count, active experts, routed rows) and the table head for the placement program: routed rows,
// per-expert counts and first rows.
FORCE_INLINE void write_table_head(
    const RoutingTable& table, uint32_t routing, volatile tt_l1_ptr expert_rows::CtlHeader* ctl, uint32_t table_jobs) {
    ctl->table_jobs = table_jobs;
    ctl->active_experts = table.active;
    ctl->routed_rows = table.routed_rows;
    *reinterpret_cast<tt_l1_ptr uint32_t*>(routing + routing_table) = table.routed_rows;
    tt_l1_ptr uint16_t* head_expert_rows =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_counts);
    tt_l1_ptr uint16_t* head_expert_first_row =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.first_rows);
    uint32_t first_row = 0;
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        head_expert_rows[expert] = table.expert_rows[expert];
        head_expert_first_row[expert] = first_row;
        first_row += table.expert_rows[expert];
    }
    asm volatile("" ::: "memory");  // the table's stores are issued before NoC commands send it
}

// Every other core of the program: the table is ready.
FORCE_INLINE void signal_table_ready(const Noc& noc, const CommonArgs& common, uint32_t root_x, uint32_t root_y) {
    Semaphore<> table_ready(sem_table);
    for (uint32_t word = 0; word < mask_words; ++word) {
        uint32_t bits = get_common_arg_val<uint32_t>(common.all_cores_mask_arg + word);
        while (bits) {
            const uint32_t bit = __builtin_ctz(bits);
            bits &= bits - 1;
            const uint32_t core = word * 32 + bit;
            const uint32_t x = get_common_arg_val<uint32_t>(common.virtual_x_arg + core / grid_h);
            const uint32_t y = get_common_arg_val<uint32_t>(common.virtual_y_arg + core % grid_h);
            if (x != root_x || y != root_y) {
                table_ready.up(noc, x, y, 1);
            }
        }
    }
    noc.async_atomic_barrier();
}

FORCE_INLINE RoutingTable routing_table_view(uint32_t routing) {
    return RoutingTable{
        .expert_rows =
            root_counters_local ? local_expert_rows : reinterpret_cast<uint16_t*>(routing + routing_expert_rows),
        .expert_first_row = root_counters_local ? local_expert_first_rows
                                                : reinterpret_cast<uint16_t*>(routing + routing_expert_first_rows),
        .active_experts = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_active_experts),
        .row_tokens = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_tokens),
        .row_k = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_k),
        .jobs = reinterpret_cast<tt_l1_ptr JobRecord*>(routing + routing_jobs)};
}

// The routing table from the entry areas of `areas` cores (in core = token order): rows, entries, jobs, the ctl block
// and the table head. Returns the job count.
FORCE_INLINE uint32_t
assemble_routing_table(RoutingTable& table, uint32_t routing, uint32_t areas, uint32_t area_bytes, uint32_t capacity) {
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr expert_rows::CtlHeader*>(routing + routing_ctl);
    tt_l1_ptr uint16_t* group_first_job =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_ctl + expert_rows::ctl_header_bytes);
    count_expert_rows(table, routing, areas, area_bytes, capacity);
    lay_out_experts(table);
    fill_rows_and_entries(table, routing, areas, area_bytes, capacity);
    uint32_t table_jobs;
    if constexpr (weight_stationary) {
        table_jobs = deal_jobs(table, routing, group_first_job);
    } else {
        table_jobs = list_jobs_in_expert_order(table);
    }
    write_table_head(table, routing, ctl, table_jobs);
    return table_jobs;
}

// The root core: the routing table from every core's entries, the ready signal, and the table block to DRAM. Returns
// the job count.
template <typename TableAccessor>
FORCE_INLINE uint32_t build_routing_table(
    const Noc& noc,
    const TableAccessor& table_dram,
    uint32_t routing,
    uint32_t program_cores,
    uint32_t area_bytes,
    uint32_t capacity,
    const CommonArgs& common,
    uint32_t root_x,
    uint32_t root_y,
    uint32_t entries_ready) {
    RoutingTable table = routing_table_view(routing);
    Semaphore<>(sem_entries).wait_min(entries_ready);
    invalidate_l1_cache();
    const uint32_t table_jobs = assemble_routing_table(table, routing, program_cores, area_bytes, capacity);
    signal_table_ready(noc, common, root_x, root_y);
    // drained before this kernel ends
    noc.async_write(CoreLocalMem<uint32_t>(routing + routing_table), table_dram, table_block.bytes, {}, {.page_id = 0});
    return table_jobs;
}

// Replicated routing: the active experts ascending from the one entry area's entries instead of a pass over every local
// expert (lay_out_experts' result: same experts, order, first rows and fill cursors).
FORCE_INLINE void lay_out_entry_experts(RoutingTable& table, const EntryArea& area) {
    constexpr uint32_t seen_words = expert_rows::div_up(local_experts, 32);
    uint32_t seen[seen_words];
    for (uint32_t word = 0; word < seen_words; ++word) {
        seen[word] = 0;
    }
    uint16_t active[tokens * top_k < local_experts ? tokens * top_k : local_experts];
    uint32_t count = 0;
    const uint32_t entry_count = area.count();
    for (uint32_t entry = 0; entry < entry_count; ++entry) {
        const uint32_t expert = area.expert[entry];
        if (seen[expert / 32] & (1u << (expert % 32))) {
            continue;
        }
        seen[expert / 32] |= 1u << (expert % 32);
        uint32_t slot = count++;
        for (; slot > 0 && active[slot - 1] > expert; --slot) {
            active[slot] = active[slot - 1];
        }
        active[slot] = expert;
    }
    for (uint32_t slot = 0; slot < count; ++slot) {
        const uint32_t expert = active[slot];
        table.active_experts[table.active++] = expert;
        table.expert_first_row[expert] = table.routed_rows;
        table.routed_rows += table.expert_rows[expert];
        table.expert_rows[expert] = 0;
    }
}

// Replicated routing: this core's own copy of the table from its one entry area (all tokens); the root core also writes
// the table head and block to DRAM, which only the placement program reads. Returns the job count.
template <typename TableAccessor>
FORCE_INLINE uint32_t build_replicated_routing_table(
    const Noc& noc, const TableAccessor& table_dram, uint32_t routing, const EntryArea& area, uint32_t area_bytes,
    uint32_t capacity, bool root) {
    RoutingTable table = routing_table_view(routing);
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr expert_rows::CtlHeader*>(routing + routing_ctl);
    count_expert_rows(table, routing, 1, area_bytes, capacity);
    lay_out_entry_experts(table, area);
    fill_rows_and_entries(table, routing, 1, area_bytes, capacity);
    const uint32_t table_jobs = list_jobs_in_expert_order(table);
    if (root) {
        write_table_head(table, routing, ctl, table_jobs);
    } else {
        ctl->table_jobs = table_jobs;
        ctl->active_experts = table.active;
        ctl->routed_rows = table.routed_rows;
    }
    if (root) {
        // drained before this kernel ends
        noc.async_write(
            CoreLocalMem<uint32_t>(routing + routing_table), table_dram, table_block.bytes, {}, {.page_id = 0});
    }
    return table_jobs;
}

// Every other core: the ctl block, the jobs and the routed rows' tokens from the root. Returns the job count.
FORCE_INLINE uint32_t
read_routing_table(const Noc& noc, uint32_t routing, uint32_t root_x, uint32_t root_y, uint32_t table_ready) {
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr expert_rows::CtlHeader*>(routing + routing_ctl);
    Semaphore<>(sem_table).wait_min(table_ready);
    noc.async_read(
        UnicastEndpoint{},
        CoreLocalMem<uint32_t>(routing + routing_ctl),
        ctl_bytes,
        {.noc_x = root_x, .noc_y = root_y, .addr = routing + routing_ctl},
        {});
    noc.async_read_barrier();
    const uint32_t table_jobs = ctl->table_jobs;
    const uint32_t routed_rows = ctl->routed_rows;
    if (table_jobs) {
        noc.async_read(
            UnicastEndpoint{},
            CoreLocalMem<uint32_t>(routing + routing_jobs),
            expert_rows::align_up(table_jobs * expert_rows::job_record_bytes, l1_alignment),
            {.noc_x = root_x, .noc_y = root_y, .addr = routing + routing_jobs},
            {});
        noc.async_read(
            UnicastEndpoint{},
            CoreLocalMem<uint32_t>(routing + routing_table + table_block.row_tokens),
            expert_rows::align_up(routed_rows * expert_rows::u16_bytes, l1_alignment),
            {.noc_x = root_x, .noc_y = root_y, .addr = routing + routing_table + table_block.row_tokens},
            {});
        noc.async_read_barrier();
    }
    return table_jobs;
}

// ---- the parallel routing table (prefill) ----
// Every core counts its entries per local expert and sends the counts of each chunk of chunk_experts experts to the
// chunk's owner, the chunk's index-th core of the program's core mask. An owner scans its chunk over the cores in core
// (= token) order and returns to each core its exclusive prefix and the chunk's totals. Every core then knows where
// each of its entries lands in the table: it writes them at their places in its own copy of the table block, sends
// those runs to the root and lists (deals) the jobs itself. The root waits for every core's runs, writes the head,
// signals the table ready and writes the block to DRAM; the other cores read the routed rows' tokens back. The table
// equals the root path's: rows in core order, then entry order, per expert. Entries past an expert's `tokens` rows
// (only with repeated expert ids) take the root path after the scan.
constexpr uint32_t chunk_experts = 8;  // 16 B of u16 counts
constexpr uint32_t owners = local_experts / chunk_experts;
// an owner's inbox slot per core: counts (then prefix), totals, the sender's x and y
constexpr uint32_t inbox_slot_bytes = 48;
constexpr uint32_t message_bytes = 32;  // sent: counts, x / y; returned: prefix, totals
// the jobs scratch (tokens * top_k job records) holds the inbox until the jobs are listed
constexpr uint32_t jobs_scratch_bytes = tokens * top_k * expert_rows::job_record_bytes;
constexpr uint32_t parallel_routing_min_entries = 1024;
// the core's counts and the owners' replies take routing_expert_rows and routing_expert_first_rows, adjacent
constexpr bool parallel_routing_capable =
    local_experts % chunk_experts == 0 && root_counters_local &&
    routing_expert_first_rows == routing_expert_rows + local_experts * expert_rows::u16_bytes &&
    tokens * top_k >= parallel_routing_min_entries && owners >= 1;

FORCE_INLINE uint32_t pack_xy(uint32_t x, uint32_t y) { return (x << 16) | y; }

struct Owners {
    uint32_t xy[owners > 0 ? owners : 1];
    uint32_t mine = owners;  // the chunk this core owns; owners when none
    bool root_owns = false;
};

// The first `owners` cores of the core mask. False when the program has fewer cores.
FORCE_INLINE bool find_owners(Owners& found, const CommonArgs& common, uint32_t my_xy, uint32_t root_xy) {
    uint32_t count = 0;
    for (uint32_t word = 0; word < mask_words && count < owners; ++word) {
        uint32_t bits = get_common_arg_val<uint32_t>(common.all_cores_mask_arg + word);
        while (bits && count < owners) {
            const uint32_t bit = __builtin_ctz(bits);
            bits &= bits - 1;
            const uint32_t core = word * 32 + bit;
            const uint32_t xy = pack_xy(
                get_common_arg_val<uint32_t>(common.virtual_x_arg + core / grid_h),
                get_common_arg_val<uint32_t>(common.virtual_y_arg + core % grid_h));
            found.xy[count] = xy;
            if (xy == my_xy) {
                found.mine = count;
            }
            if (xy == root_xy) {
                found.root_owns = true;
            }
            ++count;
        }
    }
    return count == owners;
}

FORCE_INLINE uint32_t xy_x(uint32_t xy) { return xy >> 16; }
FORCE_INLINE uint32_t xy_y(uint32_t xy) { return xy & 0xFFFF; }

// This core's entries per local expert (local_expert_rows) to every owner: chunk j's counts and this core's x / y to
// owner j's inbox slot core_index.
FORCE_INLINE void send_counts(
    const Noc& noc, const Owners& found, uint32_t routing, const EntryArea& area, uint32_t core_index, uint32_t my_xy) {
    uint16_t* counts = local_expert_rows;
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        counts[expert] = 0;
    }
    const uint32_t entry_count = area.count();
    for (uint32_t entry = 0; entry < entry_count; ++entry) {
        ++counts[area.expert[entry]];
    }
    tt_l1_ptr uint32_t* staging = reinterpret_cast<tt_l1_ptr uint32_t*>(routing + routing_expert_rows);
    for (uint32_t chunk = 0; chunk < owners; ++chunk) {
        tt_l1_ptr uint32_t* message = staging + chunk * (message_bytes / sizeof(uint32_t));
        const uint16_t* chunk_counts = counts + chunk * chunk_experts;
#pragma GCC unroll 4
        for (uint32_t word = 0; word < chunk_experts / 2; ++word) {
            message[word] = uint32_t(chunk_counts[2 * word]) | (uint32_t(chunk_counts[2 * word + 1]) << 16);
        }
        message[4] = my_xy;
    }
    asm volatile("" ::: "memory");
    for (uint32_t chunk = 0; chunk < owners; ++chunk) {
        noc.async_write(
            CoreLocalMem<uint32_t>(routing + routing_expert_rows + chunk * message_bytes),
            UnicastEndpoint{},
            message_bytes,
            {},
            {.noc_x = xy_x(found.xy[chunk]),
             .noc_y = xy_y(found.xy[chunk]),
             .addr = routing + routing_jobs + core_index * inbox_slot_bytes});
    }
    noc.async_write_barrier();
    for (uint32_t chunk = 0; chunk < owners; ++chunk) {
        Semaphore<>(sem_entries).up(noc, xy_x(found.xy[chunk]), xy_y(found.xy[chunk]), 1);
    }
    noc.async_atomic_barrier();
}

// An owner: its chunk's exclusive prefix over the cores in core order and the chunk's totals (saturated at 0xFFFF),
// back to every core's routing_expert_rows + chunk * message_bytes.
FORCE_INLINE void scan_chunk(const Noc& noc, uint32_t routing, uint32_t chunk, uint32_t program_cores) {
    Semaphore<>(sem_entries).wait_min(program_cores);
    invalidate_l1_cache();
    const uint32_t inbox = routing + routing_jobs;
    uint32_t running[chunk_experts];
#pragma GCC unroll 8
    for (uint32_t expert = 0; expert < chunk_experts; ++expert) {
        running[expert] = 0;
    }
    for (uint32_t core = 0; core < program_cores; ++core) {
        tt_l1_ptr uint16_t* slot = reinterpret_cast<tt_l1_ptr uint16_t*>(inbox + core * inbox_slot_bytes);
        tt_l1_ptr uint32_t* words = reinterpret_cast<tt_l1_ptr uint32_t*>(slot);
        words[8] = words[4];  // x / y out of the totals' way
#pragma GCC unroll 8
        for (uint32_t expert = 0; expert < chunk_experts; ++expert) {
            const uint32_t count = slot[expert];
            slot[expert] = running[expert] < 0xFFFF ? running[expert] : 0xFFFF;
            running[expert] += count;
        }
    }
    uint32_t totals[chunk_experts / 2];
#pragma GCC unroll 4
    for (uint32_t word = 0; word < chunk_experts / 2; ++word) {
        const uint32_t low = running[2 * word] < 0xFFFF ? running[2 * word] : 0xFFFF;
        const uint32_t high = running[2 * word + 1] < 0xFFFF ? running[2 * word + 1] : 0xFFFF;
        totals[word] = low | (high << 16);
    }
    for (uint32_t core = 0; core < program_cores; ++core) {
        tt_l1_ptr uint32_t* words = reinterpret_cast<tt_l1_ptr uint32_t*>(inbox + core * inbox_slot_bytes);
#pragma GCC unroll 4
        for (uint32_t word = 0; word < chunk_experts / 2; ++word) {
            words[4 + word] = totals[word];
        }
    }
    asm volatile("" ::: "memory");
    for (uint32_t core = 0; core < program_cores; ++core) {
        const uint32_t xy = reinterpret_cast<tt_l1_ptr uint32_t*>(inbox + core * inbox_slot_bytes)[8];
        noc.async_write(
            CoreLocalMem<uint32_t>(inbox + core * inbox_slot_bytes),
            UnicastEndpoint{},
            message_bytes,
            {},
            {.noc_x = xy_x(xy), .noc_y = xy_y(xy), .addr = routing + routing_expert_rows + chunk * message_bytes});
    }
    noc.async_write_barrier();
    for (uint32_t core = 0; core < program_cores; ++core) {
        const uint32_t xy = reinterpret_cast<tt_l1_ptr uint32_t*>(inbox + core * inbox_slot_bytes)[8];
        Semaphore<>(sem_table).up(noc, xy_x(xy), xy_y(xy), 1);
    }
    noc.async_atomic_barrier();
}

// The owners' replies: per chunk the prefix (u16 x chunk_experts), then the totals.
FORCE_INLINE tt_l1_ptr uint16_t* reply_prefix(uint32_t routing, uint32_t expert) {
    return reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_expert_rows) +
           (expert / chunk_experts) * (message_bytes / expert_rows::u16_bytes) + expert % chunk_experts;
}
FORCE_INLINE uint32_t reply_total(uint32_t routing, uint32_t expert) {
    return reply_prefix(routing, expert)[chunk_experts];
}

// Whether an expert has more than `tokens` routed entries (the root path drops the excess).
FORCE_INLINE bool any_expert_over(uint32_t routing) {
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        if (reply_total(routing, expert) > tokens) {
            return true;
        }
    }
    return false;
}

// Every core: the table head (counts, first rows) in its own table block, the active experts and the routed rows.
FORCE_INLINE void lay_out_from_totals(RoutingTable& table, uint32_t routing) {
    uint32_t row = 0;
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        const uint32_t rows = reply_total(routing, expert);
        table.expert_rows[expert] = rows;
        table.expert_first_row[expert] = row;
        if (rows) {
            table.active_experts[table.active++] = expert;
        }
        row += rows;
    }
    table.routed_rows = row;
}

// This core's entries at their places in its own table block; non-root cores send them to the root's.
FORCE_INLINE void place_own_entries(
    const Noc& noc,
    const RoutingTable& table,
    uint32_t routing,
    const EntryArea& area,
    bool root,
    uint32_t root_x,
    uint32_t root_y) {
    tt_l1_ptr uint16_t* entry_experts =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_experts);
    tt_l1_ptr uint16_t* entry_tokens =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_tokens);
    tt_l1_ptr uint16_t* entry_scores =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_scores);
    tt_l1_ptr uint16_t* entry_k = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.entry_k);
    // the entries of the cores before this one
    uint32_t first_entry = 0;
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        first_entry += *reply_prefix(routing, expert);
    }
    const uint32_t entry_count = area.count();
    for (uint32_t entry = 0; entry < entry_count; ++entry) {
        const uint32_t expert = area.expert[entry];
        tt_l1_ptr uint16_t* cursor = reply_prefix(routing, expert);
        const uint32_t before = *cursor;
        *cursor = before + 1;
        const uint32_t row = table.expert_first_row[expert] + before;
        const uint32_t token = area.token[entry], k_index = area.k_index[entry];
        table.row_tokens[row] = token;
        table.row_k[row] = k_index;
        entry_experts[first_entry + entry] = expert;
        entry_tokens[first_entry + entry] = token;
        entry_scores[first_entry + entry] = area.score[entry];
        entry_k[first_entry + entry] = k_index;
    }
    if (root) {
        return;
    }
    asm volatile("" ::: "memory");  // the places' stores are issued before NoC commands send them
    // each run at the same address on the root: source and destination share their alignment
    auto send = [&](uint32_t addr, uint32_t bytes) {
        noc.async_write(
            CoreLocalMem<uint32_t>(addr),
            UnicastEndpoint{},
            bytes,
            {},
            {.noc_x = root_x, .noc_y = root_y, .addr = addr});
    };
    const uint16_t* counts = local_expert_rows;
    for (uint32_t expert = 0; expert < local_experts; ++expert) {
        const uint32_t rows = counts[expert];
        if (rows) {
            const uint32_t first = table.expert_first_row[expert] + *reply_prefix(routing, expert) - rows;
            send(reinterpret_cast<uint32_t>(table.row_tokens + first), rows * expert_rows::u16_bytes);
            send(reinterpret_cast<uint32_t>(table.row_k + first), rows * expert_rows::u16_bytes);
        }
    }
    if (entry_count) {
        const uint32_t bytes = entry_count * expert_rows::u16_bytes;
        send(reinterpret_cast<uint32_t>(entry_experts + first_entry), bytes);
        send(reinterpret_cast<uint32_t>(entry_tokens + first_entry), bytes);
        send(reinterpret_cast<uint32_t>(entry_scores + first_entry), bytes);
        send(reinterpret_cast<uint32_t>(entry_k + first_entry), bytes);
    }
    noc.async_write_barrier();
    Semaphore<>(sem_entries).up(noc, root_x, root_y, 1);
    noc.async_atomic_barrier();
}

// The parallel routing table on every core. Returns the job count.
template <typename TableAccessor>
FORCE_INLINE uint32_t parallel_routing_table(
    const Noc& noc,
    const TableAccessor& table_dram,
    const Owners& found,
    uint32_t routing,
    const EntryArea& area,
    uint32_t core_index,
    uint32_t program_cores,
    uint32_t area_bytes,
    uint32_t capacity,
    const CommonArgs& common,
    uint32_t my_xy,
    uint32_t root_x,
    uint32_t root_y) {
    const bool root = core_index == 0;
    send_counts(noc, found, routing, area, core_index, my_xy);
    if (found.mine < owners) {
        scan_chunk(noc, routing, found.mine, program_cores);
    }
    Semaphore<>(sem_table).wait_min(owners);
    invalidate_l1_cache();
    // the root's sem_entries: its chunk's counts when it owns one, then every other core's entries
    const uint32_t entries_ready = (found.root_owns ? program_cores : 0) + program_cores - 1;
    if (any_expert_over(routing)) {
        if (!root) {
            send_entries_to_root(noc, area, area_bytes, root_x, root_y);
            return read_routing_table(noc, routing, root_x, root_y, owners + 1);
        }
        return build_routing_table(
            noc, table_dram, routing, program_cores, area_bytes, capacity, common, root_x, root_y, entries_ready);
    }
    RoutingTable table{
        .expert_rows = reinterpret_cast<uint16_t*>(routing + routing_table + table_block.row_counts),
        .expert_first_row = reinterpret_cast<uint16_t*>(routing + routing_table + table_block.first_rows),
        .active_experts = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_active_experts),
        .row_tokens = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_tokens),
        .row_k = reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_table + table_block.row_k),
        .jobs = reinterpret_cast<tt_l1_ptr JobRecord*>(routing + routing_jobs)};
    lay_out_from_totals(table, routing);
    place_own_entries(noc, table, routing, area, root, root_x, root_y);
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr expert_rows::CtlHeader*>(routing + routing_ctl);
    tt_l1_ptr uint16_t* group_first_job =
        reinterpret_cast<tt_l1_ptr uint16_t*>(routing + routing_ctl + expert_rows::ctl_header_bytes);
    uint32_t table_jobs;
    if constexpr (weight_stationary) {
        table_jobs = deal_jobs(table, routing, group_first_job);
    } else {
        table_jobs = list_jobs_in_expert_order(table);
    }
    if (!root) {
        ctl->table_jobs = table_jobs;
        ctl->active_experts = table.active;
        ctl->routed_rows = table.routed_rows;
        Semaphore<>(sem_table).wait_min(owners + 1);
        if (table.routed_rows) {
            noc.async_read(
                UnicastEndpoint{},
                CoreLocalMem<uint32_t>(routing + routing_table + table_block.row_tokens),
                expert_rows::align_up(table.routed_rows * expert_rows::u16_bytes, l1_alignment),
                {.noc_x = root_x, .noc_y = root_y, .addr = routing + routing_table + table_block.row_tokens},
                {});
            noc.async_read_barrier();
        }
        return table_jobs;
    }
    Semaphore<>(sem_entries).wait_min(entries_ready);
    invalidate_l1_cache();
    write_table_head(table, routing, ctl, table_jobs);
    signal_table_ready(noc, common, root_x, root_y);
    noc.async_write(CoreLocalMem<uint32_t>(routing + routing_table), table_dram, table_block.bytes, {}, {.page_id = 0});
    return table_jobs;
}

using GroupJobs = expert_rows::GroupJobs<weight_stationary, expert_groups, const tt_l1_ptr JobRecord*>;

FORCE_INLINE GroupJobs group_jobs(uint32_t routing, uint32_t group, uint32_t table_jobs) {
    return expert_rows::group_jobs<weight_stationary, expert_groups>(
        reinterpret_cast<const tt_l1_ptr JobRecord*>(routing + routing_jobs),
        reinterpret_cast<const tt_l1_ptr uint16_t*>(routing + routing_ctl + expert_rows::ctl_header_bytes),
        group,
        table_jobs);
}

// The compute's ctl tile: this group's job count and (weight_stationary) the row tiles of each of its jobs.
FORCE_INLINE void publish_group_jobs(CircularBuffer& cb_ctl, const GroupJobs& jobs) {
    cb_ctl.reserve_back(1);
    volatile tt_l1_ptr uint32_t* group_ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_ctl.get_write_ptr());
    group_ctl[0] = jobs.count;
    if constexpr (weight_stationary) {
        ASSERT(jobs.count < ctl_words);  // the deal keeps every group within its ctl list
        for (uint32_t job = 0; job < jobs.count; ++job) {
            group_ctl[1 + job] = expert_rows::row_tiles_of(jobs.rows(job));
        }
    }
    cb_ctl.push_back(1);
}

// This core's W0/W1 column groups and W2 output groups (runtime args); the last of each may be half wide.
struct CoreGroups {
    uint32_t w0_w1_first_tile;  // of this core's groups in the (layer, expert) stream
    uint32_t column_groups;
    uint32_t first_output_group;
    uint32_t output_groups;
    bool half_column;  // the last column group is a half block-column
    bool half_output;  // the last output group is two tiles wide
    FORCE_INLINE GroupRun columns() const { return {column_groups, half_column}; }
    FORCE_INLINE GroupRun outputs() const { return {output_groups, half_output}; }
};

enum class Projection : bool { GateUp = false, Down = true };

// K rows of chunk `chunk` of `chunks` chunks of chunk_rows of the k_rows rows (the bias row ends the last)
FORCE_INLINE uint32_t chunk_k_rows(uint32_t chunk, uint32_t chunk_rows, uint32_t chunks, uint32_t k_rows) {
    return (chunk + 1 < chunks ? chunk_rows : k_rows - chunk * chunk_rows) + (chunk + 1 == chunks ? bias_rows : 0);
}

FORCE_INLINE uint32_t unit_padding(uint32_t blocks) { return expert_rows::unit_padding(blocks, unit_blocks); }

// CB blocks of a one-row-tile pass before its padding
inline uint32_t single_pass_blocks(const CoreGroups& groups, Projection projection) {
    return projection == Projection::Down
               ? expert_rows::down_pass_blocks(groups.outputs(), intermediate_tiles, bias_rows, block_tiles)
               : expert_rows::gate_up_pass_blocks(
                     groups.columns(), hidden_tiles, single_chunk_tiles, bias_rows, block_tiles);
}

// Pass pass_index of the stream: gate/up(0), gate/up(1), down(0), gate/up(2), down(1), ..., down(jobs - 1)
struct Pass {
    uint32_t job;
    Projection projection;
};

inline Pass pass_at(uint32_t pass_index, uint32_t passes, uint32_t job_count) {
    if (pass_index == 0) {
        return {0, Projection::GateUp};
    }
    if (pass_index == passes - 1) {
        return {job_count - 1, Projection::Down};
    }
    const uint32_t job = (pass_index + 1) >> 1;
    return (pass_index & 1) ? Pass{job, Projection::GateUp} : Pass{job - 1, Projection::Down};
}

// CB blocks of the whole stream: held passes of whole units, one-row-tile passes padded to whole units when held
// units exist.
FORCE_INLINE uint32_t stream_blocks(const GroupJobs& jobs, const CoreGroups& groups, uint32_t passes) {
    uint32_t total = 0;
    for (uint32_t pass_index = 0; pass_index < passes; ++pass_index) {
        const Pass pass = pass_at(pass_index, passes, jobs.count);
        if (jobs.held(pass.job)) {
            total += (pass.projection == Projection::Down ? groups.output_groups * down_chunks
                                                          : groups.column_groups * gate_up_chunks) *
                     chunk_blocks;
        } else {
            const uint32_t blocks = single_pass_blocks(groups, pass.projection);
            total += blocks + (weight_stationary ? unit_padding(blocks) : 0);
        }
    }
    return total;
}

// The weight stream's position: the pass, its unit and the unit's block, and where the unit's next tiles are in DRAM
// (byte address in its bank, that bank, the W0/W1 piece and the tiles to its end; a W2 run never leaves its bank).
struct StreamCursor {
    const GroupJobs& jobs;
    const CoreGroups& groups;
    uint32_t passes;
    uint32_t w0_w1_addr, w2_addr;
    uint32_t bank;             // this ring position's bank (its W2)
    uint32_t piece_banks_arg;  // common arg index of the first W0/W1 piece's bank
    // where the unit's next tiles are
    uint32_t addr = 0, read_bank, piece = 0, piece_left = 0;
    // the pass and its job's expert, its unit of units, the unit's block of blocks and tiles left to read
    uint32_t pass = 0, expert = 0, unit = 0, units = 0, block = 0, blocks = 0, left = 0;
    Projection projection = Projection::GateUp;
    bool held = false;

    StreamCursor(
        const GroupJobs& jobs,
        const CoreGroups& groups,
        uint32_t passes,
        uint32_t w0_w1_addr,
        uint32_t w2_addr,
        uint32_t bank,
        uint32_t piece_banks_arg) :
        jobs(jobs),
        groups(groups),
        passes(passes),
        w0_w1_addr(w0_w1_addr),
        w2_addr(w2_addr),
        bank(bank),
        piece_banks_arg(piece_banks_arg),
        read_bank(bank) {}

    // Unit unit_index of the open pass: read cursor, real tiles, CB blocks.
    void locate_unit(uint32_t unit_index, uint32_t& tiles) {
        if (projection == Projection::GateUp) {
            const uint32_t chunk_rows = held ? chunk_tiles : single_chunk_tiles,
                           chunks = held ? gate_up_chunks : single_chunks;
            const uint32_t column_group = unit_index % groups.column_groups, chunk = unit_index / groups.column_groups;
            const uint32_t width = groups.columns().width(column_group);
            // the unit's first tile in the (layer, expert) stream
            const uint32_t unit_first_tile =
                groups.w0_w1_first_tile + column_group * w0_w1_group_tiles + width * chunk * chunk_rows;
            piece = unit_first_tile / w0_w1_piece_tiles;
            piece_left = (piece + 1) * w0_w1_piece_tiles - unit_first_tile;
            read_bank = get_common_arg_val<uint32_t>(piece_banks_arg + piece);
            addr = w0_w1_addr +
                   (expert * w0_w1_piece_tiles + unit_first_tile - piece * w0_w1_piece_tiles) * weight_tile_bytes;
            tiles = width * chunk_k_rows(chunk, chunk_rows, chunks, hidden_tiles);
        } else {
            const uint32_t chunk_rows = held ? w2_chunk_rows : intermediate_tiles, chunks = held ? down_chunks : 1;
            const uint32_t output_group = unit_index / chunks, chunk = unit_index % chunks;
            const uint32_t width = groups.outputs().width(output_group);
            read_bank = bank;
            piece_left = 0xFFFFFFFF;
            addr = w2_addr + (expert * w2_slice_tiles + (groups.first_output_group + output_group) * w2_group_tiles +
                              width * chunk * chunk_rows) *
                                 weight_tile_bytes;
            tiles = width * chunk_k_rows(chunk, chunk_rows, chunks, intermediate_tiles);
        }
        blocks = held ? chunk_blocks : expert_rows::div_up(tiles, block_tiles);
    }

    // Unit `units` of a padded pass carries no data.
    void open_unit() {
        uint32_t tiles = 0;
        if (unit < units) {
            locate_unit(unit, tiles);
        } else {
            blocks = unit_padding(single_pass_blocks(groups, projection));
        }
        left = tiles;
        block = 0;
    }

    void open_pass() {
        const Pass opened = pass_at(pass, passes, jobs.count);
        projection = opened.projection;
        expert = jobs.expert(opened.job);
        held = jobs.held(opened.job);
        units = projection == Projection::GateUp ? groups.column_groups * (held ? gate_up_chunks : single_chunks)
                                                 : (held ? groups.output_groups * down_chunks : groups.output_groups);
        unit = 0;
        open_unit();
    }

    // units of the open pass, plus the padding unit of a one-row-tile pass when held units exist
    uint32_t last_unit() const { return units + (weight_stationary && !held ? 1 : 0); }

    // On to the next block that is part of the stream.
    void advance() {
        while (block == blocks) {
            if (++unit < last_unit()) {
                open_unit();
            } else if (++pass < passes) {
                open_pass();
            } else {
                return;
            }
        }
    }
};

// The one-packet read state (bank, packet size), reset only when a packet needs another. Uses dataflow_api's stateful
// reads because Noc sets the transaction id only together with the read state.
struct ReadState {
    uint32_t bank = 0, tiles = 0, bank_lo = 0;
    FORCE_INLINE void set(uint32_t new_bank, uint32_t new_tiles) {
        const uint64_t bank_noc = get_noc_addr_from_bank_id<true>(new_bank, 0);
        noc_async_read_one_packet_set_state</*use_vc=*/true>(bank_noc, new_tiles * weight_tile_bytes, /*vc=*/0);
        bank_lo = (uint32_t)bank_noc;
        bank = new_bank;
        tiles = new_tiles;
    }
    // the read command buffer was set up for other reads: the next block sets it again
    FORCE_INLINE void invalidate() { tiles = 0; }
};

// `tiles` tiles of the cursor's unit to `dst` under one transaction id; a packet ends where the cursor's bank piece
// does.
FORCE_INLINE void read_block(StreamCursor& cursor, ReadState& state, uint32_t dst, uint32_t tiles, uint32_t trid) {
    noc_async_read_set_trid(trid);
    for (uint32_t done = 0; done < tiles;) {
        if (cursor.piece_left == 0) {  // the stream goes on at this (layer, expert)'s start in the next bank
            cursor.read_bank = get_common_arg_val<uint32_t>(cursor.piece_banks_arg + ++cursor.piece);
            cursor.addr -= w0_w1_piece_tiles * weight_tile_bytes;
            cursor.piece_left = w0_w1_piece_tiles;
        }
        uint32_t packet = tiles - done < packet_tiles ? tiles - done : packet_tiles;
        packet = packet < cursor.piece_left ? packet : cursor.piece_left;
        if (cursor.read_bank != state.bank || packet != state.tiles) {
            state.set(cursor.read_bank, packet);
        }
        noc_async_read_one_packet_with_state_with_trid(
            state.bank_lo, cursor.addr, dst + done * weight_tile_bytes, trid);
        done += packet;
        cursor.addr += packet * weight_tile_bytes;
        cursor.piece_left -= packet;
    }
}

// bf16 tile geometry (expert_rows_common.h): a face row, a tile row (two faces side by side), a face, a tile
constexpr uint32_t tile_rows = expert_rows::tile_rows;
constexpr uint32_t face_row_bytes = expert_rows::face_columns * expert_rows::bf16_bytes;
constexpr uint32_t row_faces = tile_rows / expert_rows::face_columns;
constexpr uint32_t tile_row_bytes = row_faces * face_row_bytes;
constexpr uint32_t face_bytes = expert_rows::face_rows * face_row_bytes;
constexpr uint32_t output_row_stride = expert_rows::group_tiles * tile_row_bytes;  // staging bytes of one row

// Byte offset of row `row` (0..31) of a bf16 tile in its left face; the row's right half is face_bytes further.
FORCE_INLINE uint32_t tile_row_offset(uint32_t row) {
    return ((row / expert_rows::face_rows) * row_faces) * face_bytes + (row % expert_rows::face_rows) * face_row_bytes;
}

// This core's output rows: the compute packs each job's output groups, per (output group, row tile) 4 bf16 tiles, into
// cb_rows; each is untilized into the staging rows by local NoC copies under copy_trid and written row by row to the
// row buffer. Switching the packer to pack_untilize per job between rows_compute.cpp's normal packs hangs relaunches
// on Blackhole, so the untilize stays on a data-movement RISC; here it runs while the weight reads are in flight.
template <typename RowsAccessor>
struct OutputRows {
    CircularBuffer cb_rows;
    RowsAccessor row_buffer;
    const GroupJobs& jobs;
    uint32_t output_groups;
    uint32_t first_output_tile;
    uint32_t output_tiles;                             // real output tiles of this core
    uint32_t staging;                                  // tile_rows rows of output_row_stride
    uint32_t job = 0, output_group = 0, row_tile = 0;  // the next (output group, row tile) of rows
    bool copying = false;                              // its local copies are in flight

    // a core without output groups writes no rows; one-row-tile jobs' rows are the writer's
    FORCE_INLINE bool done() const { return !weight_stationary || job == jobs.count || output_groups == 0; }

    // One step that does not wait: the next rows' local copies once the compute packed them and the staging rows'
    // previous writes left L1, or their row writes once the copies landed. True if it set up the read command buffer.
    FORCE_INLINE bool poll(const Noc& noc) {
        if (copying) {
            if (noc.is_read_trid_flushed(copy_trid)) {
                write_rows(noc);
                copying = false;
            }
            return false;
        }
        if (done() || !cb_rows.pages_available_at_front(expert_rows::group_tiles) ||
            !ncrisc_noc_nonposted_writes_sent(noc.get_noc_id())) {
            return false;
        }
        copy_rows();
        copying = true;
        return true;
    }

    FORCE_INLINE uint32_t real_tiles() const {
        constexpr uint32_t group_tiles = expert_rows::group_tiles;
        return output_tiles - group_tiles * output_group < group_tiles ? output_tiles - group_tiles * output_group
                                                                       : group_tiles;
    }
    FORCE_INLINE uint32_t real_rows() const {
        const uint32_t rows = jobs.rows(job);
        return rows - tile_rows * row_tile < tile_rows ? rows - tile_rows * row_tile : tile_rows;
    }

    // The rows of the front 4 tiles of cb_rows into the staging rows, under copy_trid.
    __attribute__((noinline)) void copy_rows() {
        const uint32_t tiles_addr = cb_rows.get_read_ptr();
        const uint32_t tiles = real_tiles(), rows = real_rows();
        // this core's own L1 as the read source
        const uint64_t self = get_noc_addr(0);
        noc_async_read_one_packet_set_state</*use_vc=*/true>(self, face_row_bytes, /*vc=*/0);
        const uint32_t self_lo = (uint32_t)self;
        noc_async_read_set_trid(copy_trid);
        for (uint32_t group_tile = 0; group_tile < tiles; ++group_tile) {
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t src = tiles_addr + group_tile * expert_rows::bf16_tile_bytes + tile_row_offset(row);
                const uint32_t dst = staging + row * output_row_stride + group_tile * tile_row_bytes;
                noc_async_read_one_packet_with_state_with_trid(self_lo, src, dst, copy_trid);
                noc_async_read_one_packet_with_state_with_trid(
                    self_lo, src + face_bytes, dst + face_row_bytes, copy_trid);
            }
        }
        noc_async_read_set_trid(0);
    }

    // The staged rows to the row buffer; then on to the job's next row tile of this output group, its next output
    // group, or the next job.
    __attribute__((noinline)) void write_rows(const Noc& noc) {
        cb_rows.pop_front(expert_rows::group_tiles);
        const uint32_t first_row = jobs.first_row(job) + tile_rows * row_tile;
        const uint32_t bytes = real_tiles() * tile_row_bytes, rows = real_rows();
        const uint32_t column_offset = (first_output_tile + expert_rows::group_tiles * output_group) * tile_row_bytes;
        for (uint32_t row = 0; row < rows; ++row) {
            noc.async_write(
                CoreLocalMem<uint32_t>(staging + row * output_row_stride),
                row_buffer,
                bytes,
                {},
                {.page_id = first_row + row, .offset_bytes = column_offset});
        }
        if (++row_tile == expert_rows::row_tiles_of(jobs.rows(job))) {
            row_tile = 0;
            if (++output_group == output_groups) {
                output_group = 0;
                ++job;
            }
        }
    }
};

// The whole stream into cb_w: blocks_in_flight blocks in flight at most, one transaction id each; a block is pushed
// once its reads landed. Output rows are written whenever the compute packed some, until the last.
template <typename Rows>
FORCE_INLINE void stream_weights(
    const Noc& noc, CircularBuffer& cb_w, StreamCursor& cursor, uint32_t total_blocks, uint32_t bank, Rows& rows) {
    const uint32_t weight_slots = cb_w.get_write_ptr();
    ReadState state;
    state.set(bank, packet_tiles);
    cursor.open_pass();
    cursor.advance();
    uint32_t issued = 0, pushed = 0;
    while (pushed < total_blocks) {
        invalidate_l1_cache();  // cb_w's acks come from the compute, as in cb_reserve_back
        if (rows.poll(noc)) {
            state.invalidate();
        }
        if (issued < total_blocks && issued - pushed < blocks_in_flight &&
            cb_w.pages_reservable_at_back(block_tiles * (issued - pushed + 1))) {
            const uint32_t tiles = cursor.left < block_tiles ? cursor.left : block_tiles;
            if (tiles) {  // a unit's padding blocks carry no data
                read_block(
                    cursor,
                    state,
                    weight_slots + (issued % block_slots) * block_bytes,
                    tiles,
                    issued % transaction_ids + 1);
            }
            ++issued;
            cursor.left -= tiles;
            ++cursor.block;
            cursor.advance();
        }
        if (pushed < issued && noc.is_read_trid_flushed(pushed % transaction_ids + 1)) {
            cb_w.push_back(block_tiles);
            ++pushed;
        }
    }
    noc_async_read_set_trid(0);
    while (!rows.done()) {
        invalidate_l1_cache();
        rows.poll(noc);
    }
}

}  // namespace

void kernel_main() {
    CircularBuffer cb_w(get_named_compile_time_arg_val("cb_w"));
    CircularBuffer cb_routing(get_named_compile_time_arg_val("cb_routing"));
    CircularBuffer cb_ctl(get_named_compile_time_arg_val("cb_ctl"));
    CircularBuffer cb_rows(get_named_compile_time_arg_val("cb_rows"));
    CircularBuffer cb_scratch(get_named_compile_time_arg_val("cb_scratch"));
    constexpr auto indices_args = TensorAccessorArgs<0>();
    constexpr auto scores_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr auto mapping_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<mapping_args.next_compile_time_args_offset()>();
    constexpr auto row_buffer_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t bank = get_arg_val<uint32_t>(arg++);  // this ring position's bank (its W2)
    const uint32_t indices_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t scores_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t mapping_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t table_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w0_w1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w0_w1_first_tile = get_arg_val<uint32_t>(arg++);
    const uint32_t column_groups = get_arg_val<uint32_t>(arg++);
    const uint32_t first_output_group = get_arg_val<uint32_t>(arg++), output_groups = get_arg_val<uint32_t>(arg++);
    const uint32_t group = get_arg_val<uint32_t>(arg++);
    const uint32_t core_index = get_arg_val<uint32_t>(arg++), program_cores = get_arg_val<uint32_t>(arg++);
    const uint32_t root_x = get_arg_val<uint32_t>(arg++), root_y = get_arg_val<uint32_t>(arg++);
    const uint32_t device_id = get_arg_val<uint32_t>(arg++);
    const bool half_column = get_arg_val<uint32_t>(arg++) == 1;
    const bool half_output = get_arg_val<uint32_t>(arg++) == 1;
    const uint32_t row_buffer_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t first_output_tile = get_arg_val<uint32_t>(arg++);
    const uint32_t output_tiles = get_arg_val<uint32_t>(arg++);  // real output tiles
    const auto row_buffer = TensorAccessor(row_buffer_args, row_buffer_addr, row_bytes);
    const CommonArgs common = common_args();
    const bool root = core_index == 0;

    // ---- routing ----
    // replicated routing: every token, in the one entry area
    const TokenRange range = replicated_routing ? token_range(0, 1) : token_range(core_index, program_cores);
    // entries per token at most: one per k
    const uint32_t capacity = expert_rows::entry_capacity(tokens, top_k, replicated_routing ? 1 : program_cores);
    const uint32_t area_bytes = expert_rows::entry_area_bytes(capacity, l1_alignment);
    const Noc noc;
    cb_routing.reserve_back(1);
    const uint32_t routing = cb_routing.get_write_ptr();
    const auto mapping = TensorAccessor(mapping_args, mapping_addr, mapping_page_bytes);
    const auto indices = TensorAccessor(indices_args, indices_addr, index_page_bytes);
    const auto scores = TensorAccessor(scores_args, scores_addr, index_page_bytes);
    read_routing_inputs(noc, mapping, indices, scores, routing, range, device_id);
    const EntryArea area = entry_area(routing, replicated_routing ? 0 : core_index, area_bytes, capacity);
    if constexpr (replicated_routing) {
        collect_entries_direct(routing, area, range, device_id);
    } else {
        map_to_local_experts(routing, range.sources, device_id);
        collect_local_entries(routing, area, range);
    }
    const auto table_dram = TensorAccessor(table_args, table_addr, table_block.bytes);
    uint32_t table_jobs;
    Owners found;
    const uint32_t my_xy = pack_xy(my_x[noc.get_noc_id()], my_y[noc.get_noc_id()]);
    if constexpr (replicated_routing) {
        table_jobs = build_replicated_routing_table(noc, table_dram, routing, area, area_bytes, capacity, root);
    } else if (parallel_routing_capable && program_cores * inbox_slot_bytes <= jobs_scratch_bytes &&
        find_owners(found, common, my_xy, pack_xy(root_x, root_y))) {
        table_jobs = parallel_routing_table(
            noc,
            table_dram,
            found,
            routing,
            area,
            core_index,
            program_cores,
            area_bytes,
            capacity,
            common,
            my_xy,
            root_x,
            root_y);
    } else {
        if (!root) {
            send_entries_to_root(noc, area, area_bytes, root_x, root_y);
        }
        table_jobs = root ? build_routing_table(
                                noc,
                                table_dram,
                                routing,
                                program_cores,
                                area_bytes,
                                capacity,
                                common,
                                root_x,
                                root_y,
                                program_cores - 1)
                          : read_routing_table(noc, routing, root_x, root_y, 1);
    }
    asm volatile("" ::: "memory");  // every table store above is issued before the CB is pushed
    cb_routing.push_back(1);
    const GroupJobs jobs = group_jobs(routing, group, table_jobs);
    publish_group_jobs(cb_ctl, jobs);
    if (jobs.count == 0) {
        noc.async_write_barrier();  // the root's table block
        return;
    }

    // ---- weight stream: passes gate/up(0), gate/up(1), down(0), gate/up(2), down(1), ..., down(jobs - 1) ----
    const CoreGroups groups{
        .w0_w1_first_tile = w0_w1_first_tile,
        .column_groups = column_groups,
        .first_output_group = first_output_group,
        .output_groups = output_groups,
        .half_column = half_column,
        .half_output = half_output};
    const uint32_t passes = 2 * jobs.count;
    StreamCursor cursor(jobs, groups, passes, w0_w1_addr, w2_addr, bank, common.piece_banks_arg);
    OutputRows<decltype(row_buffer)> output_rows{
        .cb_rows = cb_rows,
        .row_buffer = row_buffer,
        .jobs = jobs,
        .output_groups = output_groups,
        .first_output_tile = first_output_tile,
        .output_tiles = output_tiles,
        .staging = cb_scratch.get_write_ptr() + expert_rows::scratch_row_staging_offset(row_tiles, chunk_piece_max)};
    stream_weights(noc, cb_w, cursor, stream_blocks(jobs, groups, passes), bank, output_rows);
    noc.async_write_barrier();  // the root's table block and the output rows
}
