// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped dispatch, step 1 of 2 (one RISC per core). Core i takes the row group's tokens [i * chunk, +n): their
// routing rows (uint16 global expert ids, top_k per token row) and the device's expert owner row (uint16 [experts], 1
// = owned; the owned experts in ascending order are the local experts 0..local_experts-1). It writes
// - hist page i: uint32 [local_experts] the owned (token, slot) pairs of its tokens per local expert, then
//   [local_experts] each expert's run offset in the list below (the exclusive prefix), then 16 words: [0] = the
//   chunk's owned pairs;
// - list page i: its owned pairs counting-sorted by local expert, token order inside an expert (a token routes to an
//   expert at most once), each as token << 4 | slot.
// Step 2 (dispatch_map.cpp) turns the histograms into the sorted rows.
// T10 route_tiled: the indices come as the router's TILE [rows, 10 (32)] tensor (uint16 or uint32, index_bytes),
// whole tile pages per 32 tokens (token t's slots at face (t % 32 / 16) * 2, face row t % 16), instead of the uint16
// ROW_MAJOR copy: the same values.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/dprint.h"

namespace {
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t experts = get_named_compile_time_arg_val("experts");
constexpr uint32_t local_experts = get_named_compile_time_arg_val("local_experts");
constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
constexpr uint32_t list_page_bytes = get_named_compile_time_arg_val("list_page_bytes");
constexpr uint32_t route_pitch = 64;  // one routing row per 64 bytes of L1 (DRAM read alignment)
constexpr uint32_t hist_page_bytes = local_experts * 8 + 64;
constexpr uint32_t not_local = 0xFFFF;
constexpr uint32_t route_tiled = get_named_compile_time_arg_val("route_tiled");
constexpr uint32_t index_bytes = get_named_compile_time_arg_val("index_bytes");
constexpr uint32_t index_tile_bytes = 1024 * index_bytes;
static_assert(top_k <= 16, "the slot fits the list entry's low 4 bits");
static_assert(experts % 32 == 0 && hist_page_bytes % 64 == 0, "64-byte aligned pages");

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
    const uint32_t routing_addr = get_arg_val<uint32_t>(0);
    const uint32_t owner_addr = get_arg_val<uint32_t>(1);
    const uint32_t hist_addr = get_arg_val<uint32_t>(2);
    const uint32_t list_addr = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t first_token = get_arg_val<uint32_t>(5);
    const uint32_t tokens = get_arg_val<uint32_t>(6);

    constexpr auto routing_args = TensorAccessorArgs<0>();
    constexpr auto owner_args = TensorAccessorArgs<routing_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<owner_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto routing = TensorAccessor(routing_args, routing_addr);
    const auto owner = TensorAccessor(owner_args, owner_addr);
    const auto hist_out = TensorAccessor(hist_args, hist_addr, hist_page_bytes);
    const auto list_out = TensorAccessor(list_args, list_addr, list_page_bytes);

    Laps laps;
    laps.start();
    cb_reserve_back(cb_scratch, 1);
    const uint32_t owner_l1 = get_write_ptr(cb_scratch);
    const uint32_t local_l1 = owner_l1 + experts * 2;
    const uint32_t hist_l1 = local_l1 + experts * 2;
    const uint32_t fill_l1 = hist_l1 + hist_page_bytes;  // [local_experts] running fill
    const uint32_t list_l1 = fill_l1 + local_experts * 4;
    const uint32_t route_l1 = list_l1 + list_page_bytes;

    noc_async_read(owner.get_noc_addr(0), owner_l1, experts * 2);
    if constexpr (route_tiled) {
        for (uint32_t tile = 0; tile * 32 < tokens; ++tile) {
            noc_async_read(routing.get_noc_addr(first_token / 32 + tile), route_l1 + tile * index_tile_bytes, index_tile_bytes);
        }
    } else {
        for (uint32_t t = 0; t < tokens; ++t) {
            noc_async_read(routing.get_noc_addr(first_token + t), route_l1 + t * route_pitch, top_k * 2);
        }
    }
    noc_async_read_barrier();
    laps.lap(0);

    asm volatile("" ::: "memory");  // plain L1 arrays from here (the NOC reads are done)
    const uint16_t* owned = reinterpret_cast<const uint16_t*>(owner_l1);
    uint16_t* local = reinterpret_cast<uint16_t*>(local_l1);
    uint32_t* hist = reinterpret_cast<uint32_t*>(hist_l1);
    uint32_t* fill = reinterpret_cast<uint32_t*>(fill_l1);
    uint32_t* list = reinterpret_cast<uint32_t*>(list_l1);
    const uint16_t* route = reinterpret_cast<const uint16_t*>(route_l1);
    const uint32_t* route32 = reinterpret_cast<const uint32_t*>(route_l1);
    auto expert_of = [&](uint32_t t, uint32_t k) -> uint32_t {
        if constexpr (route_tiled) {
            const uint32_t r = t & 31;
            const uint32_t element = (t / 32) * 1024 + (r < 16 ? 0 : 512) + (r & 15) * 16 + k;
            return index_bytes == 4 ? route32[element] : route[element];
        } else {
            return route[t * (route_pitch / 2) + k];
        }
    };

    uint32_t next_local = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        local[e] = (owned[e] != 0 && next_local < local_experts) ? next_local++ : not_local;
    }
    for (uint32_t l = 0; l < local_experts; ++l) {
        hist[l] = 0;
    }
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t e = expert_of(t, k);
            const uint32_t l = e < experts ? local[e] : not_local;
            if (l != not_local) {
                hist[l] = hist[l] + 1;
            }
        }
    }
    uint32_t running = 0;
    for (uint32_t l = 0; l < local_experts; ++l) {
        fill[l] = running;
        hist[local_experts + l] = running;
        running += hist[l];
    }
    for (uint32_t w = 0; w < 16; ++w) {
        hist[2 * local_experts + w] = 0;
    }
    hist[2 * local_experts] = running;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t e = expert_of(t, k);
            const uint32_t l = e < experts ? local[e] : not_local;
            if (l != not_local) {
                const uint32_t at = fill[l];
                fill[l] = at + 1;
                list[at] = ((first_token + t) << 4) | k;
            }
        }
    }

    laps.lap(1);
    asm volatile("" ::: "memory");
    noc_async_write(hist_l1, hist_out.get_noc_addr(core), hist_page_bytes);
    noc_async_write(list_l1, list_out.get_noc_addr(core), list_page_bytes);
    noc_async_write_barrier();
    laps.lap(2);
    if constexpr (timing != 0) {
        DPRINT("MGD C {} {} {} {}\n", core, laps.acc[0], laps.acc[1], laps.acc[2]);
    }
    cb_push_back(cb_scratch, 1);
}
