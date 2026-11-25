// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped combine, writer: moe_slab_reduce's (writer_moe_slab_reduce.cpp) over this core's share of the pass.
// MoE slab reduce, writer: each unit's `band` output tiles into the [1, 1, rows, 2560] TILE local partial.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "pass_units.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t passes_addr = get_arg_val<uint32_t>(1);
    const uint32_t pass = get_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(3);
    const uint32_t cores = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t band = get_named_compile_time_arg_val("band");
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t tile_bytes = 2048;
    constexpr auto out_args = TensorAccessorArgs<0, 0>();
    const auto out = TensorAccessor(out_args, out_addr);
    constexpr auto passes_args =
        TensorAccessorArgs<out_args.next_compile_time_args_offset(), out_args.next_common_runtime_args_offset()>();
    const PassUnits split =
        pass_units<bands>(passes_args, passes_addr, pass, core, cores, get_named_compile_time_arg_val("cb_wpass"));
    const uint32_t first_unit = split.first, units = split.count;

    const Noc noc;
    DataflowBuffer out_tiles(cb_out);
    for (uint32_t unit = first_unit; unit < first_unit + units; ++unit) {
        // row tile r's tiles are r * band * bands + column: the unit's first is unit * band
        for (uint32_t column = 0; column < band; ++column) {
            out_tiles.wait_front(1);
            noc.async_write(out_tiles, out, tile_bytes, {}, {.page_id = unit * band + column});
            noc.async_writes_flushed();
            out_tiles.pop_front(1);
        }
    }
    noc.async_write_barrier();
}
