// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GDN_ROWS_WORD (Q4c, the traced padded slab bodies): the valid row count `rows` is not a runtime-arg word but a
// uint32 [1, 1, 1, 1] DRAM tensor (the runtime-arg slot holds its address), read once at the kernel's start. A trace
// bakes runtime args at capture; the word is written before each replay (the pass's real rows), so one captured
// body serves every padded pass of its slab form. The arithmetic is the runtime-arg form's (same `rows`, same bits).
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"

namespace gdn_rows_word {
// Never pushed or popped: its write pointer is stable. A group A core runs the reader and the writer, which land
// their copies `slot` x 128 B apart (the reader 0, the writer 1).
constexpr uint32_t cb_word = 27;

template <typename Accessor>
uint32_t read(const Accessor& word, uint32_t slot) {
    const uint32_t l1 = ((CircularBuffer(cb_word).get_write_ptr() + 63) & ~63u) + slot * 128;
    const Noc noc;
    noc.async_read(word, CoreLocalMem<uint32_t>(l1), word.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    return CoreLocalMem<volatile uint32_t>(l1)[0];
}
}  // namespace gdn_rows_word
