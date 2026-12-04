// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_tail_rows (qsa_rows program 6, D40 C): the decode index_tail's CBs and semaphores, with the ring CBs replaced by
// the verify pooling's inputs (must match qsa_rows/index_tail_rows.py). The ring, ones, ring-drain and ring-scaler CBs
// (10..14) and the raw-key scratch (31) of the decode program are not declared here.

#pragma once

#include <cstdint>

#include "../../qsa_block/kernels/index_tail_cbs.h"

namespace index_rows {
using namespace index_tail;
// the raw window [history tile row | this pass's raw-key tile row] (8 tiles) and the pool select [1, 1, 32, 64] (2)
constexpr uint32_t cb_window = 10, cb_psel = 11;
constexpr uint32_t window_tiles = 2 * head_tiles, psel_tiles = 2;
}  // namespace index_rows
