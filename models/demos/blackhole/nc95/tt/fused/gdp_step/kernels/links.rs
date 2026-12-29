// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What goes from core to core in step.rs.
use crate::kernel::OTHERS;
use crate::safe::*;

link! {
    /// Lanes: the output tiles of lanes 1, 2, ... to the core of lane 0 with the same head and half
    LaneRows = semaphore 0 in parts { 30: Bf16, OTHERS };
    /// The convolved q and k rows of a head: those of half 0 (q, k0), then those of half 1 (k1, k2), to both halves
    BothHalves = semaphore 1 in parts { 14: Fp32, 8 };
    /// The gated output of both halves, to both: the norm is over the whole head
    Gated = semaphore 2 in parts { 26: Fp32, 2 };
}
