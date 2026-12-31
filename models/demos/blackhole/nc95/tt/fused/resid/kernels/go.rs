// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! How the cores of the residual program tell those of the linears in the same program (linears/kernels/linear_go.rs) that the linears' x is complete: each core raises a semaphore of the summer when its tiles of x are in the
//! shard, and when all have, the summer sends a line without content to the linears' cores, which wait for it.
use crate::safe::*;

link! {
    /// Only that it comes counts.
    Go = semaphore 2 { 25: Line<Fp32, 16>, 1 };
}
/// The semaphore of the summer that each core raises once x is in the shard.
pub const DONE: u32 = 3;
