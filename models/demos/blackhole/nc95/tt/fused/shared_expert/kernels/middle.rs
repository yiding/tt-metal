// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! How the middle result of shared_expert.rs comes to all of its cores: each writes its tiles to the L1 of each core with spread.rs and raises DONE there, and these cores send all tiles on.
use crate::safe::*;

/// The cores with spread.rs
pub const SENDERS: u32 = 3;
/// Tiles of the middle result
pub const H: u32 = 64;
link! { Middle = semaphore 0 { 4: Bf16, H }; }
/// The semaphore that the cores raise when their tiles are in the shards
pub const DONE: u32 = 1;
