// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What goes from the cores of tiles.rs to those of rows.rs: for one row, the ten best experts of each tile.
use crate::safe::*;

/// How many experts a row gets.
pub const TOP: u32 = 10;
pub const N: usize = TOP as usize;
/// The tiles of experts, 32 in each.
pub const TILES: u32 = 16;
/// The best first: TOP keys as whole numbers in the same order (`ordered`), then TOP experts, then the bits of their TOP scores. The rest is 0.
pub type TenBest = Line<U32, 32>;

link! {
    /// The lists of a row that the readers send. A row's lists all come from readers or all from writers, tile i's to place i.
    ByReaders = semaphore 0 in parts { 16: TenBest, TILES };
    ByWriters = semaphore 1 in parts { 17: TenBest, TILES };
}
