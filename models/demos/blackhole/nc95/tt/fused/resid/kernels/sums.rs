// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What goes between the cores that share the hidden and the summer, a core of its own that adds their sums (summer.rs).
//!
//! There: each core writes one number per row to its place in a row-major page in the summer's L1, then raises the semaphore. Back: one tile with a statistic per row in its first column.
use crate::safe::*;

link! {
    /// In the first column: the first statistic in rows 0 to 15, the second in rows 16 to 31. All other numbers are 0.
    Statistics = semaphore 0 { 24: Fp32, 1 };
}
/// The semaphore of the summer that each core raises once.
pub const ADDED: u32 = 1;
/// The numbers of the page: two sums of 32 cores for 16 rows
pub const PAGE: u32 = 1024;
/// Rows of a sum
pub const LINE: u32 = 16;

/// Where core `c` writes sum `s`. Read as a tile, the page has the first sum in the left half and the second in the right one, and a column for each row of the hidden. The SFPU sees
/// 4 rows of the tile at once; cores that follow each other are in the same one of the four, so that it can add them in their order (summer.rs).
pub const fn place(s: u32, c: u32) -> u32 {
    let (lane, group) = (c / 8, c % 8);
    256 * (s + 2 * (group / 4)) + LINE * (4 * (group % 4) + lane)
}
