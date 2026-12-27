// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Where a lane's rows are in a cache that the lanes share, as kernels/paged.h.
use crate::safe::*;

/// A lane's row of the page table: TABLE blocks of the pool, of `1 << shift` rows. None for a cache that is only the lane's own.
pub struct Places<'t, const TABLE: u32> { pub blocks: Option<Numbers<'t, I32, TABLE>>, pub shift: u32 }
impl<const TABLE: u32> Places<'_, TABLE> {
    /// Where the lane's row `row` is. None behind the table's end: nothing is written there, where C++ would take what is in memory for a block.
    #[inline(always)]
    pub fn row(&self, row: u32) -> Option<u32> {
        let Some(blocks) = &self.blocks else { return Some(row) };
        let block = row >> self.shift;
        (block < TABLE).then(|| (blocks.get(block).value() as u32) << self.shift | row & (1 << self.shift) - 1)
    }
}
