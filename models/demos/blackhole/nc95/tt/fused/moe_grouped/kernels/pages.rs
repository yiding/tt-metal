// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What count.rs, expert.rs and map.rs write for each other, and how many pages may be under way. The formats are the same for all sizes of a prompt: a core
//! gets a chunk of 32, 64 or 96 rows, and there are up to 110 chunks. The pages for the other programs are those of the C++ kernels.
use crate::safe::*;

/// Experts of a token
pub const SLOTS: u32 = 10;
pub const EXPERTS: u32 = 512;
/// Tile rows of the largest chunk
pub const CHUNK_TILES: usize = 3;
/// `slots`: one page for 32 rows, with a number for each slot: which of the card's experts it has, or NOT_HERE
pub const SLOTS_PAGE: u32 = 32 * SLOTS;
pub const NOT_HERE: u32 = 0xffff;
/// `lists`: one page for a chunk, the tokens of its pairs on this card, expert after expert
pub const LIST: u32 = 96 * SLOTS;
pub const CHUNKS: usize = 110;
/// `runs`: one page for an expert, a number for each chunk: where the expert's tokens start in the chunk's list (the upper half), and how many it has in the chunks before (the lower half). After the
/// last chunk: how many in all.
pub const RUNS: u32 = 112;
/// In the row map and the sorted tokens: nothing
pub const NONE: u32 = u32::MAX;

/// Two numbers of 16 bits in one: `hist` has (start in the chunk's list, pairs) for each expert, `runs` as above.
#[inline(always)]
pub fn pair(upper: u32, lower: u32) -> Element<U32> { assert!(upper < 1 << 16 && lower < 1 << 16); Element::new(upper << 16 | lower) }
#[inline(always)]
pub fn upper(x: Element<U32>) -> u32 { x.value() >> 16 }
#[inline(always)]
pub fn lower(x: Element<U32>) -> u32 { x.value() & 0xffff }

/// Writes that are under way, at most N. The buffer needs room for one more, as the next block is filled before the oldest one is waited for.
pub struct OnTheWay<'scope, R, const N: usize> { under_way: [Option<Started<'scope, R>>; N], next: usize }
impl<'scope, R: Arrive, const N: usize> OnTheWay<'scope, R, N> {
    pub fn new() -> Self { OnTheWay { under_way: [const { None }; N], next: 0 } }
    /// What the oldest one wrote goes back to its buffer.
    #[inline(always)]
    pub fn add(&mut self, x: Started<'scope, R>) {
        if let Some(oldest) = self.under_way[self.next].replace(x) { oldest.wait(); }
        self.next = if self.next + 1 == N { 0 } else { self.next + 1 };
    }
}
