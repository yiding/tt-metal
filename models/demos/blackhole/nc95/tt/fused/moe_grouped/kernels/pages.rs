// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What count.rs, expert.rs and map.rs write for each other, and how many pages may be under way. The formats are the same for all sizes of a prompt: a core
//! gets a chunk of 32, 64 or 96 rows, and there are up to 110 chunks.
use crate::safe::*;

/// Experts of a token
pub const SLOTS: u32 = 10;
pub const EXPERTS: u32 = 512;
/// Most tile rows of the sorted rows, for a card with this many experts. One that has a part of all of them needs up to 3,056, and then a row's number has more than 16 bits.
pub const fn most_tiles(local: u32) -> u32 { if local == EXPERTS { 4096 } else { 2048 } }
/// Tile rows of the largest chunk
pub const CHUNK_TILES: usize = 3;
/// Rows of the largest chunk
pub const CHUNK: usize = 32 * CHUNK_TILES;
/// The most tile rows of a job of the product: with halves h of a tile row needs half the room.
pub const fn most_of_a_job(local: u32) -> u32 { if local == EXPERTS { 5 } else { 3 } }
/// `lists`: one page for a chunk, its pairs on this card, expert after expert: row in the chunk * 16 + slot.
pub const LIST: u32 = CHUNK as u32 * SLOTS;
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
