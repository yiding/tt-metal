// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What count.rs, expert.rs and map.rs write for each other, and how many pages may be under way. The formats are the same for all sizes of a prompt: a core
//! gets a chunk of 32, 64 or 96 rows, and there are up to 110 chunks.
use crate::safe::*;
#[path = "../../kernels/on_the_way.rs"]
mod on_the_way;
pub use on_the_way::*;

/// Experts of a token
pub const SLOTS: u32 = 10;
/// Both cards have half of every expert.
pub const EXPERTS: u32 = 512;
/// The sorted rows have fewer tile rows than this: up to 3,056 for 8192 tokens, so a row's number can have 17 bits.
pub const MOST_TILES: u32 = 4096;
/// Tile rows of the largest chunk
pub const CHUNK_TILES: usize = 3;
/// Rows of the largest chunk
pub const CHUNK: usize = 32 * CHUNK_TILES;
/// The most tile rows of a job of the product, as gemm.rs has it
pub const JOB: u32 = 5;
/// `lists`: one page for a chunk, its pairs, expert after expert: row in the chunk * 16 + slot.
pub const LIST: u32 = CHUNK as u32 * SLOTS;
pub const CHUNKS: usize = 110;
/// `runs`: one page for an expert, a number for each chunk: where the expert's tokens start in the chunk's list (the upper half), and how many it has in the chunks before (the lower half). After the
/// last chunk: how many in all.
pub const RUNS: u32 = 112;
/// In a row of the expert cache's table (tt/cache_path.py): not in the cache
pub const AWAY: u32 = 0xffff;
/// In the row map and the sorted tokens: nothing
pub const NONE: u32 = u32::MAX;

/// Two numbers of 16 bits in one: `hist` has (start in the chunk's list, pairs) for each expert, `runs` as above.
#[inline(always)]
pub fn pair(upper: u32, lower: u32) -> Element<U32> { assert!(upper < 1 << 16 && lower < 1 << 16); Element::new(upper << 16 | lower) }
#[inline(always)]
pub fn upper(x: Element<U32>) -> u32 { x.value() >> 16 }
#[inline(always)]
pub fn lower(x: Element<U32>) -> u32 { x.value() & 0xffff }
