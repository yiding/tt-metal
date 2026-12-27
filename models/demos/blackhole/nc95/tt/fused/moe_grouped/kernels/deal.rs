// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Which jobs a column of the product (gemm) gets. A job is up to `limit` tile rows of one expert. dispatch_map.cpp deals the full ones first, then the rest of each expert, the largest rests first, always to the
//! column with the least work, the first of equals; a job costs its tile rows + 3. Jobs of one kind cost the same, so they go up level by level: at each level every column that has just this much work gets
//! the next one, in the order of the columns. So each column can be dealt alone, from the numbers of jobs of each kind.
use super::*;

/// The tile rows of n rows
#[inline(always)]
pub fn tiles_of(n: u32) -> u32 { n.div_ceil(32) }

/// The most tile rows of a job, 1 to 4, and 2^16 / limit, one more than its whole part: the division for each expert is a product, as it isn't by a constant.
#[derive(Clone, Copy)]
pub struct Limit { pub tiles: u32, part: u32 }
impl Limit {
    #[inline(always)]
    pub fn new(tiles: u32) -> Limit { assert!(tiles > 0 && tiles <= 4); Limit { tiles, part: (1 << 16) / tiles + 1 } }
    /// How many full jobs this many tile rows are, and what is left. Exact below 2^14.
    #[inline(always)]
    fn split(self, tiles: u32) -> (u32, u32) { let full = tiles * self.part >> 16; (full, tiles - full * self.tiles) }
}

/// (expert, its first tile row in the sorted rows, rows), in the order of C++. `count` and `first`: rows and first tile row of each expert.
#[inline(always)]
pub fn jobs(count: &[u16], first: &[u16], limit: Limit, column: u32, columns: u32, mut job: impl FnMut(u32, u32, u32)) {
    assert!(columns <= CHUNKS as u32);
    // The full ones go round by round.
    let (mut next, mut before) = (column, 0);
    for (e, (&n, &first)) in count.iter().zip(first).enumerate() {
        let (full, _) = limit.split(tiles_of(n as u32));
        while next < before + full {
            let at = (next - before) * limit.tiles;
            job(e as u32, first as u32 + at, Ord::min(n as u32 - at * 32, limit.tiles * 32));
            next += columns;
        }
        before += full;
    }
    // What each column has more than the one with the least
    let mut load = [0u16; CHUNKS];
    let load = &mut load[..columns as usize];
    load[..(before % columns) as usize].fill(limit.tiles as u16 + 3);
    let mut left = [0u16; 4];
    for &n in count { left[limit.split(tiles_of(n as u32)).1 as usize & 3] += 1 }
    for rest in (1..limit.tiles).rev() {
        let left = left[rest as usize];
        if left == 0 { continue }
        // Which of the rests of this size are this column's
        let (mut mine, mut n, mut i, mut level) = ([0u16; MOST], 0, 0, load.iter().fold(u16::MAX, |a, &b| Ord::min(a, b)));
        'dealt: loop {
            for (c, load) in load.iter_mut().enumerate() {
                if *load != level { continue }
                if c as u32 == column { mine[n] = i; n += 1 }
                *load += rest as u16 + 3;
                i += 1;
                if i == left { break 'dealt }
            }
            level += 1;
        }
        let (mut mine, mut i) = (mine[..n].iter(), 0);
        let mut next = mine.next();
        for (e, (&n, &first)) in count.iter().zip(first).enumerate() {
            let Some(&this) = next else { break };
            let tiles = tiles_of(n as u32);
            if limit.split(tiles).1 != rest { continue }
            if i == this {
                job(e as u32, first as u32 + tiles - rest, n as u32 - (tiles - rest) * 32);
                next = mine.next();
            }
            i += 1;
        }
    }
}
