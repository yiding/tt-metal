// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Which jobs a column of the product (gemm) gets. A job is up to `limit` tile rows of one expert. The full ones are dealt first, then the rest of each expert, the largest rests first, always to the
//! column with the least work, the first of equals; a job costs its tile rows + 3. Jobs of one kind cost the same, so they go up level by level: at each level every column that has just this much work gets
//! the next one, in the order of the columns. So each column can be dealt alone, from the numbers of jobs of each kind.
use super::*;

/// The tile rows of n rows
#[inline(always)]
pub fn tiles_of(n: u32) -> u32 { n.div_ceil(32) }

/// The most tile rows of a job, 1 to 5, and 2^16 / limit, one more than its whole part: the division for each expert is a product, as it isn't by a constant.
#[derive(Clone, Copy)]
pub struct Limit { pub tiles: u32, part: u32 }
impl Limit {
    #[inline(always)]
    pub fn new(tiles: u32) -> Limit { assert!(tiles > 0 && tiles <= 5); Limit { tiles, part: (1 << 16) / tiles + 1 } }
    /// How many full jobs this many tile rows are, and what is left. Exact below 2^14.
    #[inline(always)]
    fn split(self, tiles: u32) -> (u32, u32) { let full = tiles * self.part >> 16; (full, tiles - full * self.tiles) }
}

/// Columns with the same work: those before `end`, from the end of the group before on.
#[derive(Clone, Copy)]
struct Group { end: u16, load: u16 }

/// (expert, the job's first tile row in the sorted rows, rows), in the order in which they are dealt. `count`: rows of each expert. Each begins with a tile row of its own, right behind the one before.
#[inline(always)]
pub fn jobs(count: &[u16], limit: Limit, column: u32, columns: u32, mut job: impl FnMut(u32, u32, u32)) {
    assert!(columns <= CHUNKS as u32);
    // The full ones go round by round. How many rests there are of each size is counted on the way.
    let (mut next, mut before, mut left, mut first) = (column, 0, [0u16; 8], 0);
    for (e, &n) in count.iter().enumerate() {
        let tiles = tiles_of(n as u32);
        let (full, rest) = limit.split(tiles);
        left[rest as usize & 7] += 1;
        while next < before + full {
            let at = (next - before) * limit.tiles;
            job(e as u32, first + at, Ord::min(n as u32 - at * 32, limit.tiles * 32));
            next += columns;
        }
        before += full;
        first += tiles;
    }
    // What the columns have more than the one with the least: at first two groups of neighbours. The last level of each size of rests can end inside a group, which makes two of it.
    let mut groups = [Group { end: columns as u16, load: 0 }; 6];
    groups[0] = Group { end: (before % columns) as u16, load: limit.tiles as u16 + 3 };
    let mut used = 2;
    for rest in (1..limit.tiles).rev() {
        let left = left[rest as usize] as u32;
        if left == 0 { continue }
        // Which of the rests of this size are this column's
        let (mut mine, mut n, mut i) = ([0u16; MOST], 0, 0);
        while i < left {
            let level = groups[..used].iter().fold(u16::MAX, |a, g| Ord::min(a, g.load));
            let (mut start, mut g) = (0, 0);
            while g < used && i < left {
                let Group { end, load } = groups[g];
                let columns = end as u32 - start;
                if load == level {
                    if columns > left - i {
                        // The first ones of the group get the last jobs.
                        assert!(used < groups.len());
                        for k in (g..used).rev() { groups[k + 1] = groups[k] }
                        groups[g].end = (start + left - i) as u16;
                        used += 1;
                    }
                    if column >= start && column < groups[g].end as u32 { mine[n] = (i + column - start) as u16; n += 1 }
                    groups[g].load += rest as u16 + 3;
                    i += Ord::min(columns, left - i);
                }
                start = end as u32;
                g += 1;
            }
        }
        let (mut mine, mut i) = (mine[..n].iter(), 0);
        let (mut next, mut end) = (mine.next(), 0);
        for (e, &n) in count.iter().enumerate() {
            let Some(&this) = next else { break };
            let tiles = tiles_of(n as u32);
            end += tiles;
            if limit.split(tiles).1 != rest { continue }
            if i == this {
                job(e as u32, end - rest, n as u32 - (tiles - rest) * 32);
                next = mine.next();
            }
            i += 1;
        }
    }
}
