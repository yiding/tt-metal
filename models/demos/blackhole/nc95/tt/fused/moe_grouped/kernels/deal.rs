// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Which jobs a column of the product (gemm) gets. A job is up to JOB tile rows of one expert. dispatch_map.cpp deals the full ones first, then the rest of each expert, the largest rests first, always to the
//! column with the least work, the first of equals; a job costs its tile rows + 3. Jobs of one kind cost the same, so they go up level by level: at each level every column that has just this much work gets
//! the next one, in the order of the columns. So each column can be dealt alone, from the numbers of jobs of each kind.
use super::*;

/// The tile rows of n rows
#[inline(always)]
pub fn tiles_of(n: u32) -> u32 { n.div_ceil(32) }

/// (expert, its first tile row in the sorted rows, rows), in the order of C++. `count` and `first`: rows and first tile row of each expert.
#[inline(always)]
pub fn jobs(count: &[u16], first: &[u16], column: u32, columns: u32, mut job: impl FnMut(u32, u32, u32)) {
    assert!(columns <= CHUNKS as u32);
    // The full ones go round by round.
    let (mut next, mut before) = (column, 0);
    for (e, (&n, &first)) in count.iter().zip(first).enumerate() {
        let full = tiles_of(n as u32) / JOB;
        while next < before + full {
            let at = (next - before) * JOB;
            job(e as u32, first as u32 + at, Ord::min(n as u32 - at * 32, JOB * 32));
            next += columns;
        }
        before += full;
    }
    // What each column has more than the one with the least
    let mut load = [0u16; CHUNKS];
    let load = &mut load[..columns as usize];
    load[..(before % columns) as usize].fill(JOB as u16 + 3);
    let mut left = [0u16; JOB as usize];
    for &n in count { left[(tiles_of(n as u32) % JOB) as usize] += 1 }
    for rest in (1..JOB).rev() {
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
            if tiles % JOB != rest { continue }
            if i == this {
                job(e as u32, first as u32 + tiles - rest, n as u32 - (tiles - rest) * 32);
                next = mine.next();
            }
            i += 1;
        }
    }
}
