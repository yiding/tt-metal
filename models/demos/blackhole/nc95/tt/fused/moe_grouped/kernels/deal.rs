// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Which jobs a column of the product (gemm) gets. A job is up to JOB tile rows of one expert. dispatch_map.cpp deals the full ones first, then the rest of each expert, always to the column with the
//! least work, the first of equals; a job costs its tile rows + 3. As all full ones cost the same, and all others too (JOB is 1 or 2), it can be said for each column alone which ones it gets.
use super::*;

/// The tile rows of n rows
#[inline(always)]
pub fn tiles_of(n: u32) -> u32 { n.div_ceil(32) }

/// (expert, its first tile row in the sorted rows, rows), in the order of C++. `count` and `first`: rows and first tile row of each expert.
#[inline(always)]
pub fn jobs(count: &[u16], first: &[u16], column: u32, columns: u32, mut job: impl FnMut(u32, u32, u32)) {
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
    // Then `high` columns have one job of 5 more than the `low` others, and the rest costs 4: it goes to the low ones, to them again, to the high ones, to the low ones, and so on.
    let high = before % columns;
    let low = columns - high;
    let mut again = high > 0 && column >= high;
    let mut next = if high == 0 { column } else if again { column - high } else { 2 * low + column };
    let mut i = 0;
    for (e, (&n, &first)) in count.iter().zip(first).enumerate() {
        let tiles = tiles_of(n as u32);
        if tiles % JOB == 0 { continue }
        if i == next {
            job(e as u32, first as u32 + tiles - 1, n as u32 - (tiles - 1) * 32);
            next += if again { low } else { columns };
            again = false;
        }
        i += 1;
    }
}
