// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Which core scores which keys, from the lanes' positions. Nothing here is special to a core, so a test also compiles it for the host.
use core::array::from_fn;

pub const LANES: usize = 4;
/// The most rows of a lane. Lanes together have no more, as all are in the first 16 rows of the query's tiles.
pub const ROWS: usize = 16;
/// Tiles that are worth a core
const LEAST: u32 = 4;

/// What a core does. Without tiles and without a part of the fill: nothing
#[derive(Clone, Copy)]
pub struct Share {
    pub lane: usize,
    /// Which of the lane's cores, and how many it has
    pub i: u32,
    pub n: u32,
    /// Its tiles of keys
    pub start: u32,
    pub end: u32,
    /// Keys that the top-k looks at
    pub search: u32,
    pub positions: [u32; ROWS],
}
impl Share {
    #[inline(always)]
    pub fn words(&self) -> [u32; 6 + ROWS] { let a = [self.lane as u32 | self.i << 8, self.n, self.start, self.end, self.search, 0]; from_fn(#[inline(always)] |i| if i < 6 { a[i] } else { self.positions[i - 6] }) }
    #[inline(always)]
    pub fn of(x: [u32; 6 + ROWS]) -> Self { Share { lane: (x[0] & 0xff) as usize, i: x[0] >> 8, n: x[1], start: x[2], end: x[3], search: x[4], positions: from_fn(#[inline(always)] |i| x[6 + i]) } }
    /// Tiles with a key that a row can see
    #[inline(always)]
    pub fn tiles(&self) -> u32 { self.positions.iter().fold(0, |most, &p| most.max(p)) / 32 + 1 }
}

/// The core's share. of: each lane's keys, in `end`. Lanes get cores by their tiles, but none more than one for each LEAST tiles, and each at least one.
#[inline(always)]
pub fn share(of: [Share; LANES], lanes: usize, core: u32, cores: u32) -> Share {
    let need: [u32; LANES] = from_fn(|l| of[l].end.div_ceil(LEAST));
    let all: u32 = of.iter().map(|x| x.end).sum();
    let mut n: [u32; LANES] = from_fn(|l| if l < lanes { (cores * of[l].end / all).min(need[l]).max(1) } else { 0 });
    let mut used: u32 = n.iter().sum();
    // Too many, if some got their one core for few tiles: from the lane with the most cores for a tile
    while used > cores {
        let Some(l) = (0..lanes).filter(|&l| n[l] > 1).reduce(|x, y| if n[y] * of[x].end > n[x] * of[y].end { y } else { x }) else { break };
        (n[l], used) = (n[l] - 1, used - 1)
    }
    // Some left: to the lane with the most tiles for a core
    while used < cores {
        let Some(l) = (0..lanes).filter(|&l| n[l] < need[l]).reduce(|x, y| if of[y].end * n[x] > of[x].end * n[y] { y } else { x }) else { break };
        (n[l], used) = (n[l] + 1, used + 1)
    }
    let mut i = core;
    for l in 0..lanes {
        if i < n[l] {
            let (each, more) = (of[l].end / n[l], of[l].end % n[l]);
            let start = i * each + i.min(more);
            return Share { lane: l, i, n: n[l], start, end: start + each + (i < more) as u32, ..of[l] }
        }
        i -= n[l]
    }
    Share { n: 0, end: 0, ..of[0] }
}
