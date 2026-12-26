// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Which core does what, from the lanes' positions. ../deal.py says why, and has the same functions; tests compare them. Nothing here is special to a core, so the tests also compile it for the host.

/// Lanes at most. Chunks of 2048 scores in a block, as a power of two.
pub const LANES_MAX: usize = 4;
pub const BLOCK_BITS: u32 = 5;
pub const BLOCK: u32 = 1 << BLOCK_BITS;
const K_BITS: u32 = 11;
pub const K: u32 = 1 << K_BITS;

/// The cores of a lane: row r has 1 << span from base + (r << span) on, each block of it 1 << split.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Share { pub base: u32, pub span: u32, pub split: u32 }
impl Share {
    /// As one word, and from it
    pub fn word(self) -> u32 { self.base | self.span << 16 | self.split << 24 }
    pub fn of(word: u32) -> Share { Share { base: word & 0xffff, span: word >> 16 & 0xff, split: word >> 24 } }
}

/// The chunks with a score of a row at this position. `most`: those that the score tensor has room for
#[inline(always)]
pub fn chunks_of(position: u32, most: u32) -> u32 { Ord::min((position >> K_BITS) + 1, most) }
#[inline(always)]
fn blocks_of(chunks: u32) -> u32 { (chunks + BLOCK - 1) >> BLOCK_BITS }
/// The smallest b with n <= 1 << b. n is at most BLOCK.
#[inline(always)]
fn bits(n: u32) -> u32 { let mut b = 0; while 1 << b < n { b += 1 } b }

/// The cores of all lanes, from the position of each one's first row. None if there are too few cores.
pub fn deal(positions: &[u32], rows: u32, cores: u32, most: u32) -> Option<[Share; LANES_MAX]> {
    let (mut largest, mut blocks, mut split) = ([0; LANES_MAX], [0; LANES_MAX], [0; LANES_MAX]);
    let mut used = 0;
    for (l, &p) in positions.iter().enumerate().take(LANES_MAX) {
        let last = chunks_of(p + rows - 1, most);
        largest[l] = Ord::min(last, BLOCK);
        blocks[l] = bits(blocks_of(last));
        split[l] = bits(largest[l]);
        used += rows << (blocks[l] + split[l]);
    }
    while used > cores {
        // The lane whose cores have the fewest chunks when it gives up half of them
        let (mut lane, mut fewest) = (LANES_MAX, u32::MAX);
        for l in 0..Ord::min(positions.len(), LANES_MAX) {
            if split[l] > 0 {
                let after = (largest[l] + (1 << (split[l] - 1)) - 1) >> (split[l] - 1);
                if after < fewest { (lane, fewest) = (l, after) }
            }
        }
        if lane == LANES_MAX { return None }
        split[lane] -= 1;
        used -= rows << (blocks[lane] + split[lane]);
    }
    let (mut shares, mut base) = ([Share::default(); LANES_MAX], 0);
    for span in (0..=BLOCK_BITS + 2).rev() {
        for l in 0..Ord::min(positions.len(), LANES_MAX) {
            if blocks[l] + split[l] == span {
                shares[l] = Share { base, span, split: split[l] };
                base += rows << span;
            }
        }
    }
    Some(shares)
}

/// What one core does: chunks first to first + chunks - 1 of a row, the last of which has `tail` valid scores. Then it merges `children` runs of its block, and the first core of a block `others` results of other blocks.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Work { pub lane: u32, pub row: u32, pub block: u32, pub place: u32, pub first: u32, pub chunks: u32, pub tail: u32, pub children: u32, pub others: u32 }
/// Its fields in this order
pub const WORDS: usize = 9;
impl Work {
    /// None for a core that has nothing to do in this step.
    pub fn of(core: u32, shares: &[Share], positions: &[u32], rows: u32, most: u32) -> Option<Work> {
        for (lane, (s, &p)) in shares.iter().zip(positions).enumerate() {
            let i = core.wrapping_sub(s.base);
            if i >= rows << s.span { continue }
            let (row, i) = (i >> s.span, i & ((1 << s.span) - 1));
            let (block, place) = (i >> s.split, i & ((1 << s.split) - 1));
            // From here on only the row's own position counts.
            let position = p + row;
            let chunks = chunks_of(position, most);
            let blocks = blocks_of(chunks);
            if block >= blocks { return None }
            let n = Ord::min(chunks - (block << BLOCK_BITS), BLOCK);
            let (first, mine, active) = if n <= 1 << s.split {
                if place >= n { return None }
                (place, 1, n)
            } else {
                let (each, more) = (n >> s.split, n & ((1 << s.split) - 1));
                (place * each + Ord::min(place, more), each + (place < more) as u32, 1 << s.split)
            };
            let first = first + (block << BLOCK_BITS);
            let tail = if first + mine < chunks { K } else { Ord::min(position + 1 - ((chunks - 1) << K_BITS), K) };
            return Some(Work { lane: lane as u32, row, block, place, first, chunks: mine, tail, children: children(place, active), others: if place == 0 { children(block, blocks) } else { 0 } });
        }
        None
    }
    pub fn words(&self) -> [u32; WORDS] { [self.lane, self.row, self.block, self.place, self.first, self.chunks, self.tail, self.children, self.others] }
}
/// Those of k + 1, + 2, + 4 and so on below k's lowest bit that are among n
#[inline(always)]
fn children(k: u32, n: u32) -> u32 { let mut c = 0; while k >> c & 1 == 0 && k + (1 << c) < n { c += 1 } c }
