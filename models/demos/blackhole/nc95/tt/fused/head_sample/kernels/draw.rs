// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What the two kernels of head_sample, rows.rs and residual.rs, have together: a core goes through its part of a row once and adds up the weights, a number below the sum draws one of its tokens, and one core draws one of the cores.
//! The law is in samp.rs.
use super::samp::{self, Key};
use crate::safe::*;
use core::ops::{Index, IndexMut};

/// Tiles that are read together
pub const BLOCK: u32 = 8;
/// So many weights of a row are kept with their columns. Few rows have more on a core. A tile's are kept only if there is room for all of it.
const KEPT: u32 = 96;
/// No column of a card, no tile
pub const NONE: u32 = u32::MAX;
/// What a core sends of each row: the sum of its weights (2), the drawn column, its weight, the draft's weight
pub const FOUND: u32 = 8;

/// The numbers in `lists` that a row needs on a core with this many tiles: the kept columns and weights, then for each tile the sum up to its end (2). Those are written from the first tile on that isn't kept.
pub const fn list(tiles: u32) -> u32 { 2 * (KEPT + tiles) }

/// Give `found` those of a row's 32 logits in a tile that have a weight, in order: (column, weight). `logit(column)`: its bits. `weight(column, bits)`. `least`: below this `order` there is no weight.
#[inline(always)]
fn weigh(logit: impl Fn(u32) -> u32, least: i32, weight: impl Fn(u32, u32) -> u32, mut found: impl FnMut(u32, u32)) {
    // Four times the code, each with its place in the tile known
    some(0, &logit, least, &weight, &mut found);
    some(8, &logit, least, &weight, &mut found);
    some(16, &logit, least, &weight, &mut found);
    some(24, &logit, least, &weight, &mut found);
}
#[inline(always)]
fn some(at: u32, logit: &impl Fn(u32) -> u32, least: i32, weight: &impl Fn(u32, u32) -> u32, found: &mut impl FnMut(u32, u32)) {
    // One after the other, as nobody waits for a load whose number isn't needed yet. Written out, as the compiler would make a loop of it.
    let x = [logit(at), logit(at + 1), logit(at + 2), logit(at + 3), logit(at + 4), logit(at + 5), logit(at + 6), logit(at + 7)];
    if !samp::any_from(&x, least) { return }
    for (i, bits) in (at..).zip(x) { let w = weight(i, bits); if w != 0 { found(i, w) } }
}

/// The weights of a row on this core
#[derive(Clone, Copy)]
pub struct Sum {
    pub all: u64,
    of_draft: u32,
    kept: u32,
    /// The first tile whose weights aren't kept
    more: u32,
    /// Where the row's numbers in `lists` start
    lists: u32,
}
/// Where a drawn token is
pub enum Place {
    /// Its column and its weight are known.
    Kept(u32, u32),
    /// In this tile, that of the weight that has this number below the tile's sum
    In(u32, u64),
}

impl Sum {
    pub const fn new(lists: u32) -> Self { Sum { all: 0, of_draft: 0, kept: 0, more: NONE, lists } }
    /// Go on with tile `tile` of the core, whose first column is `start`. `draft`: the column whose weight is asked for
    #[inline(always)]
    pub fn add(&mut self, lists: &mut impl IndexMut<u32, Output = u32>, (tile, start): (u32, u32), draft: u32, logit: impl Fn(u32) -> u32, least: i32, weight: impl Fn(u32, u32) -> u32) {
        if self.more == NONE && self.kept > KEPT - 32 { self.more = tile }
        weigh(logit, least, weight, #[inline(always)] |i, w| {
            self.all += w as u64;
            if start + i == draft { self.of_draft = w }
            if self.more == NONE {
                let at = self.lists + 2 * self.kept;
                (lists[at], lists[at + 1]) = (start + i, w);
                self.kept += 1
            }
        });
        if self.more != NONE {
            let at = self.lists + 2 * (KEPT + tile);
            (lists[at], lists[at + 1]) = (self.all as u32, (self.all >> 32) as u32)
        }
    }
    /// The token that has the number `at` below the sum
    pub fn find(&self, lists: &impl Index<u32, Output = u32>, at: u64) -> Place {
        let mut before = 0;
        for i in 0..self.kept {
            let (column, w) = (lists[self.lists + 2 * i], lists[self.lists + 2 * i + 1]);
            if before + w as u64 > at { return Place::Kept(column, w) }
            before += w as u64
        }
        let mut tile = self.more;
        loop {
            let i = self.lists + 2 * (KEPT + tile);
            let sum = lists[i] as u64 | (lists[i + 1] as u64) << 32;
            if sum > at { return Place::In(tile, at - before) }
            (before, tile) = (sum, tile + 1)
        }
    }
    /// What the core sends of the row, with the token that it drew
    pub fn found(&self, (column, weight): (u32, u32)) -> [u32; FOUND as usize] { [self.all as u32, (self.all >> 32) as u32, column, weight, self.of_draft, 0, 0, 0] }
}
/// The column in the tile, and the weight, that has the number `at` below the tile's sum. The other arguments are those of `add`.
#[inline(never)]
pub fn pick(at: u64, logit: impl Fn(u32) -> u32, least: i32, weight: impl Fn(u32, u32) -> u32) -> (u32, u32) {
    let (mut left, mut drawn) = (at, (0, 0));
    // A weight isn't 0, so once it is found nothing else is.
    weigh(logit, least, weight, |i, w| if drawn.1 == 0 { if w as u64 > left { drawn = (i, w) } else { left -= w as u64 } });
    drawn
}

/// Put row `row` of the output together from what the `cores` cores found: one of them is drawn, and its token is the card's. `first`: the card's first token
pub fn merge<const N: u32, B: Buffer<Format = Live<Fp32>, From: DataMovement>>(found: &Lines<U32, N>, cores: u32, row: u32, first: u32, drawn: Option<(Key, u32)>, out: &mut ByRows<B, Push>) {
    let at = |core, i| found.get(core, FOUND * row + i).value();
    let sum = |core| at(core, 0) as u64 | (at(core, 1) as u64) << 32;
    let all = (0..cores).map(sum).sum();
    let core = drawn.and_then(|(key, tag)| samp::pick((0..cores).map(sum), key.below(if cfg!(wrong) { tag ^ 1 } else { tag }, all)));
    let (column, weight) = core.map_or((0, 0), |(core, _)| (at(core, 2), at(core, 3)));
    let of_draft = (0..cores).map(|core| at(core, 4) as u64).sum();
    let [a, b, c] = [all, weight as u64, of_draft].map(samp::halves);
    for (i, x) in (1..).zip([samp::whole(first + column), a[0], a[1], b[0], b[1], c[0], c[1]]) { out.set(0, row, i, Element::new(f32::from_bits(x))) }
}
