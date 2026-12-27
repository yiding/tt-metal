// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's head_sample in safe Rust, the form `residual` in place of reader.cpp and writer.cpp, with the same tile: for each lane with a rejected draft a token of this card, drawn by what is left of the weights of the draft's
//! row, max(0, p - q), where q is the law that drew the draft. A draft without a law only loses its own weight.
//!
//! The lanes come one after the other. Of each only the row of the rejected draft is read, and the draft's law only if there is one: else its row in `laws` holds nothing.
//! The shares of the cores are those of rows.rs, and as there **the random numbers belong to them**.
#![forbid(unsafe_code)]
use crate::safe::*;
mod draw;
#[path = "../../kernels/samp.rs"]
mod samp;
use draw::{Place, Sum, BLOCK, FOUND, NONE};
use samp::{from_halves, from_whole, tag, For, Key, Left, Sampling, Weights};

const ALL: u32 = LANES * ROWS;
/// Each of a lane's rows but the last one has a draft.
const DRAFTS: u32 = ROWS - 1;
/// The most tiles that a core has
const TILES: u32 = (COLUMNS / 32).div_ceil(CORES);
/// The numbers of a lane in `params`: 0 if it is greedy, the parameters (4), the seed (2)
const LANE: u32 = 16;
/// The numbers of a draft in `slots`: 1 if it has a law, the sum of its row's weights (2), its own weight, the bits of the row's largest logit
const SLOT: u32 = 8;
/// In a row of `stats`: where the sum of the weights is
const SUM: u32 = 2;
type Found = Line<U32, { FOUND * LANES }>;

link! {
    /// That of core i to place i
    Everything = semaphore 0 in parts { 14: Found, CORES };
}
kernel! {
    residual
    // LANES lanes of ROWS rows. COLUMNS: of this card
    constants { LANES, ROWS, CARDS, COLUMNS, CORES }
    buffers {
        // Each tile has one row.
        logits:   Logits   = 0, Live<Fp32>, Reader => Writer, push BLOCK, pop BLOCK, depth 2 * BLOCK;
        laws:     Laws     = 1, Live<Fp32>, Reader => Writer, push BLOCK, pop BLOCK, depth 2 * BLOCK;
        params:   Params   = 2, Line<U32, 64>, Reader => Reader, push 1, pop 1, depth 1, also params2: Params2 = 3 => Writer, pop 1;
        accepted: Accepted = 4, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1, also accepted2: Accepted2 = 5 => Writer, pop 1;
        slots:    Slots    = 6, Line<U32, 64>, Reader => Reader, push 1, pop 1, depth 1, also slots2: Slots2 = 7 => Writer, pop 1;
        // The largest logits, then the sums, of each card
        rows:     Rows     = 8, Part<Fp32, ALL, 4>, Writer => Writer, push 2 * CARDS, pop 2 * CARDS, depth 2 * CARDS;
        drafts:   Drafts   = 9, Line<U32, 32>, Writer => Writer, push 1, pop 1, depth 1;
        starts:   Starts   = 10, Line<I32, 1>, Writer => Writer, push LANES, pop LANES, depth LANES;
        first:    First    = 11, Part<Fp32, 1, 1>, Writer => Writer, push 1, pop 1, depth 1;
        lists:    Lists    = 12, Line<U32, { draw::list(TILES) }>, Writer => Writer, push 1, pop 1, depth 1;
        own:      Own      = 13, Found, Writer => Writer, push 1, pop 1, depth 1;
        found:    Shares   = 14, Found, Everything => Writer, push CORES, pop CORES, depth CORES;
        out:      Out      = 15, Live<Fp32>, Writer => Writer, push 1, pop 1, depth 1;
        // A row of the logits and one of the laws
        again:    Again    = 16, Live<Fp32>, Writer => Writer, push 2, pop 2, depth 2;
    }
    links { to: Everything, scattered by Writer: Own; all: Everything, received by Writer: Shares; }
    // pairs: the rows' largest logits, of each card. stats: what rows.rs found, of each card. tokens: the number of each column on this card. position: of each lane's first row
    tensors {
        logits: Fp32, laws: Fp32, params: Line<U32, 64>, accepted: Line<U32, 32>, slots: Line<U32, 64>, pairs: Fp32, stats: Fp32, drafts: Line<U32, 32>, tokens: Fp32,
        position: [Line<I32, 1>; LANES as usize], out: Fp32
    }
    args { core: u32, to: Places<Everything>, merges: Option<Takes<Everything>> }
    // first_law: which row of `laws`, and which slot, lane 0's first draft has
    shared { first_law: u32 }
}
const _: () = assert!(LANES > 0 && LANES <= 4 && ROWS > 1 && ALL <= 16 && LANES * DRAFTS <= 8);

/// A lane's rejected draft: how many before it were accepted, and its slot if it has a law
#[derive(Clone, Copy)]
struct Rejected { after: u32, law: Option<u32> }
/// None for a greedy lane, and if all were accepted. The reader and the writer both ask, and get the same.
fn rejected(params: &Numbers<U32, 64>, accepted: &Numbers<U32, 32>, slots: &Numbers<U32, 64>, first_law: u32, lane: u32) -> Option<Rejected> {
    let after = accepted.get(lane).value();
    if params.get(LANE * lane).value() == 0 || after >= DRAFTS { return None }
    let slot = first_law + lane * DRAFTS + after;
    Some(Rejected { after, law: (slots.get(SLOT * slot).value() != 0).then_some(slot) })
}

/// The weights of the row of a rejected draft
struct Remaining { p: Weights, draft: u32, law: Option<(Weights, Left)> }
impl Remaining {
    /// What is left of a column's weight, which has these bits in the logits, and those that `of_law` gives in the draft's law
    #[inline(always)]
    fn of(&self, column: u32, bits: u32, of_law: impl FnOnce() -> u32) -> u32 {
        let p = self.p.of(bits);
        if p == 0 { return 0 }
        match &self.law { Some((q, left)) => left.of(p, q.of_any(of_law())), None => if column == self.draft { 0 } else { p } }
    }
}

fn residual(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let (from, tiles) = samp::share(t.logits.pages(), CORES, a.core);
    k.reader(|dm| {
        let (x, y, z) = dm.reads(|r| (r.page(b.params.tx.reserve(r), &t.params, 0), r.page(b.accepted.tx.reserve(r), &t.accepted, 0), r.page(b.slots.tx.reserve(r), &t.slots, 0)));
        x.push();
        y.push();
        z.push();
        let (params, accepted, slots) = (b.params.rx.wait(dm), b.accepted.rx.wait(dm), b.slots.rx.wait(dm));
        for lane in 0..LANES {
            let Some(Rejected { after, law }) = rejected(&params.numbers(dm), &accepted.numbers(dm), &slots.numbers(dm), a.first_law, lane) else { continue };
            let row = lane * ROWS + after;
            for block in 0..tiles.div_ceil(BLOCK) {
                // The last block can have fewer tiles: the rest of it is the last tile again, and nobody looks at that.
                let page = |i: u32| from + (block * BLOCK + i).min(tiles - 1);
                let (x, y) = dm.reads(|r| (
                    r.tiles(b.logits.tx.reserve(r), |x, i| r.some_rows(x, row, t.logits.rows_at::<1>(page(i), row))),
                    law.map(|law| r.tiles(b.laws.tx.reserve(r), |x, i| r.some_rows(x, law, t.laws.rows_at::<1>(page(i), law)))),
                ));
                x.push();
                if let Some(y) = y { y.push() }
            }
        }
    });
    k.compute(|_| {});
    k.writer(|dm| {
        let (mut lists, (rows, drafts, starts, first)) = dm.scope(|s| {
            let reads = s.start_reads(|r| (
                r.tiles(b.rows.tx.reserve(r), |x, i| if i < CARDS { r.part(x, &t.pairs, i) } else { r.part(x, &t.stats, i - CARDS) }),
                r.page(b.drafts.tx.reserve(r), &t.drafts, 0),
                r.tiles(b.starts.tx.reserve(r), |x, lane| r.tile(x, &t.position.get(lane), 0)),
                r.part(b.first.tx.reserve(r), &t.tokens, 0),
            ));
            (b.lists.tx.reserve(s).table(0), reads.wait())
        });
        rows.push();
        starts.push();
        first.push();
        let (rows, starts, first) = (b.rows.rx.wait(dm), b.starts.rx.wait(dm), b.first.rx.wait(dm));
        let (drafts, starts, first) = (drafts.numbers(dm), starts.lines(dm), from_whole(first.view(dm, 0).get(0, 0).value().to_bits()));
        let (params, accepted, slots) = (b.params2.rx.wait(dm), b.accepted2.rx.wait(dm), b.slots2.rx.wait(dm));
        let (params, accepted, slots) = (params.numbers(dm), accepted.numbers(dm), slots.numbers(dm));
        let card = first / COLUMNS;
        let mut keys = [None; LANES as usize];
        let mut line = [Element::new(0); (FOUND * LANES) as usize];
        for lane in 0..LANES {
            let Some(Rejected { after, law }) = rejected(&params, &accepted, &slots, a.first_law, lane) else { continue };
            let param = |i| params.get(LANE * lane + i).value();
            let (row, sampling) = (lane * ROWS + after, Sampling::of([param(1), param(2), param(3), param(4)]));
            let key = Key { seed: [param(5), param(6)], position: starts.get(lane, 0).value() as u32 + after + 1 };
            keys[lane as usize] = Some(key);
            let largest: [u32; CARDS as usize] = core::array::from_fn(|i| rows.view(dm, i as u32).get(row, 0).value().to_bits());
            let p = Weights::new(largest[samp::largest(largest) as usize], sampling);
            // On another card it is no column.
            let draft = drafts.get(DRAFTS * lane + after).value().wrapping_sub(first);
            let of_the_law = law.map(|slot| {
                let slot = |i| slots.get(SLOT * slot + i).value();
                let of_card = |i| { let x = rows.view(dm, CARDS + i); from_halves([x.get(row, SUM).value().to_bits(), x.get(row, SUM + 1).value().to_bits()]) };
                (Weights::new(slot(4), sampling), Left::new((0..CARDS).map(of_card).sum(), slot(1) as u64 | (slot(2) as u64) << 32))
            });
            let left = Remaining { p, draft, law: of_the_law };
            let mut sum = Sum::new(0);
            for block in 0..tiles.div_ceil(BLOCK) {
                let x = { zone!("wait"); b.logits.rx.wait(dm) };
                let y = law.map(|_| b.laws.rx.wait(dm));
                for i in 0..BLOCK.min(tiles - block * BLOCK) {
                    let tile = block * BLOCK + i;
                    let (start, x, y) = ((from + tile) * 32, x.view(dm, i), y.as_ref().map(|y| y.view(dm, i)));
                    // Whether there is a law is asked once for each tile, not for each column.
                    if let (Some((q, left)), Some(y), Some(law)) = (&left.law, &y, law) {
                        sum.add(&mut lists, (tile, start), NONE, #[inline(always)] |i| x.get(row, i).value().to_bits(), p.least, #[inline(always)] |i, bits| { let p = p.of(bits); if p == 0 { 0 } else { left.of(p, q.of_any(y.get(law, i).value().to_bits())) } });
                    } else {
                        sum.add(&mut lists, (tile, start), NONE, #[inline(always)] |i| x.get(row, i).value().to_bits(), p.least, #[inline(always)] |i, bits| if start + i == draft { 0 } else { p.of(bits) });
                    }
                }
            }
            if sum.all == 0 { continue }
            let drawn = match sum.find(&lists, key.below(tag(For::ResidualCore, 0, card, a.core), sum.all)) {
                Place::Kept(column, weight) => (column, weight),
                Place::In(tile, at) => {
                    let start = (from + tile) * 32;
                    // Without a law the second tile gets the logits, too.
                    dm.reads(|r| r.tiles(b.again.tx.reserve(r), |x, i| match law {
                        Some(law) if i == 1 => r.some_rows(x, law, t.laws.rows_at::<1>(from + tile, law)),
                        _ => r.some_rows(x, row, t.logits.rows_at::<1>(from + tile, row)),
                    })).push();
                    let x = b.again.rx.wait(dm);
                    let (x, y) = (x.view(dm, 0), x.view(dm, 1));
                    let (column, weight) = draw::pick(at, |i| x.get(row, i).value().to_bits(), p.least, |i, bits| left.of(start + i, bits, || y.get(law.unwrap_or(row), i).value().to_bits()));
                    (start + column, weight)
                }
            };
            for (i, x) in ((FOUND * lane) as usize..).zip(sum.found(drawn)) { line[i] = Element::new(x) }
        }
        b.own.tx.reserve(dm).lines(|_| line).push();
        b.to.scatter(dm, &b.own.rx.wait(dm), a.to);
        let Some(takes) = a.merges else { return };
        let mut out = b.out.tx.reserve(dm).by_rows();
        for row in 0..32 { out.fill_row(0, row, Element::new(0.0)) }
        { zone!("wait for all"); b.all.receive(dm, takes).push() }
        let found = b.found.rx.wait(dm);
        for (lane, key) in (0..).zip(keys) { draw::merge(&found.lines(dm), CORES, lane, first, key.map(|key| (key, tag(For::ResidualCard, 0, card, 0))), &mut out) }
        out.done().push();
        let out = b.out.rx.wait(dm);
        dm.writes(|w| w.same_rows(&out, 0, 0..32, &t.out, 0));
    });
}
