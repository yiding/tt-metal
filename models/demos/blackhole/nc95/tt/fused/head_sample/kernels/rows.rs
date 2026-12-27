// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's head_sample in safe Rust, the form `rows` in place of reader.cpp and writer.cpp, with the same tile: for each row of the logits a token of this card, drawn by the weights of its lane's sampling parameters, with the
//! sum of the row's weights, the token's weight and that of the row's draft. A draft's row can be kept in `laws`, for residual.rs.
//!
//! Each core goes through its share of the tiles and draws one of its tokens, then one core draws one of the cores. **The random numbers belong to the shares, so another number of cores draws other tokens.**
#![forbid(unsafe_code)]
use crate::safe::*;
mod draw;
#[path = "../../kernels/samp.rs"]
mod samp;
use draw::{Place, Sum, BLOCK, FOUND, NONE};
use samp::{from_whole, tag, For, Key, Sampling, Weights};

const ALL: u32 = LANES * ROWS;
/// The most tiles that a core has
const TILES: u32 = (COLUMNS / 32).div_ceil(CORES);
/// The numbers of a lane in `params`: 0 if it is greedy, the parameters (4), the seed (2)
const LANE: u32 = 16;
/// Of `drafts`: how many of each lane's were picked
const PICKED: u32 = 31;
type Found = Line<U32, { FOUND * ALL }>;

link! {
    /// That of core i to place i
    Everything = semaphore 0 in parts { 9: Found, CORES };
}
kernel! {
    rows
    // LANES lanes of ROWS rows. PROBES: 1 if the rows but a lane's last one have a draft, of DRAFTS for each lane. CHAINS: 1 if the rows are drafts themselves. KEEPS: 1 if they are kept, too. COLUMNS: of this card
    constants { LANES, ROWS, DRAFTS, CARDS, COLUMNS, CORES, PROBES, CHAINS, KEEPS }
    buffers {
        // The rows after ALL may hold anything, and are not read
        logits: Logits = 0, Part<Fp32, ALL, 32>, Reader => Writer, push BLOCK, pop BLOCK, depth 2 * BLOCK;
        pairs:  Pairs  = 1, Part<Fp32, ALL, 1>, Writer => Writer, push CARDS, pop CARDS, depth CARDS;
        params: Params = 2, Line<U32, 64>, Writer => Writer, push 1, pop 1, depth 1;
        drafts: Drafts = 3, Line<U32, 32>, Writer => Writer, push 1, pop 1, depth 1;
        starts: Starts = 4, Line<I32, 1>, Writer => Writer, push LANES, pop LANES, depth LANES;
        first:  First  = 5, Part<Fp32, 1, 1>, Writer => Writer, push 1, pop 1, depth 1;
        lists:  Lists  = 6, Line<U32, { ALL * draw::list(TILES) }>, Writer => Writer, push 1, pop 1, depth 1;
        again:  Again  = 7, Live<Fp32>, Writer => Writer, push 1, pop 1, depth 1;
        own:    Own    = 8, Found, Writer => Writer, push 1, pop 1, depth 1;
        found:  Shares = 9, Found, Everything => Writer, push CORES, pop CORES, depth CORES;
        out:    Out    = 10, Live<Fp32>, Writer => Writer, push 1, pop 1, depth 1;
    }
    links { to: Everything, scattered by Writer: Own; all: Everything, received by Writer: Shares; }
    // pairs: the rows' largest logits, of each card. laws: there with KEEPS. tokens: the number of each column on this card. position: of each lane's first row
    tensors { logits: Fp32, pairs: Fp32, params: Line<U32, 64>, drafts: Line<U32, 32>, tokens: Fp32, position: [Line<I32, 1>; LANES as usize], out: Fp32, laws: [Fp32; 1] }
    args { core: u32, to: Places<Everything>, merges: Option<Takes<Everything>> }
    // first_law: which row of `laws` lane 0's first draft has
    shared { first_law: u32 }
}
const _: () = assert!(ALL > 0 && ALL <= 16 && LANES <= 4 && LANES * DRAFTS <= PICKED && !(PROBES == 1 && CHAINS == 1) && (KEEPS == 0 || CHAINS == 1 && ROWS == 1));

/// A row of a lane that isn't greedy
#[derive(Clone, Copy)]
struct Row { weights: Weights, key: Key, draft: u32, sum: Sum }

fn rows(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let (from, tiles) = samp::share(t.logits.pages(), CORES, a.core);
    k.reader(|dm| for block in 0..tiles.div_ceil(BLOCK) {
        // The last block can have fewer tiles: the rest of it is the last tile again, and nobody looks at that.
        dm.reads(|r| r.tiles(b.logits.tx.reserve(r), |x, i| r.part(x, &t.logits, from + (block * BLOCK + i).min(tiles - 1)))).push();
    });
    k.compute(|_| {});
    k.writer(|dm| {
        let (mut lists, (pairs, params, drafts, starts, first)) = dm.scope(|s| {
            let reads = s.start_reads(|r| (
                r.tiles(b.pairs.tx.reserve(r), |x, card| r.part(x, &t.pairs, card)),
                r.page(b.params.tx.reserve(r), &t.params, 0),
                r.page(b.drafts.tx.reserve(r), &t.drafts, 0),
                r.tiles(b.starts.tx.reserve(r), |x, lane| r.tile(x, &t.position.get(lane), 0)),
                r.part(b.first.tx.reserve(r), &t.tokens, 0),
            ));
            (b.lists.tx.reserve(s).table(0), reads.wait())
        });
        pairs.push();
        starts.push();
        first.push();
        let (pairs, starts, first) = (b.pairs.rx.wait(dm), b.starts.rx.wait(dm), b.first.rx.wait(dm));
        let (params, drafts, starts, first) = (params.numbers(dm), drafts.numbers(dm), starts.lines(dm), from_whole(first.view(dm, 0).get(0, 0).value().to_bits()));
        let cards: [_; CARDS as usize] = core::array::from_fn(|card| pairs.view(dm, card as u32));
        let mut rows: [Option<Row>; ALL as usize] = core::array::from_fn(|row| {
            let (row, lane, in_lane) = (row as u32, row as u32 / ROWS, row as u32 % ROWS);
            let param = |i| params.get(LANE * lane + i).value();
            if param(0) == 0 { return None }
            let largest = cards.each_ref().map(|x| x.get(row, 0).value().to_bits());
            // A lane's first draft is one after its position, the others are two after it: by then the position has moved on only for those before.
            let after = if CHAINS == 0 { in_lane + 1 } else if drafts.get(PICKED).value() == 0 { 1 } else { 2 };
            // On another card it is no column.
            let draft = if PROBES == 1 && in_lane < DRAFTS { drafts.get(DRAFTS * lane + in_lane).value().wrapping_sub(first) } else { NONE };
            Some(Row {
                weights: Weights::new(largest[samp::largest(largest) as usize], Sampling::of([param(1), param(2), param(3), param(4)])),
                key: Key { seed: [param(5), param(6)], position: starts.get(lane, 0).value() as u32 + after },
                draft, sum: Sum::new(row * draw::list(TILES)),
            })
        });
        for block in 0..tiles.div_ceil(BLOCK) {
            let x = { zone!("wait"); b.logits.rx.wait(dm) };
            let here = BLOCK.min(tiles - block * BLOCK);
            dm.scope(|s| {
                // The rows are written beside the search. A step has at most DRAFTS drafts; one more isn't kept.
                let n = drafts.get(PICKED).value();
                let kept = (KEEPS == 1 && n < DRAFTS).then(|| s.start_writes(|w| for lane in 0..LANES { for i in 0..here {
                    w.rows(x.rows_at::<1>(i, lane), t.laws.get(0).rows_at::<1>(from + block * BLOCK + i, a.first_law + lane * DRAFTS + n))
                } }));
                for i in 0..here {
                    let (x, tile) = (x.view(s, i), block * BLOCK + i);
                    for (row, r) in (0..).zip(&mut rows) {
                        let Some(Row { weights, draft, sum, .. }) = r else { continue };
                        sum.add(&mut lists, (tile, (from + tile) * 32), *draft, #[inline(always)] |i| x.get(row, i).value().to_bits(), weights.least, #[inline(always)] |_, x| weights.of(x));
                    }
                }
                if let Some(kept) = kept { kept.wait() }
            });
        }
        zone!("draw");
        let card = first / COLUMNS;
        let [of_core, of_card] = if CHAINS == 1 { [For::DraftCore, For::DraftCard] } else { [For::TargetCore, For::TargetCard] };
        let mut line = [Element::new(0); (FOUND * ALL) as usize];
        for (row, x) in (0..).zip(&rows) {
            let Some(Row { weights, key, sum, .. }) = x else { continue };
            let drawn = if sum.all == 0 { (0, 0) } else {
                match sum.find(&lists, key.below(tag(of_core, row % ROWS, card, a.core), sum.all)) {
                    Place::Kept(column, weight) => (column, weight),
                    Place::In(tile, at) => {
                        dm.reads(|r| r.tiles(b.again.tx.reserve(r), |x, _| r.some_rows(x, row, t.logits.rows_at::<1>(from + tile, row)))).push();
                        let x = b.again.rx.wait(dm);
                        let x = x.view(dm, 0);
                        let (column, weight) = draw::pick(at, |i| x.get(row, i).value().to_bits(), weights.least, |_, x| weights.of(x));
                        ((from + tile) * 32 + column, weight)
                    }
                }
            };
            for (i, x) in ((FOUND * row) as usize..).zip(sum.found(drawn)) { line[i] = Element::new(x) }
        }
        b.own.tx.reserve(dm).lines(|_| line).push();
        b.to.scatter(dm, &b.own.rx.wait(dm), a.to);
        let Some(takes) = a.merges else { return };
        let mut out = b.out.tx.reserve(dm).by_rows();
        for row in 0..32 { out.fill_row(0, row, Element::new(0.0)) }
        { zone!("wait for all"); b.all.receive(dm, takes).push() }
        let found = b.found.rx.wait(dm);
        for (row, x) in (0..).zip(&rows) { draw::merge(&found.lines(dm), CORES, row, first, x.map(|x| (x.key, tag(of_card, row % ROWS, card, 0))), &mut out) }
        out.done().push();
        let out = b.out.rx.wait(dm);
        dm.writes(|w| w.same_rows(&out, 0, 0..32, &t.out, 0));
    });
}
