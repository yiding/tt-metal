// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's spec_ctl in safe Rust, in place of ctl.cpp and with the same numbers in all tensors: what happens between the parts of a speculative step, on one core. `step` says which of the three it is.
//!
//! ACCEPT, after the verify's head: each row's token, how many of a lane's drafts are equal to them, and where the lane goes on.
//! PICK, after a draft's head: the draft, which goes to where the next accept and the embeddings look for it.
//! ADVANCE: the positions of the next verify.
//!
//! One program for all three, which reads all that one of them needs at once, and makes tiles of zeros while that is under way. All that changes is written at once, too.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/samp.rs"]
mod samp;

/// The rows of a verify. Each lane has ROWS, and a draft for each but the last one.
const ALL: u32 = LANES * ROWS;
const DRAFTS: u32 = ROWS - 1;
const ACCEPT: u32 = 0;
const PICK: u32 = 1;
const ADVANCE: u32 = 2;
/// Of `drafts`: how many of each lane's were picked
const PICKED: u32 = 31;
/// Of `record`, behind the rows' tokens: how many drafts each lane accepted, and the picks
const ACCEPTED: u32 = 32;
const PICKS: u32 = 48;
/// A page of one number has room for 16 in memory. The rest is written as 0.
const PAGE: u32 = 16;
/// In `ids`: the tokens of the draft's rows, of the chain's, and of the next verify's. A page in memory for each.
const DRAFT: u32 = 0;
const CHAIN: u32 = PAGE;
const VERIFY: u32 = 2 * PAGE;

kernel! {
    ctl
    // EMBEDS: 1 if the cards have the embeddings, else none of the tensors for them is there
    constants { LANES, ROWS, CARDS, EMBEDS }
    buffers {
        // For a pick only the first LANES rows have data. Nothing looks at the others.
        pairs:     Pairs     = 0, Part<Fp32, ALL, 2>, Reader => Reader, push CARDS, pop CARDS, depth CARDS;
        drafts:    Drafts    = 1, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1;
        accepted:  Accepted  = 2, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1;
        record:    Record    = 3, Line<U32, 64>, Reader => Reader, push 1, pop 1, depth 1;
        starts:    Starts    = 4, Line<I32, 1>, Reader => Reader, push LANES, pop LANES, depth LANES;
        verify:    Verify    = 5, Line<U32, ALL>, Reader => Reader, push 1, pop 1, depth 1;
        // First the tile that says which rows the drafts go on from, then each lane's positions
        made:      Made      = 6, Live<Fp32>, Reader => Reader, push 1 + LANES, pop 1 + LANES, depth 1 + LANES;
        positions: Positions = 7, Line<I32, { PAGE * ALL }>, Reader => Reader, push 1, pop 1, depth 1;
        ids:       Ids       = 8, Line<U32, { 3 * PAGE }>, Reader => Reader, push 1, pop 1, depth 1;
    }
    // Lists have one tensor for each lane. position: of its first row. chain: where its chain is, as a number and as a tile. next: as `chain`, for each row of the next verify.
    tensors {
        pairs: Fp32, drafts: Line<U32, 32>, accepted: Line<U32, 32>, record: Line<U32, 64>,
        position: [Line<I32, 1>; LANES as usize], chosen: [Fp32; LANES as usize], chain: [Line<I32, 1>; LANES as usize], chain_tile: [Fp32; LANES as usize],
        draft_ids: [Line<U32, ALL>; 1], chain_ids: [Line<U32, LANES>; 1], verify_ids: [Line<U32, ALL>; 1], next: [Line<I32, 1>; ALL as usize], next_tile: [Fp32; LANES as usize]
    }
    args {}
    // moves: a pick moves the chain on by one position
    shared { step: u32, moves: bool }
}
// The first 16 rows of a tile, and the places in `record` and `drafts`
const _: () = assert!(LANES > 0 && ROWS > 1 && ALL <= 16 && LANES * DRAFTS <= 16);

fn ctl(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let mut made = b.made.tx.reserve(dm).by_rows();
        let (mut positions, mut ids, (pairs, drafts, accepted, record, starts, verify)) = dm.scope(|s| {
            let reads = s.start_reads(|r| (
                r.tiles(b.pairs.tx.reserve(r), |x, card| r.part(x, &t.pairs, card)),
                r.page(b.drafts.tx.reserve(r), &t.drafts, 0),
                r.page(b.accepted.tx.reserve(r), &t.accepted, 0),
                r.page(b.record.tx.reserve(r), &t.record, 0),
                r.tiles(b.starts.tx.reserve(r), |x, lane| if a.step == PICK { r.tile(x, &t.chain.get(lane), 0) } else { r.tile(x, &t.position.get(lane), 0) }),
                (EMBEDS == 1).then(|| r.page(b.verify.tx.reserve(r), &t.verify_ids.get(0), 0)),
            ));
            if a.step == ACCEPT { for row in 0..ALL { made.fill_row(0, row, Element::new(0.0)) } }
            for lane in 0..LANES { for row in 0..if a.step == ADVANCE { ROWS } else { 1 } { made.fill_row(1 + lane, row, Element::new(0.0)) } }
            (b.positions.tx.reserve(s).table(0), b.ids.tx.reserve(s).table(0), reads.wait())
        });
        let (mut drafts, mut accepted, mut record) = (drafts.table(), accepted.table(), record.table());
        pairs.push();
        starts.push();
        let (pairs, starts) = (b.pairs.rx.wait(dm), b.starts.rx.wait(dm));
        let (cards, starts): ([_; CARDS as usize], _) = (core::array::from_fn(|card| pairs.view(dm, card as u32)), starts.lines(dm));
        // The token of a row: that of the card with the larger logit
        let token = |row| {
            let card = samp::largest(cards.iter().map(|x| x.get(row, 0).value().to_bits()));
            samp::from_whole(cards[card as usize].get(row, 1).value().to_bits())
        };
        // The position of a lane's row, or of its chain, which has one
        let mut goes_to = |lane, row, position: u32| {
            made.set(1 + lane, row, 0, Element::new(f32::from_bits(samp::whole(position))));
            positions[PAGE * (lane * ROWS + row)] = position as i32;
        };
        for lane in 0..LANES {
            let (first, own, start) = (lane * ROWS, lane * DRAFTS, starts.get(lane, 0).value() as u32);
            match a.step {
                ACCEPT => {
                    let mut n = 0;
                    for row in 0..ROWS {
                        let token = token(first + row);
                        (record[first + row], ids[DRAFT + first + row]) = (token, token);
                        if n == row && row < DRAFTS - cfg!(wrong) as u32 && drafts[own + row] == token { n += 1 }
                    }
                    (accepted[lane], record[ACCEPTED + lane]) = (n, n);
                    ids[VERIFY + first] = record[first + n];
                    goes_to(lane, 0, start + n + 1);
                }
                PICK => {
                    let (n, token) = (drafts[PICKED], token(lane));
                    if n < DRAFTS { (drafts[own + n], record[PICKS + own + n]) = (token, token) }
                    // Those before this one are from the accept and the picks before.
                    if let Some(x) = &verify {
                        let x = x.numbers(dm);
                        for row in 0..ROWS { ids[VERIFY + first + row] = if row == n + 1 { token } else { x.get(first + row).value() } }
                    }
                    ids[CHAIN + lane] = token;
                    goes_to(lane, 0, start + 1);
                }
                _ => for row in 0..ROWS { goes_to(lane, row, start + accepted[lane] + 1 + row) },
            }
        }
        match a.step {
            ACCEPT => {
                drafts[PICKED] = 0;
                for i in LANES..32 { accepted[i] = 0 }
                for lane in 0..LANES { made.set(0, lane * ROWS + accepted[lane], 0, Element::new(1.0)) }
            }
            PICK => drafts[PICKED] += 1,
            _ => {}
        }
        made.done().push();
        positions.done().push();
        ids.done().push();
        drafts.done().push();
        accepted.done().push();
        record.done().push();
        let (made, positions, ids) = (b.made.rx.wait(dm), b.positions.rx.wait(dm), b.ids.rx.wait(dm));
        let (drafts, accepted, record) = (b.drafts.rx.wait(dm), b.accepted.rx.wait(dm), b.record.rx.wait(dm));
        dm.writes(|w| {
            for lane in 0..LANES {
                let first = lane * ROWS;
                if a.step == ADVANCE {
                    w.same_rows(&made, 1 + lane, 0..ROWS, &t.next_tile.get(lane), 0);
                    for i in first..first + ROWS { w.numbers_to_end(&positions, PAGE * i, &t.next.get(i), 0, 0) }
                    continue
                }
                // The lanes have rows of their own, so one tile is enough for all. In a lane's tensor those of the others are always 0.
                if a.step == ACCEPT { w.same_rows(&made, 0, first..first + ROWS, &t.chosen.get(lane), 0) }
                if a.step == ACCEPT || a.moves {
                    w.same_rows(&made, 1 + lane, 0..1, &t.chain_tile.get(lane), 0);
                    w.numbers_to_end(&positions, PAGE * first, &t.chain.get(lane), 0, 0);
                }
            }
            if a.step == ADVANCE { return }
            w.page(&drafts, &t.drafts, 0);
            w.page(&record, &t.record, 0);
            if a.step == ACCEPT { w.page(&accepted, &t.accepted, 0) }
            if EMBEDS == 1 {
                if a.step == ACCEPT { w.numbers_to_end(&ids, DRAFT, &t.draft_ids.get(0), 0, 0) } else { w.numbers_to_end(&ids, CHAIN, &t.chain_ids.get(0), 0, 0) }
                w.numbers_to_end(&ids, VERIFY, &t.verify_ids.get(0), 0, 0);
            }
        });
    });
    k.compute(|_| {});
    k.writer(|_| {});
}
