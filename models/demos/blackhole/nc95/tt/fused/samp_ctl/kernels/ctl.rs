// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's samp_ctl in safe Rust, in place of ctl.cpp and with the same numbers in all tensors: what sampled lanes do in place of spec_ctl's decisions, right after each of them, on one core. Greedy lanes keep those.
//! `step` says which of the three it is. The law is in samp.rs.
//!
//! ACCEPT: how many of a lane's drafts are accepted, and where it goes on.
//! PICK: the draft that was drawn, and with what probability, which the next accept needs.
//! FINAL: the token after the accepted drafts, from what is left of the row's weights, or from the row after the last draft.
//!
//! One program for all three. Each reads all that it needs at once, and writes all that changed at once. A buffer that a step has no use for isn't touched: each one costs about as much as a lane's arithmetic.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/samp.rs"]
mod samp;
use samp::{from_halves, from_whole, tag, For, Key};

/// The rows of a verify. Each lane has ROWS, and a draft for each but the last one.
const ALL: u32 = LANES * ROWS;
const DRAFTS: u32 = ROWS - 1;
const ACCEPT: u32 = 0;
const PICK: u32 = 1;
const FINAL: u32 = 2;
/// Of `drafts`: how many of each lane's were picked, with this one
const PICKED: u32 = 31;
/// Of `record`, behind the rows' tokens: how many drafts each lane accepted, and the picks
const ACCEPTED: u32 = 32;
const PICKS: u32 = 48;
/// The numbers of a lane in `params`: 0 if it is greedy, the parameters (4), the seed (2)
const LANE: u32 = 16;
/// The numbers of a draft's law in `laws`: 1 if there is one, the sum of its row's weights (2), its own weight, the bits of the row's largest logit
const LAW: u32 = 8;
/// A page of one number has room for 16 in memory. The rest is written as 0.
const PAGE: u32 = 16;

/// What head_sample found on a card, a row for each of the logits': the token, the sum of the weights, the token's weight, that of the draft. The last three are `halves`.
type Drawn = Part<Fp32, ALL, 8>;
const TOKEN: u32 = 1;
const SUM: u32 = 2;
const WEIGHT: u32 = 4;
const OF_DRAFT: u32 = 6;

kernel! {
    ctl
    // EMBEDS: 1 if the cards have the embeddings, else none of the tensors for them is there
    constants { LANES, ROWS, CARDS, EMBEDS }
    buffers {
        // For a pick only the first LANES rows have data. Nothing looks at the others.
        drawn:      DrawnRows = 0, Drawn, Reader => Reader, push CARDS, pop CARDS, depth CARDS;
        // For a pick the largest logits, for the final token what was drawn from the rest of the weights
        more:       More      = 1, Drawn, Reader => Reader, push CARDS, pop CARDS, depth CARDS;
        params:     Params    = 2, Line<U32, 64>, Reader => Reader, push 1, pop 1, depth 1;
        laws:       Laws      = 3, Line<U32, 64>, Reader => Reader, push 1, pop 1, depth 1;
        drafts:     Drafts    = 4, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1;
        accepted:   Accepted  = 5, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1;
        record:     Record    = 6, Line<U32, 64>, Reader => Reader, push 1, pop 1, depth 1;
        starts:     Starts    = 7, Line<I32, 1>, Reader => Reader, push LANES, pop LANES, depth LANES;
        draft_ids:  DraftIds  = 8, Line<U32, ALL>, Reader => Reader, push 1, pop 1, depth 1;
        chain_ids:  ChainIds  = 9, Line<U32, LANES>, Reader => Reader, push 1, pop 1, depth 1;
        verify_ids: VerifyIds = 10, Line<U32, ALL>, Reader => Reader, push 1, pop 1, depth 1;
        // First the tile that says which rows the drafts go on from, then each lane's position
        made:       Made      = 11, Live<Fp32>, Reader => Reader, push 1 + LANES, pop 1 + LANES, depth 1 + LANES;
        positions:  Positions = 12, Line<I32, { PAGE * LANES }>, Reader => Reader, push 1, pop 1, depth 1;
    }
    // Lists have one tensor for each lane, or one that only some of the steps have. position: of its first row. chain: where its chain is, as a number and as a tile
    tensors {
        drawn: Fp32, more: [Fp32; 1], params: Line<U32, 64>, laws: Line<U32, 64>, drafts: Line<U32, 32>, accepted: Line<U32, 32>, record: Line<U32, 64>,
        position: [Line<I32, 1>; LANES as usize], chosen: [Fp32; LANES as usize], chain: [Line<I32, 1>; LANES as usize], chain_tile: [Fp32; LANES as usize],
        draft_ids: [Line<U32, ALL>; 1], chain_ids: [Line<U32, LANES>; 1], verify_ids: [Line<U32, ALL>; 1]
    }
    args {}
    // first_law: that of lane 0's first draft
    shared { step: u32, first_law: u32 }
}
// The first 16 rows of a tile, and the places in `params`, `laws` and `record`
const _: () = assert!(LANES > 0 && LANES <= 4 && ROWS > 1 && ALL <= 16 && LANES * DRAFTS <= 8);

type Cards<'t> = [View<'t, Drawn>; CARDS as usize];
fn sum_at(x: &View<Drawn>, row: u32, column: u32) -> u64 { from_halves([x.get(row, column).value().to_bits(), x.get(row, column + 1).value().to_bits()]) }
/// Of all cards together
fn sum(cards: &Cards, row: u32, column: u32) -> u64 { cards.iter().map(|x| sum_at(x, row, column)).sum() }
/// The token that all cards together draw in this row, and its weight: a card is drawn by its part of the sum, and has drawn its token already.
fn draw(cards: &Cards, row: u32, key: Key, tag: u32) -> (u32, u32) {
    let at = key.below(tag, sum(cards, row, SUM));
    let card = samp::pick(cards.iter().map(|x| sum_at(x, row, SUM)), at).map_or(CARDS - 1, |x| x.0);
    let x = &cards[card as usize];
    (from_whole(x.get(row, TOKEN).value().to_bits()), sum_at(x, row, WEIGHT) as u32)
}

fn ctl(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let mut made = (a.step == ACCEPT).then(|| b.made.tx.reserve(dm).by_rows());
        let (mut positions, ((drawn, more), (params, laws), (drafts, accepted, record), starts, ids)) = dm.scope(|s| {
            let reads = s.start_reads(|r| (
                (r.tiles(b.drawn.tx.reserve(r), |x, card| r.part(x, &t.drawn, card)), (a.step != ACCEPT).then(|| r.tiles(b.more.tx.reserve(r), |x, card| r.part(x, &t.more.get(0), card)))),
                (r.page(b.params.tx.reserve(r), &t.params, 0), (a.step != FINAL).then(|| r.page(b.laws.tx.reserve(r), &t.laws, 0))),
                ((a.step != FINAL).then(|| r.page(b.drafts.tx.reserve(r), &t.drafts, 0)), (a.step != PICK).then(|| r.page(b.accepted.tx.reserve(r), &t.accepted, 0)), r.page(b.record.tx.reserve(r), &t.record, 0)),
                r.tiles(b.starts.tx.reserve(r), |x, lane| if a.step == PICK { r.tile(x, &t.chain.get(lane), 0) } else { r.tile(x, &t.position.get(lane), 0) }),
                ((EMBEDS == 1 && a.step != PICK).then(|| r.page(b.draft_ids.tx.reserve(r), &t.draft_ids.get(0), 0)), (EMBEDS == 1 && a.step == PICK).then(|| r.page(b.chain_ids.tx.reserve(r), &t.chain_ids.get(0), 0)),
                    (EMBEDS == 1 && a.step != ACCEPT).then(|| r.page(b.verify_ids.tx.reserve(r), &t.verify_ids.get(0), 0))),
            ));
            if let Some(made) = &mut made {
                for row in 0..ALL { made.fill_row(0, row, Element::new(0.0)) }
                for lane in 0..LANES { made.fill_row(1 + lane, 0, Element::new(0.0)) }
            }
            ((a.step == ACCEPT).then(|| b.positions.tx.reserve(s).table(0)), reads.wait())
        });
        let (mut laws, mut drafts, mut accepted, mut record) = (laws.map(|x| x.table()), drafts.map(|x| x.table()), accepted.map(|x| x.table()), record.table());
        let (mut draft_ids, mut chain_ids, mut verify_ids) = (ids.0.map(|x| x.table()), ids.1.map(|x| x.table()), ids.2.map(|x| x.table()));
        drawn.push();
        params.push();
        starts.push();
        let (drawn, params, starts) = (b.drawn.rx.wait(dm), b.params.rx.wait(dm), b.starts.rx.wait(dm));
        let more = more.map(|x| { x.push(); b.more.rx.wait(dm) });
        let cards: Cards = core::array::from_fn(|i| drawn.view(dm, i as u32));
        let others: Option<Cards> = more.as_ref().map(|x| core::array::from_fn(|i| x.view(dm, i as u32)));
        let (params, starts) = (params.numbers(dm), starts.lines(dm));

        let sampled = Set::from_bits((0..LANES).filter(|lane| params.get(LANE * lane).value() != 0).fold(0, |set, lane| set | 1 << lane));
        // spec_ctl did all that a greedy lane needs
        if sampled.bits() == 0 { return }
        for lane in sampled.iter() {
            let (first, own, start) = (lane * ROWS, lane * DRAFTS, starts.get(lane, 0).value() as u32 + cfg!(wrong) as u32);
            let law = |draft| (a.first_law + own + draft) * LAW;
            let seed = [params.get(LANE * lane + 5).value(), params.get(LANE * lane + 6).value()];
            let key = |after| Key { seed, position: start + after + 1 };
            match a.step {
                ACCEPT => {
                    let (Some(laws), Some(drafts), Some(accepted), Some(made), Some(positions)) = (&laws, &drafts, &mut accepted, &mut made, &mut positions) else { return };
                    let keeps = |i: &u32| {
                        let (weight, all, q) = (sum(&cards, first + i, OF_DRAFT) as u32, sum(&cards, first + i, SUM), law(*i));
                        let q = (laws[q] != 0).then(|| (laws[q + 3], laws[q + 1] as u64 | (laws[q + 2] as u64) << 32)).filter(|q| q.1 != 0);
                        weight > 0 && samp::accept(key(*i).bits(tag(For::Accept, *i, 0, 0)), (weight, all), q)
                    };
                    let n = (0..DRAFTS).take_while(keeps).count() as u32;
                    for row in 0..ROWS {
                        // The token after them comes with FINAL.
                        let token = if row < n { drafts[own + row] } else { 0 };
                        record[first + row] = token;
                        if let Some(x) = &mut draft_ids { x[first + row] = token }
                    }
                    (accepted[lane], record[ACCEPTED + lane]) = (n, n);
                    made.set(0, first + n, 0, Element::new(1.0));
                    made.set(1 + lane, 0, 0, Element::new(f32::from_bits(samp::whole(start + n + 1))));
                    positions[PAGE * lane] = (start + n + 1) as i32;
                }
                PICK => {
                    let (Some(laws), Some(drafts)) = (&mut laws, &mut drafts) else { return };
                    let (n, all, (token, weight)) = (drafts[PICKED].wrapping_sub(1), sum(&cards, lane, SUM), draw(&cards, lane, key(0), tag(For::Draft, 0, 0, 0)));
                    let largest = others.as_ref().map_or([0; CARDS as usize], |x| core::array::from_fn(|i| x[i].get(lane, 0).value().to_bits()));
                    if n < DRAFTS {
                        (drafts[own + n], record[PICKS + own + n]) = (token, token);
                        for (i, x) in (law(n)..).zip([1, all as u32, (all >> 32) as u32, weight, largest[samp::largest(largest) as usize]]) { laws[i] = x }
                        if let Some(x) = &mut verify_ids { x[first + 1 + n] = token }
                    }
                    if let Some(x) = &mut chain_ids { x[lane] = token }
                }
                _ => {
                    let Some(accepted) = &accepted else { return };
                    let n = accepted[lane];
                    let rest = others.as_ref().filter(|x| n < DRAFTS && sum(x, lane, SUM) != 0);
                    let (token, _) = match rest {
                        Some(x) => draw(x, lane, key(n), tag(For::Residual, 0, 0, 0)),
                        // All accepted, or, as weights are rounded, nothing is left: from the row itself
                        None => draw(&cards, first + n.min(DRAFTS), key(n.min(DRAFTS)), tag(For::Target, n.min(DRAFTS), 0, 0)),
                    };
                    record[first + n] = token;
                    if let (Some(x), Some(y)) = (&mut draft_ids, &mut verify_ids) { (x[first + n], y[first]) = (token, token) }
                }
            }
        }
        record.done().push();
        let record = b.record.rx.wait(dm);
        let made = made.map(|x| { x.done().push(); b.made.rx.wait(dm) });
        let positions = positions.map(|x| { x.done().push(); b.positions.rx.wait(dm) });
        let accepted = accepted.filter(|_| a.step == ACCEPT).map(|x| { x.done().push(); b.accepted.rx.wait(dm) });
        let laws = laws.filter(|_| a.step == PICK).map(|x| { x.done().push(); b.laws.rx.wait(dm) });
        let drafts = drafts.filter(|_| a.step == PICK).map(|x| { x.done().push(); b.drafts.rx.wait(dm) });
        let draft_ids = draft_ids.map(|x| { x.done().push(); b.draft_ids.rx.wait(dm) });
        let chain_ids = chain_ids.map(|x| { x.done().push(); b.chain_ids.rx.wait(dm) });
        let verify_ids = verify_ids.map(|x| { x.done().push(); b.verify_ids.rx.wait(dm) });
        dm.writes(|w| {
            if let (Some(made), Some(positions)) = (&made, &positions) {
                for lane in sampled.iter() {
                    // The lanes have rows of their own, so one tile is enough for all. In a lane's tensor those of the others are always 0.
                    w.same_rows(made, 0, lane * ROWS..(lane + 1) * ROWS, &t.chosen.get(lane), 0);
                    w.same_rows(made, 1 + lane, 0..1, &t.chain_tile.get(lane), 0);
                    w.numbers_to_end(positions, PAGE * lane, &t.chain.get(lane), 0, 0);
                }
            }
            if let Some(x) = &accepted { w.page(x, &t.accepted, 0) }
            if let Some(x) = &drafts { w.page(x, &t.drafts, 0) }
            if let Some(x) = &laws { w.page(x, &t.laws, 0) }
            w.page(&record, &t.record, 0);
            if let Some(x) = &draft_ids { w.page(x, &t.draft_ids.get(0), 0) }
            if let Some(x) = &chain_ids { w.page(x, &t.chain_ids.get(0), 0) }
            if let Some(x) = &verify_ids { w.page(x, &t.verify_ids.get(0), 0) }
        });
    });
    k.compute(|_| {});
    k.writer(|_| {});
}
