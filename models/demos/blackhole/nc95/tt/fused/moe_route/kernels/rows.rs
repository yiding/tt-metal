// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The other half of tiles.rs: each of these cores has one row. It merges the row's 16 lists to the ten best experts of all, computes their weights, score / (sum of the ten) * scale,
//! and writes the row's part of the outputs. So a row's result can't depend on its place, or on the other rows.
//!
//! REMAP: with the expert cache. The experts' slots come from a row of its table, and the row's part of the host's record is written too, with the row of the down projection.
#![forbid(unsafe_code)]
use crate::safe::*;
mod links;
use links::*;

/// Numbers of slots, ten for each row
const SLOTS: u32 = ROWS * TOP;
/// The words of the record: all experts, all weights, and the rows of the down projection with 16 numbers of 2 bytes in 8 words
const WORDS: u32 = (2 * SLOTS + ROWS * LAT * 16).next_multiple_of(8);
/// Not in the cache
const NONE: u32 = 0xffff;

arguments! {
    /// Who sends this row's lists.
    enum From { Readers(Takes<ByReaders>), Writers(Takes<ByWriters>) }
}
kernel! {
    route_rows
    // LOCAL: the experts of this card. SCALE: the bits of a float. LAT: tiles of the down projection. RECORD: words of the record's page. TABLE: entries of a row of the table.
    // The last four are only for REMAP.
    constants { ROWS, LOCAL, SCALE, REMAP, LAT, RECORD, TABLE }
    buffers {
        lists:   Lists   = 16, TenBest, ByReaders => Reader, push TILES, pop TILES, depth TILES;
        lists2:  Lists2  = 17, TenBest, ByWriters => Reader, push TILES, pop TILES, depth TILES;
        // One number in each of the first ten rows
        scores:  Scores  = 0, Live<Fp32>, Reader => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        weights: Weights = 1, Live<Fp32>, Compute => Writer, push 1, pop 1, depth 1;
        // The experts, from the place on that fits their place in the record
        best:    Best    = 2, Line<U32, 16>, Reader => Writer, push 1, pop 1, depth 1;
        first:   First   = 3, Line<U32, 8>, Writer => Writer, push 1, pop 1, depth 1;
        table:   Table   = 4, Line<U16, TABLE>, Writer => Writer, push 1, pop 1, depth 1;
        // The outputs' part of this row
        ids:     Ids     = 5, Line<U16, 64>, Writer => Writer, push 1, pop 1, depth 1;
        slots:   Slots   = 6, Live<Fp32>, Writer => Writer, push 2, pop 2, depth 2;
        shares:  Shares  = 7, Line<U32, 16>, Writer => Writer, push 1, pop 1, depth 1;
        lat:     Lat     = 8, Live<Bf16>, Reader => Reader, push LAT, pop LAT, depth LAT;
    }
    links { by_readers: ByReaders, received by Reader: Lists; by_writers: ByWriters, received by Reader: Lists2; }
    tensors { first: Line<U32, 8>, table: Line<U16, TABLE>, lat: Bf16, ids: Line<U16, SLOTS>, weights: Fp32, record: Line<U32, RECORD> }
    // entry: the row of the table
    args { row: u32, entry: u32, from: From }
}

fn route_rows(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let row = a.row;
    // This row's slots, and up to where it fills the outputs' last pages with zeros
    let (slot, last) = (row * TOP, row == ROWS - 1);

    k.reader(|dm| {
        if REMAP == 1 {
            zone!("lat");
            dm.reads(|r| r.tiles(b.lat.tx.reserve(r), |x, i| r.some_rows(x, row % 16, t.lat.rows_at::<1>(i, row)))).push();
            let lat = b.lat.rx.wait(dm);
            dm.writes(|w| for i in 0..LAT { w.row_bits(&lat, (i, row % 16), &t.record, 0, 2 * SLOTS + (row * LAT + i) * 16) });
        }
        let lists = { zone!("receive"); match a.from {
            From::Readers(takes) => { b.by_readers.receive(dm, takes).push(); OneOf::a(b.lists.rx.wait(dm)) }
            From::Writers(takes) => { b.by_writers.receive(dm, takes).push(); OneOf::b(b.lists2.rx.wait(dm)) }
        } };
        zone!("merge");
        let lists = lists.lines(dm);
        let picks = merge(&lists);
        let mut scores = b.scores.tx.reserve(dm).by_rows();
        for (i, &(tile, at)) in picks.iter().enumerate() { scores.set(0, i as u32, 0, Element::new(f32::from_bits(lists.get(tile, 2 * TOP + at).value()))) }
        scores.done().push();
        let start = slot % 4;
        b.best.tx.reserve(dm).lines(|_| {
            let mut line = [Element::new(0); 16];
            for (i, &(tile, at)) in picks.iter().enumerate() { line[start as usize + i] = lists.get(tile, TOP + at) }
            line
        }).push();
    });
    k.compute(|c| {
        let scores = { zone!("wait for scores"); b.scores.rx.wait(c) };
        zone!("weights");
        c.dst.section(|[x]| {
            let x = c.unpack.copy().tile(x, &scores, 0);
            c.sfpu.columns(Set::from_bits(1), [x], shares).into()
        }, |[x]| c.pack.tile(x, b.weights.tx.reserve(&c.on))).push();
    });
    k.writer(|dm| {
        { zone!("table"); if REMAP == 1 { dm.reads(|r| r.page(b.table.tx.reserve(r), &t.table, a.entry)).push() } else {
            dm.reads(|r| r.page(b.first.tx.reserve(r), &t.first, 0)).push()
        } }
        // Zeros in all of the rows that this core writes
        let end = if last { SLOTS.next_multiple_of(32) } else { slot + TOP };
        let page = slot / 32;
        let mut slots = b.slots.tx.reserve(dm).by_rows();
        { zone!("zeros"); for s in slot..end { slots.fill_row(s / 32 - page, s % 32, Element::new(0.0)) } }
        let best = { zone!("wait for experts"); b.best.rx.wait(dm) };
        let (start, best_) = (slot % 4, best.numbers(dm));
        // The slot of each expert on this card, or NONE
        let ids: [u32; N] = if REMAP == 1 {
            let table = b.table.rx.wait(dm);
            let table = table.numbers(dm);
            core::array::from_fn(|i| table.get(best_.get(start + i as u32).value()).value())
        } else {
            let first = b.first.rx.wait(dm);
            let first = first.numbers(dm).get(0).value();
            core::array::from_fn(|i| { let x = best_.get(start + i as u32).value().wrapping_sub(first); if x < LOCAL { x } else { NONE } })
        };
        let at = slot % 8;
        b.ids.tx.reserve(dm).lines(|_| { let mut line = [Element::new(0); 32]; for (i, &x) in ids.iter().enumerate() { if x != NONE { line[at as usize + i] = Element::new(x) } } line }).push();
        let weights = { zone!("wait for weights"); b.weights.rx.wait(dm) };
        zone!("write");
        let weights = weights.view(dm, 0);
        let weights: [f32; N] = core::array::from_fn(|i| weights.get(i as u32, 0).value());
        for i in 0..TOP { if ids[i as usize] != NONE { let s = slot + i; slots.set(s / 32 - page, s % 32, 0, Element::new(weights[i as usize])) } }
        slots.done().push();
        if REMAP == 1 {
            // The last four are 0, for the end of the record.
            b.shares.tx.reserve(dm).lines(|_| { let mut line = [Element::new(0); 16]; for (i, x) in weights.iter().enumerate() { line[(SLOTS + slot) as usize % 4 + i] = Element::new(x.to_bits()) } line }).push();
        }
        let (ids, slots, shares) = (b.ids.rx.wait(dm), b.slots.rx.wait(dm), if REMAP == 1 { Some(b.shares.rx.wait(dm)) } else { None });
        dm.writes(|w| {
            if last { w.numbers_to_end(&ids, at, &t.ids, 0, slot) } else { w.numbers(&ids, at..at + TOP, &t.ids, 0, slot) }
            let middle = Ord::min(end, (page + 1) * 32);
            w.same_rows(&slots, 0, slot % 32..slot % 32 + (middle - slot), &t.weights, page);
            if SLOTS > 32 && end > middle { w.same_rows(&slots, 1, 0..end - middle, &t.weights, page + 1) } // SLOTS > 32: known when compiling, so 1 and 3 rows have no code for a second page
            if let Some(shares) = &shares {
                w.numbers(&best, start..start + TOP, &t.record, 0, slot);
                let start = (SLOTS + slot) % 4;
                w.numbers(shares, start..start + TOP, &t.record, 0, SLOTS + slot);
                if last && WORDS > 2 * SLOTS + ROWS * LAT * 16 { w.numbers(shares, 12..16, &t.record, 0, WORDS - 4) }
            }
        });
    });
}

/// The ten best of 16 lists, the best first, as (list, place in it). Of equal keys the first list's goes first, as it has the lower experts.
#[inline(always)]
fn merge(lists: &Lines<U32, 32>) -> [(u32, u32); N] {
    let mut heads: [u32; TILES as usize] = core::array::from_fn(#[inline(always)] |i| lists.get(i as u32, 0).value());
    let mut at = [0; TILES as usize];
    core::array::from_fn(|_| {
        let (mut best, mut key) = (0, heads[0]);
        for (i, &x) in heads.iter().enumerate().skip(1) { if if cfg!(wrong) { x >= key } else { x > key } { (best, key) = (i, x) } }
        let place = at[best];
        // No key is below 0, and there are more than ten.
        heads[best] = if place + 1 < TOP { at[best] += 1; lists.get(best as u32, place + 1).value() } else { 0 };
        (best as u32, place)
    })
}

/// x / (sum of x) * scale, for the ten numbers in rows 0 to 9
#[inline(always)]
fn shares(v: &Lanes<1>) {
    use sfpu::*;
    let (a, b, c) = (v.load::<vFloat, 0, 0>(), v.load::<vFloat, 0, 4>(), select(lt(row(), 2), v.load::<vFloat, 0, 8>(), 0.0));
    let x = add(add(a, b), c);
    // Row i of the sums is in all rows of result i.
    let ([p, q, r, s], _) = transpose([x, x, x, x], [x, x, x, x]);
    let factor = div(splat(f32::from_bits(SCALE)), add(add(p, q), add(r, s)));
    v.store::<0, 0>(mul(v.load::<vFloat, 0, 0>(), factor));
    v.store::<0, 4>(mul(v.load::<vFloat, 0, 4>(), factor));
    v.store::<0, 8>(mul(v.load::<vFloat, 0, 8>(), factor));
}
