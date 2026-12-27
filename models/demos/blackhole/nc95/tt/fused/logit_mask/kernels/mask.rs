// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's logit_mask in safe Rust, in place of mask.cpp and with the same logits: -inf in the columns that a row's set doesn't permit, in place. A row without a set isn't touched.
//!
//! Each core has TILES tiles of each row, and each of its two data movement cores half of them, with sets, lists and room of its own: they never change the same tile, and nobody waits for the other.
//! Of half a row of a tile, 16 columns, nothing is done if all are permitted; it is written if none is, and else read, changed and written back, BATCH at a time.
#![forbid(unsafe_code)]
use crate::safe::*;

/// In `index`: the row has no set.
const NONE: u32 = u32::MAX;
/// Half rows that a data movement core changes together
const BATCH: usize = 128;
/// Numbers in a page of `sets`, and pages of a set
const PAGE: u32 = 512;
const PAGES: u32 = CORES * TILES / PAGE;
/// Tiles of a data movement core, in each row
const MINE: u32 = TILES / 2;

kernel! {
    mask
    constants { ROWS, CORES, TILES }
    buffers {
        index0: Index0   = 0, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1;
        index1: Index1   = 1, Line<U32, 32>, Writer => Writer, push 1, pop 1, depth 1;
        bits0:  Allowed0 = 2, Line<U32, { MINE }>, Reader => Reader, push ROWS, pop ROWS, depth ROWS;
        bits1:  Allowed1 = 3, Line<U32, { MINE }>, Writer => Writer, push ROWS, pop ROWS, depth ROWS;
        none0:  None0    = 4, Line<Fp32, 16>, Reader => Reader, push 1, pop 1, depth 1;
        none1:  None1    = 5, Line<Fp32, 16>, Writer => Writer, push 1, pop 1, depth 1;
        mixed0: Mixed0   = 6, Line<Fp32, { 16 * BATCH as u32 }>, Reader => Reader, push 1, pop 1, depth 1;
        mixed1: Mixed1   = 7, Line<Fp32, { 16 * BATCH as u32 }>, Writer => Writer, push 1, pop 1, depth 1;
    }
    // index: each row's set. sets: one after the other. Bit c of a set's number i is column 32 * i + c
    tensors { logits: Fp32, index: Line<U32, 32>, sets: Line<U32, PAGE> }
    args { core: u32 }
}
const _: () = assert!(ROWS > 0 && ROWS <= 16 && MINE % 16 == 0 && TILES % 2 == 0 && PAGE % TILES == 0 && CORES * TILES % PAGE == 0);

fn mask(mut k: Kernel, b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| change(dm, b.index0, b.bits0, b.none0, b.mixed0, &t, a.core * TILES));
    k.compute(|_| {});
    k.writer(|dm| change(dm, b.index1, b.bits1, b.none1, b.mixed1, &t, a.core * TILES + MINE));
}

/// What a data movement core does: tiles `first` to `first + MINE` of each row.
#[inline(always)]
fn change<P: DataMovement, I, B, N, M>(dm: &mut Dm<P>, mut index: Ends<I>, mut bits: Ends<B>, mut none: Ends<N>, mut mixed: Ends<M>, t: &Tensors, first: u32)
where
    I: Buffer<Format = Line<U32, 32>, From = P, To = P>,
    B: Buffer<Format = Line<U32, { MINE }>, From = P, To = P>,
    N: Buffer<Format = Line<Fp32, 16>, From = P, To = P>,
    M: Buffer<Format = Line<Fp32, { 16 * BATCH as u32 }>, From = P, To = P>,
{
    dm.reads(|r| r.page(index.tx.reserve(r), &t.index, 0)).push();
    let index = index.rx.wait(dm);
    let index = index.numbers(dm);
    let set = |row| Some(index.get(row).value()).filter(|set| *set != NONE);
    if (0..ROWS).all(|row| set(row).is_none()) { return }
    dm.reads(|r| r.tiles(bits.tx.reserve(r), |line, row| {
        // Nobody looks at the line of a row without a set: it gets the first one.
        let set = set(row).unwrap_or(0);
        assert!(set < t.sets.pages() / PAGES);
        r.segment(line, t.sets.numbers::<MINE>(set * PAGES + first / PAGE, first % PAGE))
    })).push();
    none.tx.reserve(dm).numbers(|_| Element::new(f32::NEG_INFINITY)).push();
    let (bits, none) = (bits.rx.wait(dm), none.rx.wait(dm));
    let bits = bits.lines(dm);
    let bits = |row, tile| bits.get(row, tile).value() ^ cfg!(wrong) as u32;
    let mut mixed = mixed.tx.reserve(dm);
    // Two statements: as one tuple, both are made elsewhere on the stack first and then copied.
    let mut places = [t.logits.half_row(first, 0, 0); BATCH];
    let mut permitted = [0; BATCH];
    let (mut row, mut tile) = (0, 0);
    while row < ROWS {
        let mut n = 0;
        // What needs no read is written on the way, until the batch is full or nothing is left.
        dm.writes(|w| while row < ROWS && n + 2 <= BATCH {
            if tile == 0 && set(row).is_none() { row += 1; continue }
            // A loop of its own: with most sets nearly all is permitted, and then this is what takes the time.
            while tile < MINE && bits(row, tile) == u32::MAX { tile += 1 }
            if tile == MINE { (row, tile) = (row + 1, 0); continue }
            let x = bits(row, tile);
            for half in 0..2 {
                let x = x >> 16 * half & 0xffff;
                if x == 0xffff { continue }
                let place = t.logits.half_row(first + tile, row, half);
                if x == 0 { w.half_row(&none, 0, place) } else { (places[n], permitted[n]) = (place, x); n += 1 }
            }
            tile += 1
        });
        if n == 0 { continue }
        mixed.change_half_rows(dm, &places[..n], |i, x| {
            let mut permitted = permitted[i];
            for x in x { if permitted & 1 == 0 { *x = f32::NEG_INFINITY } permitted >>= 1 }
        })
    }
}
