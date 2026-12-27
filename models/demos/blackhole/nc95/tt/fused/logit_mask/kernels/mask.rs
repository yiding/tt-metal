// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's logit_mask in safe Rust, in place of mask.cpp and with the same logits: -inf in the columns that a row's set doesn't permit, in place. A row without a set isn't touched.
//!
//! Each core has TILES tiles of each row. Of half a row of a tile, 16 columns, nothing is done if all are permitted; it is written if none is, and else read, changed and written back, BATCH at a time.
#![forbid(unsafe_code)]
use crate::safe::*;

/// In `index`: the row has no set.
const NONE: u32 = u32::MAX;
/// Half rows that are changed together
const BATCH: usize = 128;
/// Numbers in a page of `sets`, and pages of a set
const PAGE: u32 = 512;
const PAGES: u32 = CORES * TILES / PAGE;

kernel! {
    mask
    constants { ROWS, CORES, TILES }
    buffers {
        index: Index     = 0, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1;
        bits:  Permitted = 1, Line<U32, TILES>, Reader => Reader, push ROWS, pop ROWS, depth ROWS;
        none:  Nothing   = 2, Line<Fp32, 16>, Reader => Reader, push 1, pop 1, depth 1;
        mixed: Mixed     = 3, Line<Fp32, { 16 * BATCH as u32 }>, Reader => Reader, push 1, pop 1, depth 1;
    }
    // index: each row's set. sets: one after the other. Bit c of a set's number i is column 32 * i + c
    tensors { logits: Fp32, index: Line<U32, 32>, sets: Line<U32, PAGE> }
    args { core: u32 }
}
const _: () = assert!(ROWS > 0 && ROWS <= 16 && TILES % 16 == 0 && PAGE % TILES == 0 && CORES * TILES % PAGE == 0);

fn mask(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        dm.reads(|r| r.page(b.index.tx.reserve(r), &t.index, 0)).push();
        let index = b.index.rx.wait(dm);
        let index = index.numbers(dm);
        let set = |row| Some(index.get(row).value()).filter(|set| *set != NONE);
        if (0..ROWS).all(|row| set(row).is_none()) { return }
        let first = a.core * TILES;
        dm.reads(|r| r.tiles(b.bits.tx.reserve(r), |line, row| {
            // Nobody looks at the line of a row without a set: it gets the first one.
            let set = set(row).unwrap_or(0);
            assert!(set < t.sets.pages() / PAGES);
            r.segment(line, t.sets.numbers::<TILES>(set * PAGES + first / PAGE, first % PAGE))
        })).push();
        b.none.tx.reserve(dm).numbers(|_| Element::new(f32::NEG_INFINITY)).push();
        let (bits, none) = (b.bits.rx.wait(dm), b.none.rx.wait(dm));
        let bits = bits.lines(dm);
        let mut mixed = b.mixed.tx.reserve(dm);
        let (mut places, mut permitted) = ([t.logits.half_row(first, 0, 0); BATCH], [0; BATCH]);
        let (mut row, mut tile) = (0, 0);
        while row < ROWS {
            let mut n = 0;
            // What needs no read is written on the way, until the batch is full or nothing is left.
            dm.writes(|w| while row < ROWS && n + 2 <= BATCH {
                if tile == 0 && set(row).is_none() { row += 1; continue }
                let x = bits.get(row, tile).value() ^ cfg!(wrong) as u32;
                if x != u32::MAX {
                    for half in 0..2 {
                        let x = x >> 16 * half & 0xffff;
                        if x == 0xffff { continue }
                        let place = t.logits.half_row(first + tile, row, half);
                        if x == 0 { w.half_row(&none, 0, place) } else { (places[n], permitted[n]) = (place, x); n += 1 }
                    }
                }
                tile += 1;
                if tile == TILES { (row, tile) = (row + 1, 0) }
            });
            if n == 0 { continue }
            mixed.change_half_rows(dm, &places[..n], |i, x| for (c, x) in x.iter_mut().enumerate() { if permitted[i] >> c & 1 == 0 { *x = f32::NEG_INFINITY } })
        }
    });
    k.compute(|_| {});
    k.writer(|_| {});
}
