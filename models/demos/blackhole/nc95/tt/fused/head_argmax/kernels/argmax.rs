// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's head_argmax in safe Rust, in place of reader.cpp and writer.cpp and with the same tile: for each of the ROWS first rows of the logits the largest one, and its token.
//!
//! Each core looks through its share of the tiles for the first of the largest logits, and sends what it found to the core that merges: the shares are in the order of the tokens, so the first of the
//! largest there is the first of all. That core's reader has nothing to read by then. It makes the tile of zeros and reads the card's first token before the others are done.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/samp.rs"]
mod samp;

/// Tiles that are read together
const BLOCK: u32 = 8;
/// Logits that are compared together
const SOME: u32 = 8;
const N: usize = ROWS as usize;
/// What a core found: the `order` of each row's largest logit, then their columns on this card
type Found = Line<U32, { (2 * ROWS).next_multiple_of(16) }>;

link! {
    /// That of core i to place i
    All = semaphore 0 in parts { 1: Found, CORES };
}
kernel! {
    argmax
    // At most 16 rows, the upper half of a tile
    constants { ROWS, CORES }
    buffers {
        // The rows after ROWS may hold anything, and are not read
        logits: Logits = 0, Part<Fp32, ROWS, 32>, Reader => Writer, push BLOCK, pop BLOCK, depth 2 * BLOCK;
        found:  Shares = 1, Found, All => Reader, push CORES, pop CORES, depth CORES;
        own:    Own    = 2, Found, Writer => Writer, push 1, pop 1, depth 1;
        first:  First  = 3, Part<Fp32, 1, 1>, Reader => Reader, push 1, pop 1, depth 1;
        out:    Out    = 4, Live<Fp32>, Reader => Reader, push 1, pop 1, depth 1;
    }
    links { to: All, scattered by Writer: Own; all: All, received by Reader: Shares; }
    // tokens: the number of each column on this card
    tensors { logits: Fp32, tokens: Fp32, out: Fp32 }
    args { core: u32, to: Places<All>, merges: Option<Takes<All>> }
}
const _: () = assert!(ROWS > 0 && ROWS <= 16);

fn argmax(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let (first, tiles) = samp::share(t.logits.pages(), CORES, a.core);
    k.reader(|dm| {
        for block in 0..tiles.div_ceil(BLOCK) {
            // The last block can have fewer tiles: the rest of it is the last tile again, and nobody looks at that.
            dm.reads(|r| r.tiles(b.logits.tx.reserve(r), |x, i| r.part(x, &t.logits, first + (block * BLOCK + i).min(tiles - 1)))).push();
        }
        let Some(takes) = a.merges else { return };
        dm.reads(|r| r.part(b.first.tx.reserve(r), &t.tokens, 0)).push();
        let mut out = b.out.tx.reserve(dm).by_rows();
        for row in 0..32 { out.fill_row(0, row, Element::new(0.0)) }
        { zone!("wait for all"); b.all.receive(dm, takes).push() }
        zone!("merge");
        let (found, start) = (b.found.rx.wait(dm), b.first.rx.wait(dm));
        let (found, start) = (found.lines(dm), start.view(dm, 0).get(0, 0).value());
        for row in 0..ROWS {
            let (mut most, mut from) = (found.get(0, row).value() as i32, 0);
            for i in 1..CORES { let x = found.get(i, row).value() as i32; if x > most { (most, from) = (x, i) } }
            out.set(0, row, 0, Element::new(f32::from_bits(samp::bits_of(most))));
            out.set(0, row, 1, Element::new(start + found.get(from, ROWS + row).value() as f32));
        }
        out.done().push();
        let out = b.out.rx.wait(dm);
        dm.writes(|w| w.same_rows(&out, 0, 0..32, &t.out, 0));
    });
    k.compute(|_| {});
    k.writer(|dm| {
        // No logit is below the first of these, so a row without a number has no column.
        let (mut most, mut column) = ([i32::MIN; N], [u32::MAX; N]);
        for block in 0..tiles.div_ceil(BLOCK) {
            let x = b.logits.rx.wait(dm);
            for i in 0..BLOCK.min(tiles - block * BLOCK) {
                let (x, tile) = (x.view(dm, i), first + block * BLOCK + i);
                for row in 0..ROWS { search(&x, row, tile * 32, &mut most[row as usize], &mut column[row as usize]) }
            }
        }
        b.own.tx.reserve(dm).lines(|_| {
            let mut line = [Element::new(0); 2 * N];
            for row in 0..N { (line[row], line[N + row]) = (Element::new(most[row] as u32), Element::new(column[row])) }
            line
        }).push();
        b.to.scatter(dm, &b.own.rx.wait(dm), a.to);
    });
}

/// Go on with a row's search in this tile, whose first column is column `start` of the card.
#[inline(always)]
fn search(x: &View<Part<Fp32, ROWS, 32>>, row: u32, start: u32, most: &mut i32, column: &mut u32) {
    // Four times the code, each with its place in the tile known
    compare(x, row, 0, start, most, column);
    compare(x, row, SOME, start, most, column);
    compare(x, row, 2 * SOME, start, most, column);
    compare(x, row, 3 * SOME, start, most, column);
}
/// With SOME logits, from column `at` of the tile on
#[inline(always)]
fn compare(x: &View<Part<Fp32, ROWS, 32>>, row: u32, at: u32, start: u32, most: &mut i32, column: &mut u32) {
    let get = |i| x.get(row, at + i).value().to_bits();
    // One after the other, as nobody waits for a load whose number isn't needed yet. Written out, as the compiler would make a loop of it.
    let some: [u32; SOME as usize] = [get(0), get(1), get(2), get(3), get(4), get(5), get(6), get(7)];
    // Most of the time there is nothing larger, which needs less than half of the work to see. From the largest number the next one is the smallest: then all are looked at.
    if !samp::any_from(&some, if cfg!(wrong) { *most } else { most.wrapping_add(1) }) { return }
    for (i, bits) in some.into_iter().enumerate() {
        let x = samp::order(bits);
        if if cfg!(wrong) { x >= *most } else { x > *most } { (*most, *column) = (x, start + at + i as u32) }
    }
}
