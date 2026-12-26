// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's fused residual program for prompts, in safe Rust: each core has whole row tiles, with all DT columns, so nothing goes from core to core. It takes the place of rows_reader.cpp, rows_compute.cpp and rows_writer.cpp
//! with NC95_RESID_ROWS_RUST=1, and computes the same bits. For each row tile:
//!
//!     S'_s = S_s * keep_s + (y_0 + y_1) * add_s                    for the streams s, with WRITE
//!     x    = bf16(sum of S'_s * mix_s)                             for each of READS reads
//!     out  = bf16(x / sqrt(sum of x^2 over the row / D + EPS) * weight)
//!
//! A column's tiles are all in Dst together, so each stream is unpacked once, and the SFPU computes the streams and the mixes in one go. The mixes stay in L1 as bf16 until the row's statistic is there.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
mod statistic;
use statistic::*;

/// Columns that are read together
const COLUMNS: u32 = 4;
/// What the tiles of a column need in Dst: the streams, then the parts of y, whose places the mixes get.
const Y: usize = NS as usize;
const PLACES: usize = Y + if WRITE == 1 && YP > READS { YP } else { READS } as usize;
/// A place that is there in every form, for code that a form doesn't run
const fn at(place: usize) -> usize { if place < PLACES { place } else { 0 } }
const ALL: Set = Set::from_bits(!0);
/// Tiles whose squares are added in one section, and columns of the output
const SQUARES: u32 = 6;
const OUT: u32 = 3;
const EPS: f32 = 1e-5;
const _: () = assert!(DT % COLUMNS == 0 && DT % SQUARES == 0 && DT % (OUT * COLUMNS) == 0 && READS <= 2 && READS + WRITE > 0 && YP <= 2 && (NS == 3 || NS == 1 && WRITE == 0));

kernel! {
    rows
    // NS: streams. YP: gathered parts of y. DT, RT: tiles of a row, and rows of tiles. LAST: rows of the last row tile that this step has; the others are 0 in all outputs, whatever the inputs have there
    constants { NS, WRITE, YP, READS, DT, RT, LAST }
    buffers {
        // Stream after stream
        s:      S      = 0, Fp32, Reader => Compute, push NS * COLUMNS, pop NS * COLUMNS, depth 3 * NS * COLUMNS, unpack_to Dst;
        y:      Y_     = 1, Fp32, Reader => Compute, push YP * COLUMNS, pop YP * COLUMNS, depth if WRITE == 1 { 3 * YP * COLUMNS } else { YP * COLUMNS }, unpack_to Dst;
        weight: Weight = 2, Bf16, Reader => Compute, push WEIGHTS, pop WEIGHTS, depth WEIGHTS;
        // Column after column: the 3 streams, and the mix of each read
        new:    New    = 3, Fp32, Compute => Writer, push 1, pop 3 * COLUMNS, depth if WRITE == 1 { 6 * COLUMNS } else { 3 * COLUMNS };
        mix:    Mix    = 4, Bf16, Compute => Compute, push 1, pop WEIGHTS, depth WEIGHTS;
        // 1 / rms of each row in the first column
        found:  Found  = 5, Fp32, Compute => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        out:    Out    = 6, Bf16, Compute => Writer, push OUT, pop OUT * COLUMNS, depth 2 * OUT * COLUMNS;
    }
    tensors { s: Fp32, y: Fp32, weight: [Bf16; 2], new: Fp32, out: [Bf16; 2] }
    // This core has row tiles row, row + step ..., and begins each with column `first`.
    args { row: u32, step: u32, first: u32, keep: [f32; 3], add: [f32; 3], mix0: [f32; 3], mix1: [f32; 3] }
}
const WEIGHTS: u32 = if READS > 0 { READS * DT } else { 1 };

fn rows(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    // The page of a row of tiles for the c-th column of this core
    let column = |c: u32| { let c = c + a.first; if c < DT { c } else { c - DT } };
    let mine = || (a.row..RT).step_by(a.step as usize);
    k.reader(|dm| dm.scope(|s| {
        if READS > 0 {
            s.start_reads(|r| r.tiles(b.weight.tx.reserve(r), |tile, i| r.tile(tile, &t.weight.get(i / DT), column(i % DT)))).wait().push();
        }
        let (mut to, mut to_y) = (b.s.tx.blocks(s), b.y.tx.blocks(s));
        // Two groups of columns are under way at any time.
        let mut before = None;
        for row in mine() {
            for c in (0..DT).step_by(COLUMNS as usize) {
                let page = |i: u32| (i / COLUMNS * RT + row) * DT + column(c + i % COLUMNS);
                let next = s.start_reads(|r| (r.pages(to.next(r), &t.s, page), (WRITE == 1).then(|| r.pages(to_y.next(r), &t.y, page))));
                if let Some(x) = before.replace(next) { zone!("reads"); let (x, y) = x.wait(); x.push(); if let Some(y) = y { y.push() } }
            }
        }
        if let Some(x) = before { let (x, y) = x.wait(); x.push(); if let Some(y) = y { y.push() } }
    }));
    k.compute(|c| {
        let weight = (READS > 0).then(|| b.weight.rx.wait(c));
        for row in mine() {
            let partial = LAST < 32 && row == RT - 1;
            for _ in 0..DT / COLUMNS {
                let s = { zone!("wait for reads"); b.s.rx.wait(c) };
                let y = (WRITE == 1).then(|| b.y.rx.wait(c));
                zone!("mix");
                for i in 0..COLUMNS {
                    c.dst.section(|slots: [_; PLACES]| {
                        let mut copy = c.unpack.copy();
                        let mut place = 0;
                        let v = slots.map(#[inline(always)] |to| {
                            let n = place;
                            place += 1;
                            match &y {
                                Some(y) if n >= NS && n - NS < YP => copy.tile_like(to, y, (n - NS) * COLUMNS + i),
                                // For a mix without a part of y before it: any tile
                                _ => copy.tile(to, &s, if n < NS { n * COLUMNS + i } else { i }),
                            }
                        });
                        drop(copy);
                        let v = if WRITE == 1 { c.sfpu.columns(ALL, v, #[inline(always)] |v| write(v, a.keep, a.add)) } else { v };
                        let v = if READS > 0 { c.sfpu.columns(ALL, v, #[inline(always)] |v| mix::<{ at(Y) }>(v, a.mix0)) } else { v };
                        let v = if READS > 1 { c.sfpu.columns(ALL, v, #[inline(always)] |v| mix::<{ at(Y + 1) }>(v, a.mix1)) } else { v };
                        let v = if partial { c.sfpu.columns(ALL, v, #[inline(always)] |v| {
                            macro_rules! places { ($($t:literal)*) => { $(if $t < PLACES { no_other_rows::<{ at($t) }, _>(v) })* } }
                            places!(0 1 2 3 4);
                        }) } else { v };
                        v.into()
                    }, |v| {
                        if WRITE == 1 { for v in &v[..Y] { c.pack.tile(v, b.new.tx.reserve(&c.on)).push() } }
                        for v in &v[Y..Y + READS as usize] { c.pack.tile(v, b.mix.tx.reserve(&c.on)).push() }
                    });
                }
            }
            let Some(weight) = &weight else { continue };
            let mix = b.mix.rx.wait(&c.on);
            for r in 0..READS {
                { zone!("statistic"); statistic(&mut c.dst, &mut c.unpack, &mut c.sfpu, &mut c.pack, &c.on, &mix, r, &mut b.found.tx) }
                zone!("normalize");
                let found = b.found.rx.wait(&c.on);
                for i in (0..DT).step_by(OUT as usize) {
                    let block = b.out.tx.reserve(&c.on);
                    c.dst.fill(c.pack.to(block), |[x0, x1, x2, w0, w1, w2, s], _| {
                        let mut copy = c.unpack.copy();
                        let x = [x0, x1, x2, w0, w1, w2];
                        let mut place = 0;
                        let [x0, x1, x2, w0, w1, w2] = x.map(#[inline(always)] |to| {
                            let n = place;
                            place += 1;
                            if n < OUT { copy.tile(to, &mix, (i + n) * READS + r) } else { copy.tile_like(to, weight, r * DT + i + n - OUT) }
                        });
                        drop(copy);
                        let s = c.unpack.copy_column().tile(s, &found, 0);
                        let v = c.sfpu.columns(ALL, [x0, x1, x2, w0, w1, w2, s], normalize);
                        // 0 times a negative weight is -0.
                        let [x0, x1, x2, ..] = if partial { c.sfpu.columns(ALL, v, #[inline(always)] |v| { no_other_rows::<0, _>(v); no_other_rows::<1, _>(v); no_other_rows::<2, _>(v) }) } else { v };
                        [x0, x1, x2].into()
                    }).push();
                }
            }
        }
    });
    k.writer(|dm| dm.scope(|s| {
        let (mut new, mut out) = (b.new.rx.take(s), b.out.rx.take(s));
        for row in mine() {
            if WRITE == 1 {
                let mut before = None;
                for c in (0..DT).step_by(COLUMNS as usize) {
                    let block = new.next(s);
                    zone!("write streams");
                    let next = s.start_writes(|w| w.pages(block, &t.new, |i| (i % 3 * RT + row) * DT + column(c + i / 3)));
                    if let Some(x) = before.replace(next) { drop(x.wait()) }
                }
                if let Some(x) = before { drop(x.wait()) }
            }
            for r in 0..READS {
                let to = t.out.get(r);
                let mut before = None;
                for c in (0..DT).step_by((OUT * COLUMNS) as usize) {
                    let block = out.next(s);
                    zone!("write reads");
                    let next = s.start_writes(|w| w.pages(block, &to, |i| row * DT + column(c + i)));
                    if let Some(x) = before.replace(next) { drop(x.wait()) }
                }
                if let Some(x) = before { drop(x.wait()) }
            }
        }
    }));
}

macro_rules! rows { ($f:ident) => { $f!(0); $f!(4); $f!(8); $f!(12); $f!(16); $f!(20); $f!(24); $f!(28); } }

/// 0 in the rows of place T from LAST on
#[inline(always)]
fn no_other_rows<const T: usize, const N: usize>(v: &Lanes<N>) {
    macro_rules! row { ($r:literal) => { if $r + 4 > LAST {
        let x = if $r >= LAST { splat(0.0) } else { select(lt(row(), LAST - $r), v.load::<vFloat, T, $r>(), 0.0) };
        v.store::<T, $r>(x);
    } } }
    rows!(row);
}
/// The new streams in the places of the old ones, and the sum of y's parts in that of the first one
#[inline(always)]
fn write(v: &Lanes<PLACES>, keep: [f32; 3], add_: [f32; 3]) {
    macro_rules! stream { ($s:literal) => { if $s < NS {
        let (keep, by) = (splat(keep[$s]), splat(add_[$s]));
        macro_rules! row { ($r:literal) => {
            let y = v.load::<vFloat, { at(Y) }, $r>();
            let y = if $s == 0 && YP == 2 { let y = add(y, v.load::<vFloat, { at(Y + 1) }, $r>()); v.store::<{ at(Y) }, $r>(y); y } else { y };
            v.store::<{ at($s) }, $r>(add(mul(v.load::<vFloat, { at($s) }, $r>(), keep), mul(y, by)));
        } }
        rows!(row);
    } } }
    stream!(0); stream!(1); stream!(2);
}
/// A read's mix of the streams to place TO
#[inline(always)]
fn mix<const TO: usize>(v: &Lanes<PLACES>, by: [f32; 3]) {
    let by = [splat(by[0]), splat(by[1]), splat(by[2])];
    macro_rules! row { ($r:literal) => {
        let x = mul(v.load::<vFloat, 0, $r>(), by[0]);
        let x = if NS == 3 { add(add(x, mul(v.load::<vFloat, { at(1) }, $r>(), by[1])), mul(v.load::<vFloat, { at(2) }, $r>(), by[2])) } else { x };
        v.store::<TO, $r>(if cfg!(wrong) { mul(bf16(x), 1.01) } else { bf16(x) });
    } }
    rows!(row);
}
/// Three columns of a read: mix, weight, and the statistic last
#[inline(always)]
fn normalize(v: &Lanes<7>) {
    macro_rules! row { ($r:literal) => {
        let s = v.load::<vFloat, 6, $r>();
        v.store::<0, $r>(bf16(mul(mul(v.load::<vFloat, 0, $r>(), s), v.load::<vFloat, 3, $r>())));
        v.store::<1, $r>(bf16(mul(mul(v.load::<vFloat, 1, $r>(), s), v.load::<vFloat, 4, $r>())));
        v.store::<2, $r>(bf16(mul(mul(v.load::<vFloat, 2, $r>(), s), v.load::<vFloat, 5, $r>())));
    } }
    rows!(row);
}
/// 1 / rms of each row of read r's mix: the squares are added tile by tile, then those of a row
#[inline(always)]
fn statistic(dst: &mut Dst, unpack: &mut Unpack, sfpu: &mut Sfpu, pack: &mut Pack, on: &On<Compute>, mix: &Front<Mix>, r: u32, to: &mut Producer<Found>) {
    #[inline(always)]
    fn squares<const FIRST: bool>(v: &Lanes<7>) {
        macro_rules! row { ($r:literal) => {
            let square = |x: vFloat| mul(x, x);
            let x = square(v.load::<vFloat, 1, $r>());
            let x = if FIRST { x } else { add(v.load::<vFloat, 0, $r>(), x) };
            let x = add(x, square(v.load::<vFloat, 2, $r>()));
            let x = add(x, square(v.load::<vFloat, 3, $r>()));
            let x = add(x, square(v.load::<vFloat, 4, $r>()));
            let x = add(x, square(v.load::<vFloat, 5, $r>()));
            v.store::<0, $r>(add(x, square(v.load::<vFloat, 6, $r>())));
        } }
        rows!(row);
    }
    let block = to.reserve(on);
    dst.fill(pack.to(block), |slots: [_; 7], _| {
        let mut n = 0;
        // Place 0 is for the sum. It gets a tile too, so that nothing is loaded from a place without data.
        let mut copy = unpack.copy();
        let v = slots.map(#[inline(always)] |to| { let i = if n == 0 { 0 } else { n - 1 }; n += 1; copy.tile(to, mix, i * READS + r) });
        let mut v = sfpu.columns(ALL, v, squares::<true>);
        for i in (SQUARES..DT).step_by(SQUARES as usize) {
            let mut n = 0;
            v = v.map(#[inline(always)] |x| { let x = if n == 0 { x } else { copy.tile(x.spent(), mix, (i + n - 1) * READS + r) }; n += 1; x });
            v = sfpu.columns(ALL, v, squares::<false>);
        }
        let [x, ..] = v;
        let x = sfpu.sum_row().apply(x);
        let [x] = sfpu.columns(Set::from_bits(1), [x], |v| {
            macro_rules! row { ($r:literal) => { v.store::<0, $r>(as_the_fpu(inverse_root(add(mul(v.load::<vFloat, 0, $r>(), 1.0 / (32 * DT) as f32), EPS)))); } }
            rows!(row);
        });
        x.into()
    }).push();
}
