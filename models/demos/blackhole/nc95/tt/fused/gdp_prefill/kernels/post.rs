// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The end of nc95's GDP for prompts, in safe Rust. It takes the place of post_reader.cpp, post_compute.cpp and post_writer.cpp with NC95_GDP_PREFILL_RUST=1. For each token t and head:
//!
//!     g   = o[3 t + 2] * silu(z[t])
//!     out = bf16(g / sqrt(sum of g^2 / 64 + EPS) * weight)
//!
//! and 0 for the tokens that don't count, whatever the inputs have there. Of o, which has three rows per token, only every third one is used: the SFPU gathers them by its transpose.
//!
//! A unit is one head's 32 tokens: a tile row of the span. The units are ordered by head, and each core has a run of them, so it reads a head's weight once.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
#[path = "../../resid/kernels/statistic.rs"]
mod statistic;
use statistic::*;

const ALL: Set = Set::from_bits(!0);
const EPS: f32 = 1e-5;

kernel! {
    post
    // WIDTH: tiles of a row of p, whose z starts at tile Z. The span's length is an argument, so that one program does all lengths on the same cores
    constants { HEADS, WIDTH, Z }
    buffers {
        // Rows 3 b to 3 b + 2 of a head, 2 tiles each
        o:      O      = 0, Fp32, Reader => Compute, push 6, pop 6, depth 18, unpack_to Dst;
        z:      Z_     = 1, Bf16, Reader => Compute, push 2, pop 2, depth 6;
        // Only the first row counts
        weight: Weight = 2, Fp32, Reader => Compute, push 2, pop 2, depth 4, unpack_to Dst;
        // g, and 1 / rms of each row in the first column
        mid:    Mid    = 3, Fp32, Compute => Compute, push 3, pop 3, depth 3, unpack_to Dst;
        out:    Out    = 4, Bf16, Compute => Writer, push 2, pop 2, depth 6;
    }
    tensors { o: Fp32, p: Bf16, weight: Fp32, out: Bf16 }
    // Units first to end - 1. rows: tile rows of the span. The last three are the same for all cores, and rust.py changes them in a program that it keeps: the span's first tile row in p and out, and the tokens of the span that count: front to real - 1
    args { first: u32, end: u32, rows: u32, row0: u32, real: u32, front: u32 }
}

fn post(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    // (head, its units first to end - 1) for each head of this core
    let heads = || (a.first / a.rows..HEADS).map(|h| (h, a.first.max(h * a.rows), a.end.min((h + 1) * a.rows))).take_while(|x| x.1 < x.2);
    k.reader(|dm| dm.scope(|s| {
        // These arguments and tensors are of one span: a program that rust.py keeps gets new tensors in each call.
        assert!(t.o.pages() == a.rows * 3 * HEADS * 2 && t.p.pages() >= (a.row0 + a.rows) * WIDTH);
        let (mut o, mut z, mut weight) = (b.o.tx.blocks(s), b.z.tx.blocks(s), b.weight.tx.blocks(s));
        // Two units are under way at any time.
        let mut before = None;
        for (h, first, end) in heads() {
            for u in first..end {
                let row = u - h * a.rows;
                let next = s.start_reads(|r| (
                    (u == first).then(|| r.pages(weight.next(r), &t.weight, |i| 2 * h + i)),
                    r.pages(o.next(r), &t.o, |i| (u * 3) * 2 + i),
                    r.pages(z.next(r), &t.p, |i| (a.row0 + row) * WIDTH + Z + 2 * h + i),
                ));
                if let Some(x) = before.replace(next) { zone!("reads"); let (w, o, z) = x.wait(); if let Some(w) = w { w.push() } o.push(); z.push() }
            }
        }
        if let Some(x) = before { let (w, o, z) = x.wait(); if let Some(w) = w { w.push() } o.push(); z.push() }
    }));
    k.compute(|c| for (h, first, end) in heads() {
        let weight = b.weight.rx.wait(c);
        for u in first..end {
            // Which of the 32 tokens count
            let row = u - h * a.rows;
            let (from, to) = (a.front.saturating_sub(32 * row), a.real.saturating_sub(32 * row));
            { zone!("gate"); gate(c, &b.o.rx.wait(&c.on), &b.z.rx.wait(&c.on), &mut b.mid.tx) }
            zone!("normalize");
            let mid = b.mid.rx.wait(&c.on);
            let block = b.out.tx.reserve(&c.on);
            c.dst.fill(c.pack.to(block), |[x0, x1, w0, w1, s], _| {
                let mut copy = c.unpack.copy();
                let [x0, x1] = copy.tiles([x0, x1], &mid, 0);
                let (w0, w1) = (copy.tile_like(w0, &weight, 0), copy.tile_like(w1, &weight, 1));
                drop(copy);
                let s = c.unpack.copy_column().tile(s, &mid, 2);
                let [x0, x1, w0, w1, s] = c.sfpu.columns(ALL, [x0, x1, w0, w1, s], normalize::<0, 2>);
                let v = c.sfpu.columns(ALL, [x0, x1, w0, w1, s], normalize::<1, 3>);
                let [x0, x1, ..] = if from > 0 || to < 32 { c.sfpu.columns(ALL, v, #[inline(always)] |v| no_other_rows(v, from, to)) } else { v };
                [x0, x1].into()
            }).push();
        }
    });
    k.writer(|dm| dm.scope(|s| {
        let mut out = b.out.rx.take(s);
        let mut before = None;
        for (h, first, end) in heads() {
            for u in first..end {
                let block = out.next(s);
                zone!("writes");
                let next = s.start_writes(|w| w.pages(block, &t.out, |i| (a.row0 + u - h * a.rows) * HEADS * 2 + 2 * h + i));
                if let Some(x) = before.replace(next) { drop(x.wait()) }
            }
        }
        if let Some(x) = before { drop(x.wait()) }
    }));
}

macro_rules! rows { ($f:ident) => { $f!(0); $f!(4); $f!(8); $f!(12); $f!(16); $f!(20); $f!(24); $f!(28); } }

/// g and the statistic of its rows. Dst has a place for each input, and the results take those that are done.
#[inline(always)]
fn gate(c: &mut Trisc, o: &Front<O>, z: &Front<Z_>, to: &mut Producer<Mid>) {
    let block = to.reserve(&c.on);
    c.dst.fill(c.pack.to(block), |[a0, a1, a2, za, b0, b1, b2, zb], _| {
        let mut copy = c.unpack.copy();
        let a = [copy.tile(a0, o, 0), copy.tile(a1, o, 2), copy.tile(a2, o, 4)];
        let b = [copy.tile(b0, o, 1), copy.tile(b1, o, 3), copy.tile(b2, o, 5)];
        drop(copy);
        let mut copy = c.unpack.copy();
        let (za, zb) = (copy.tile(za, z, 0), copy.tile(zb, z, 1));
        drop(copy);
        let mut silu = c.sfpu.silu();
        let (za, zb) = (silu.apply(za), silu.apply(zb));
        let [a0, a1, a2] = { let a = c.sfpu.columns(ALL, a, gather); c.sfpu.columns(ALL, a, in_order) };
        let [b0, b1, b2] = { let b = c.sfpu.columns(ALL, b, gather); c.sfpu.columns(ALL, b, in_order) };
        let [_, _, _, g0, _, _, s, g1] = c.sfpu.columns(ALL, [a0, a1, a2, za, b0, b1, b2, zb], products);
        let s = c.sfpu.sum_row().apply(s);
        let [s] = c.sfpu.columns(Set::from_bits(1), [s], |v| {
            macro_rules! row { ($r:literal) => { v.store::<0, $r>(as_the_fpu(inverse_root(add(mul(v.load::<vFloat, 0, $r>(), 1.0 / 64.0), EPS)))); } }
            rows!(row);
        });
        [g0, g1, s].into()
    }).push();
}
/// Rows 2, 5, 8 ... 95 of three tiles, one below the other, 4 at a time: rows 12 a + 4 b + 0..4 for a = 0..4 are four registers, whose transpose has rows 12 a + 4 b + c in register c. Of these, 3 t + 2
/// are the ones with 4 b + c = 2, 5, 8 and 11, for the tokens t = 4 a, 4 a + 1, 4 a + 2 and 4 a + 3. They go to places that nothing reads after it, but `in_order`.
#[inline(always)]
fn gather(v: &Lanes<3>) {
    macro_rules! from { ($($i:literal $r:literal),*) => { [$(v.load::<vFloat, $i, $r>()),*] } }
    // The first 16 tokens
    let ([_, _, x0, _], [_, x1, _, _]) = transpose(from!(0 0, 0 12, 0 24, 1 4), from!(0 4, 0 16, 0 28, 1 8));
    v.store::<0, 0>(x0);
    v.store::<0, 4>(x1);
    // The other 16
    let ([_, _, x0, _], [_, x1, _, _]) = transpose(from!(1 16, 1 28, 2 8, 2 20), from!(1 20, 2 0, 2 12, 2 24));
    v.store::<0, 16>(x0);
    v.store::<1, 16>(x1);
    // Tokens 4 a + 2 and 4 a + 3 of both
    let ([x2, _, _, x3], [y2, _, _, y3]) = transpose(from!(0 8, 0 20, 1 0, 1 12), from!(1 24, 2 4, 2 16, 2 28));
    v.store::<0, 8>(x2);
    v.store::<0, 12>(x3);
    v.store::<0, 24>(y2);
    v.store::<0, 28>(y3);
}
/// Register k of each half has tokens 4 a + k: back to rows, in tile 2, which is next to z.
#[inline(always)]
fn in_order(v: &Lanes<3>) {
    macro_rules! x { ($($i:literal $r:literal),*) => { [$(v.load::<vFloat, $i, $r>()),*] } }
    let ([a, b, c, d], [e, f, g, h]) = transpose(x!(0 0, 0 4, 0 8, 0 12), x!(0 16, 1 16, 0 24, 0 28));
    v.store::<2, 0>(a); v.store::<2, 4>(b); v.store::<2, 8>(c); v.store::<2, 12>(d);
    v.store::<2, 16>(e); v.store::<2, 20>(f); v.store::<2, 24>(g); v.store::<2, 28>(h);
}
/// Both columns of g in the places of z, and the sum of their squares
#[inline(always)]
fn products(v: &Lanes<8>) {
    macro_rules! row { ($r:literal) => {
        let g = mul(v.load::<vFloat, 2, $r>(), v.load::<vFloat, 3, $r>());
        v.store::<3, $r>(g);
        let h = mul(v.load::<vFloat, 6, $r>(), v.load::<vFloat, 7, $r>());
        v.store::<7, $r>(h);
        v.store::<6, $r>(add(mul(g, g), if cfg!(wrong) { mul(g, g) } else { mul(h, h) }));
    } }
    rows!(row);
}
/// Column I of the output: g, times the statistic, times the weight in place W
#[inline(always)]
fn normalize<const I: usize, const W: usize>(v: &Lanes<5>) {
    let w = first_row(v.load::<vFloat, W, 0>());
    macro_rules! row { ($r:literal) => { v.store::<I, $r>(bf16(mul(mul(v.load::<vFloat, I, $r>(), v.load::<vFloat, 4, $r>()), w))); } }
    rows!(row);
}
/// 0 in all rows but from to to - 1
#[inline(always)]
fn no_other_rows(v: &Lanes<5>, from: u32, to: u32) {
    macro_rules! row { ($r:literal) => {
        let token = iadd(row(), $r);
        let counts = and(ge(token, from), lt(token, to));
        v.store::<0, $r>(select(counts, v.load::<vFloat, 0, $r>(), 0.0));
        v.store::<1, $r>(select(counts, v.load::<vFloat, 1, $r>(), 0.0));
    } }
    rows!(row);
}
