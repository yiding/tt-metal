// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's fused residual program for a step (1 to 16 rows), in safe Rust: K tiles of the hidden on each core, and one more core that adds the squares of all (summer.rs).
//! With y and x the sums of their gathered parts, each of them + z * by if there is a z:
//!
//!     S'_s = S_s * keep_s + y * add_s         for the streams s, with WRITE
//!     S'   = x + a                            for the one stream, with FOLD
//!     x    = (part 0 + extra) + part 1        for the one stream, if its parts have a page for each row and the step has an `extra`
//!     m    = bf16(sum of S'_s * mix_s)        for each of READS reads; of S or x if there is no S'
//!     out  = bf16(m / sqrt(sum of m^2 over the hidden / its size + EPS) * weight)
//!
//! Rows that this step doesn't have are 0 in all outputs, whatever the inputs have there.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
mod sums;
mod norm;
#[path = "../../kernels/ar_pages.rs"]
mod ar_pages;
use {norm::{check_rows, live, live_columns, send, ALL, GROUPS, TOP}, sums::*};

pub const TILES: u32 = K;
/// Tiles in Dst for one tile of the hidden: the streams or their parts, then the parts of y or a or extra, then z. The results take the first places: the streams, then the mixes.
const STREAMS: u32 = NS * SP;
/// There is room for `extra` in this form. Whether a call has one is an argument, `with_extra`, so that both are one program.
const EXTRA: u32 = LINES & 1;
const Z_: usize = (STREAMS + WRITE * YP + FOLD + EXTRA) as usize;
const INPUTS: u32 = Z_ as u32 + Z;
const MIX: usize = NS as usize;
const PLACES: usize = if INPUTS > NS + READS { INPUTS } else { NS + READS } as usize;
/// A place that is there in every form, for code that a form doesn't run
const fn at(place: usize) -> usize { if place < PLACES { place } else { 0 } }
/// Streams that are written
const NEW: u32 = 3 * WRITE + KEEP;
const READS_: usize = READS as usize;
const SUMS: usize = READS_ + GROUPS;
const NORMS: usize = 2 * READS_ + 1;
const _: () = assert!((NS == 3 && SP == 1 || NS == 1 && WRITE == 0) && SP >= 1 && SP <= 2 && YP >= 1 && YP <= 2 && READS >= 1 && READS <= 2 && WRITE + FOLD <= 1 && KEEP <= FOLD && Z <= WRITE + FOLD && LINES < 8 && LINES & 5 != 5 && (LINES & 2 == 0 || WRITE == 1) && (EXTRA == 0 || SP == 2 && FOLD == 0));

kernel! {
    step
    // NS: streams. SP, YP: gathered parts of the one stream and of y. LINES: how these parts come if not in tiles: 1: those of S with a page for each row, and `extra`, of which only part 0 is read, 2: those of y in ar_pages, 4: those of S in ar_pages. FOURS: groups of 4 rows, see norm.rs. SHARD: bit r: write read r twice. SIZE: of the hidden
    constants { K, NS, SP, YP, WRITE, FOLD, KEEP, Z, READS, FOURS, LINES, SHARD, SIZE }
    buffers {
        // All K tiles of the first place in Dst, then of the second
        x:      X      = 0, Live<Fp32>, Reader => Compute, push INPUTS * K, pop INPUTS * K, depth INPUTS * K, unpack_to Dst;
        weight: Weight = 1, Live<Fp32>, Reader => Compute, push READS * K, pop READS * K, depth READS * K, unpack_to Dst;
        // The sums of the squares, as in norm.rs
        part:   Part_  = 2, Fp32, Compute => Writer, push 1, pop 1, depth 1;
        line:   Line_  = 3, Line<Fp32, 32>, Writer => Writer, push 1, pop 1, depth 1;
        // Tile after tile of the hidden: its streams, its reads
        new:    New    = 4, Fp32, Compute => Writer, push 1, pop NEW_TILES, depth NEW_TILES;
        mix:    Mix    = 5, Bf16, Compute => Compute, push 1, pop READS * K, depth READS * K;
        out:    Out    = 6, Bf16, Compute => Writer, push 1, pop READS * K, depth READS * K;
        found:  Found  = 24, Fp32, Statistics => Compute, push 1, pop 1, depth 1, unpack_to Dst;
    }
    links { statistic: Statistics, received by Reader: Found; }
    tensors { s: Fp32, s_lines: Line<Fp32, SIZE>, s_pages: ar_pages::Parts, extra: Line<Fp32, SIZE>, y: Fp32, y_pages: ar_pages::Parts, a: Fp32, z: Fp32, weight: [Fp32; 2], sums: Line<Fp32, PAGE>, new: Fp32, out: [Bf16; 2], shard: [Bf16; 2] }
    // core: which one of the hidden's
    args { core: u32, added: Raise<ADDED>, keep: [f32; 3], add: [f32; 3], mix0: [f32; 3], mix1: [f32; 3], by: f32 }
    // rows: that this step has. with_extra: 0 or 1; if 0, nothing reads `extra`
    shared { rows: u32, with_extra: u32 }
}
const NEW_TILES: u32 = if NEW > 0 { NEW * K } else { 1 };
/// Tiles of a row of the hidden
const WIDTH: u32 = SIZE / 32;

fn step(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let first = a.core * K;
    k.reader(|dm| {
        check_rows(a.rows);
        let (x, weight) = (b.x.tx.reserve(dm), b.weight.tx.reserve(dm));
        // These stop if the pages have another number of rows. The rows of a tile from there on are old: `live` and `no_other_rows` make them 0 in all that leaves this kernel.
        let s_pages = if LINES & 4 != 0 { Some(t.s_pages.of_rows(a.rows)) } else { None };
        let y_pages = if LINES & 2 != 0 { Some(t.y_pages.of_rows(a.rows)) } else { None };
        dm.scope(|s| {
            let x = s.start_reads(|r| r.tiles(x, |tile, i| {
                let (place, column) = (i / K, first + i % K);
                // A row-major page is one row of one part.
                macro_rules! lines { ($t:expr, $part:expr) => { r.segments(tile, 0..a.rows, |row| $t.numbers::<32>($part * a.rows + row, 32 * column)) } }
                macro_rules! tiles { ($t:expr, $part:expr) => { r.some_rows(tile, 0, $t.rows::<0, 16>($part * WIDTH + column)) } }
                if place < STREAMS {
                    if let Some(s) = s_pages { r.halves(tile, s.place(place, SP, column)) } else if LINES & 1 != 0 { lines!(t.s_lines, place) } else { tiles!(t.s, place) }
                } else if Z == 1 && place == Z_ as u32 { tiles!(t.z, 0) }
                else if FOLD == 1 { tiles!(t.a, 0) }
                else if EXTRA == 1 { r.segments(tile, 0..if a.with_extra == 1 { a.rows } else { 0 }, |row| t.extra.numbers::<32>(row, 32 * column)) }
                else if let Some(y) = y_pages { r.halves(tile, y.place(place - STREAMS, YP, column)) } else { tiles!(t.y, place - STREAMS) }
            }));
            let weight = s.start_reads(|r| r.tiles(weight, |tile, i| r.some_rows(tile, 0, t.weight.get(i / K).rows::<0, 16>(first + i % K))));
            zone!("inputs");
            x.wait().push();
            weight.wait().push();
        });
        zone!("wait for statistic");
        b.statistic.receive(dm).push();
    });
    k.compute(|c| {
        let x = { zone!("wait for x"); b.x.rx.wait(c) };
        {
            zone!("mix");
            for i in 0..K {
                c.dst.section(|slots: [_; PLACES]| {
                    let mut copy = c.unpack.copy();
                    let mut place = 0;
                    // For a mix without an input before it: any tile
                    let v = slots.map(#[inline(always)] |to| { let n = if place < INPUTS { place } else { 0 }; place += 1; copy.tile(to, &x, n * K + i) });
                    drop(copy);
                    let v = if FOLD == 1 { live_columns!(c, v, a.rows, LAST, |v| join::<0, { at(1) }, LAST, false>(v, SP, a.by)) } else if EXTRA == 1 && a.with_extra == 1 { c.sfpu.columns(ALL, v, #[inline(always)] |v| join::<0, { at(1) }, 4, true>(v, SP, a.by)) } else if SP == 2 { c.sfpu.columns(ALL, v, #[inline(always)] |v| join::<0, { at(1) }, 4, false>(v, SP, a.by)) } else { v };
                    let v = if WRITE == 1 && (YP == 2 || Z == 1) { c.sfpu.columns(ALL, v, #[inline(always)] |v| join::<{ at(MIX) }, { at(MIX + 1) }, 4, false>(v, YP, a.by)) } else { v };
                    let v = if WRITE == 1 { live_columns!(c, v, a.rows, LAST, |v| write::<LAST>(v, a.keep, a.add)) } else { v };
                    let v = c.sfpu.columns(ALL, v, #[inline(always)] |v| mix::<{ at(MIX) }>(v, a.mix0));
                    let v = if READS == 2 { c.sfpu.columns(ALL, v, #[inline(always)] |v| mix::<{ at(MIX + 1) }>(v, a.mix1)) } else { v };
                    let v = if NEW > 0 { c.sfpu.columns(ALL, v, #[inline(always)] |v| {
                        no_other_rows::<0, _>(v);
                        if NS == 3 { no_other_rows::<{ at(1) }, _>(v); no_other_rows::<{ at(2) }, _>(v) }
                    }) } else { v };
                    v.into()
                }, |v| {
                    if NEW > 0 { for v in &v[..MIX] { c.pack.tile(v, b.new.tx.reserve(&c.on)).push() } }
                    for v in &v[MIX..MIX + READS_] { c.pack.tile(v, b.mix.tx.reserve(&c.on)).push() }
                });
            }
        }
        drop(x);
        let mix = b.mix.rx.wait(&c.on);
        { zone!("squares"); squares(c, &mix, &mut b.part.tx); }
        let weight = b.weight.rx.wait(c);
        let found = { zone!("wait for statistic"); b.found.rx.wait(c) };
        zone!("normalize");
        for i in 0..K {
            c.dst.section(|slots: [_; NORMS]| {
                let mut place = 0;
                let v = slots.map(#[inline(always)] |to| {
                    let n = place;
                    place += 1;
                    if n < READS { c.unpack.copy().tile(to, &mix, i * READS + n) } else if n < 2 * READS { c.unpack.copy().tile(to, &weight, (n - READS) * K + i) } else { c.unpack.copy_column().tile(to, &found, 0) }
                });
                live_columns!(c, v, a.rows, LAST, |v| {
                    normalize::<0, { READS_ }, 0, LAST>(v);
                    if READS == 2 { normalize::<{ READS_ - 1 }, { NORMS - 2 }, 16, LAST>(v) }
                }).into()
            }, |v| for v in &v[..READS_] { c.pack.tile(v, b.out.tx.reserve(&c.on)).push() });
        }
    });
    k.writer(|dm| {
        let part = { zone!("wait for sums"); b.part.rx.wait(dm) };
        // Before the streams, which take longer: all cores wait for the last sum.
        { zone!("send"); send(dm, &part, b.line, &t.sums, a.core, READS, a.rows, a.added); }
        let mut out = None;
        let (slot, rx, new, core) = (&mut out, &mut b.out.rx, &mut b.new.rx, a.core);
        dm.scope(move |s| {
            let mut new = new.take(s);
            let first = core * K;
            // Under way while the reads are computed
            let new = (NEW > 0).then(|| { let block = new.next(s); s.start_writes(|w| w.pages(block, &t.new, |i| i % NS * WIDTH + first + i / NS)) });
            let out = { zone!("wait for output"); &*slot.insert(rx.wait(s)) };
            zone!("write");
            s.start_writes(|w| {
                macro_rules! read { ($r:literal) => { if $r < READS {
                    for i in 0..K { w.tile(out, i * READS + $r, &t.out.get($r), first + i); if SHARD >> $r & 1 == 1 { w.tile(out, i * READS + $r, &t.shard.get($r), first + i) } }
                } } }
                read!(0); read!(1);
            }).wait();
            if let Some(x) = new { drop(x.wait()) }
        });
    });
}

macro_rules! rows { ($f:ident) => { $f!(0); $f!(4); $f!(8); $f!(12); } }

/// 0 in the groups of rows of place T that this step doesn't have
#[inline(always)]
fn no_other_rows<const T: usize, const N: usize>(v: &Lanes<N>) {
    let zero = splat(0.0);
    macro_rules! row { ($($r:literal)*) => { $(if $r >= TOP { v.store::<T, $r>(zero) })* } }
    row!(4 8 12 16 20 24 28);
}
/// The sum of the parts at place P and Q to P, each with z * by, then a. MORE: `extra` is added to P before Q.
#[inline(always)]
fn join<const P: usize, const Q: usize, const LAST: u32, const MORE: bool>(v: &Lanes<PLACES>, parts: u32, by: f32) {
    let by = splat(by);
    macro_rules! row { ($r:literal) => { if $r < TOP {
        let x = v.load::<vFloat, P, $r>();
        let x = if MORE { add(x, v.load::<vFloat, { at(STREAMS as usize) }, $r>()) } else { x };
        let x = if Z == 1 {
            let z = mul(v.load::<vFloat, { at(Z_) }, $r>(), by);
            let x = add(x, z);
            if parts == 2 { add(x, add(v.load::<vFloat, Q, $r>(), z)) } else { x }
        } else if parts == 2 { add(x, v.load::<vFloat, Q, $r>()) } else { x };
        let x = if FOLD == 1 { live::<$r, LAST>(add(x, v.load::<vFloat, { at(STREAMS as usize) }, $r>())) } else { x };
        v.store::<P, $r>(x);
    } } }
    rows!(row);
}
/// The new streams in the places of the old ones; y is in the place after them.
#[inline(always)]
fn write<const LAST: u32>(v: &Lanes<PLACES>, keep: [f32; 3], add_: [f32; 3]) {
    macro_rules! stream { ($s:literal) => { if $s < NS {
        let (keep, by) = (splat(keep[$s]), splat(add_[$s]));
        macro_rules! row { ($r:literal) => { if $r < TOP {
            v.store::<{ at($s) }, $r>(live::<$r, LAST>(add(mul(v.load::<vFloat, { at($s) }, $r>(), keep), mul(v.load::<vFloat, { at(MIX) }, $r>(), by))));
        } } }
        rows!(row);
    } } }
    stream!(0); stream!(1); stream!(2);
}
/// A read's mix of the streams to place TO
#[inline(always)]
fn mix<const TO: usize>(v: &Lanes<PLACES>, by: [f32; 3]) {
    let by = [splat(by[0]), splat(by[1]), splat(by[2])];
    macro_rules! row { ($r:literal) => { if $r < TOP {
        let x = mul(v.load::<vFloat, 0, $r>(), by[0]);
        let x = if NS == 3 { add(add(x, mul(v.load::<vFloat, { at(1) }, $r>(), by[1])), mul(v.load::<vFloat, { at(2) }, $r>(), by[2])) } else { x };
        v.store::<TO, $r>(bf16(x));
    } } }
    rows!(row);
}
/// A read from its mix at place TO, its weight at BY, and the statistic in rows FROM to FROM + 15 of the last place
#[inline(always)]
fn normalize<const TO: usize, const BY: usize, const FROM: u32, const LAST: u32>(v: &Lanes<NORMS>) {
    macro_rules! row { ($r:literal $r16:literal) => { if $r < TOP {
        let s = if FROM == 0 { v.load::<vFloat, { NORMS - 1 }, $r>() } else { v.load::<vFloat, { NORMS - 1 }, $r16>() };
        v.store::<TO, $r>(live::<$r, LAST>(bf16(mul(mul(v.load::<vFloat, TO, $r>(), s), v.load::<vFloat, BY, $r>()))));
    } } }
    row!(0 16); row!(4 20); row!(8 24); row!(12 28);
    no_other_rows::<TO, _>(v);
}
/// The sum of the squares of each row of a read's mix, over this core's tiles: in the first column, the first read's in rows 0 to 15, the second one's in rows 16 to 31. For the places see norm.rs, `sums`, also for the rows that this step doesn't have.
#[inline(always)]
fn squares(c: &mut Trisc, mix: &Front<Mix>, out: &mut Producer<Part_>) {
    /// The place of group g, or the last one
    const fn of(g: usize) -> usize { READS_ + if g < GROUPS { g } else { GROUPS - 1 } }
    #[inline(always)]
    fn add_tile<const FIRST: bool>(v: &Lanes<SUMS>) {
        macro_rules! group { ($($g:literal)*) => { $(if $g < GROUPS {
            let x = v.load::<vFloat, 0, { 4 * $g }>();
            let x = mul(x, x);
            v.store::<{ of($g) }, 0>(if FIRST { x } else { add(v.load::<vFloat, { of($g) }, 0>(), x) });
            if READS == 2 {
                let x = v.load::<vFloat, { READS_ - 1 }, { 4 * $g }>();
                let x = mul(x, x);
                v.store::<{ of($g) }, 16>(if FIRST { x } else { add(v.load::<vFloat, { of($g) }, 16>(), x) });
            }
        })* } }
        group!(0 1 2 3);
    }
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |slots: [_; SUMS], _| {
        let mut place = 0;
        // A tile to the places of the sums too, so that nothing is loaded from a place without data.
        let mut v = { let mut copy = c.unpack.copy(); slots.map(#[inline(always)] |to| { let n = if place < READS { place } else { 0 }; place += 1; copy.tile(to, mix, n) }) };
        v = c.sfpu.columns(ALL, v, add_tile::<true>);
        for i in 1..K {
            let mut copy = c.unpack.copy();
            let mut place = 0;
            v = v.map(#[inline(always)] |v| { let n = place; place += 1; if n < READS { copy.tile(v.spent(), mix, i * READS + n) } else { v } });
            v = c.sfpu.columns(ALL, v, add_tile::<false>);
        }
        let mut sum = c.sfpu.sum_row();
        let mut place = 0;
        let v = v.map(#[inline(always)] |v| { let n = place; place += 1; if n < READS { v } else { sum.apply(v) } });
        let v = c.sfpu.columns(Set::from_bits(1), v, #[inline(always)] |v| {
            macro_rules! group { ($($g:literal)*) => { $(if $g < GROUPS {
                v.store::<0, { 4 * $g }>(v.load::<vFloat, { of($g) }, 0>());
                if READS == 2 { v.store::<0, { 16 + 4 * $g }>(v.load::<vFloat, { of($g) }, 16>()) }
            })* } }
            group!(0 1 2 3);
        });
        let mut v = v.into_iter();
        let Some(sums) = v.next() else { unreachable!() };
        sums.into()
    }).push();
}
