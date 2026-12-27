// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The start of nc95's GDP for prompts, in safe Rust: the inputs of ttnn's chunk_gated_delta_rule. It takes the place of pre2_reader.cpp, pre2_compute.cpp and pre2_writer.cpp with
//! NC95_GDP_PREFILL_RUST=1. For each token t, head and channel x of q, k0 to k2 and v0 to v2:
//!
//!     y[t] = bf16(silu(x[t - 3] * tap0 + x[t - 2] * tap1 + x[t - 1] * tap2 + x[t] * tap3))
//!
//! where the three tokens before the first one come from the window. Token t's values for householder i go to row 3 t + i of q, k, v and beta. q is only in row 3 t + 2 and g only in row 3 t; the other rows
//! are 0. So is all that belongs to a token which doesn't count, whatever the inputs have there: ttnn's operation leaves the state as it is for these.
//!
//! A unit is one head's 32 tokens: a tile row of the span. The units are ordered by head, and each core has a run of them. The SFPU holds 4 rows of 8 columns in a register, and its transpose turns 4 registers
//! around. So a shift by a token takes the register before, and the order of the output's rows is a choice of registers: no tile is moved for either.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};

const ALL: Set = Set::from_bits(!0);
/// Channels of a head, each a tile of 32 columns: 4 of q, 4 of each k, 2 of each v
const CHANNELS: usize = 22;
/// Columns of tiles that a section computes: 4 of q, 4 of k, 2 of v. A k or v has one channel per householder, a q only that of the last
const COLUMNS: u32 = 10;
/// TT_LANG_ROWS=1, the library's check for rows without data, needs registers of its own. With it the conv keeps its values in Dst, and the interleave runs in three parts, with the same results.
const ROWS_CHECK: bool = cfg!(TT_LANG_ROWS);

kernel! {
    pre
    // WIDTH: tiles of a row of p. The span's length is an argument, so that one program does all lengths on the same cores
    constants { HEADS, WIDTH }
    buffers {
        // A unit's channels
        x:       X       = 0,  Live<Bf16>, Reader => Compute, push 22, pop 22, depth 44;
        // For each of the COLUMNS, the 4 tokens before the unit's in rows 4 i + 4 to 4 i + 7, for householder i; and the taps in the same rows
        before:  Before  = 1,  Live<Bf16>, Reader => Compute, push 10, pop 10, depth 20;
        taps:    Taps    = 2,  Live<Bf16>, Reader => Compute, push 10, pop 10, depth 20;
        logits:  Logits  = 3,  Bf16, Reader => Compute, push 2, pop 2, depth 2;
        consts:  Consts  = 4,  Fp32, Reader => Compute, push 2, pop 2, depth 2, unpack_to Dst;
        // Three rows of tiles of one of the COLUMNS
        out:     Out     = 5,  Bf16, Compute => Writer, push 3, pop 3, depth 36;
        // g without its sign's place, then beta, as the logits lie
        gates:   Gates   = 6,  Fp32, Compute => Writer, push 3, pop 3, depth 3;
        // The reader's
        // Rows 12 to 15: the tokens before the unit's for the channels of k0, k1, v0 and v1
        early:   Early   = 7,  Live<Bf16>, Reader => Reader, push 12, pop 12, depth 12;
        one_tap: OneTap  = 8,  Part<Bf16, 1, 32>, Reader => Reader, push 22, pop 22, depth 88;
        window:  Window  = 9,  Live<Bf16>, Reader => Reader, push 22, pop 22, depth 22;
        no_rows: NoRows  = 10, Bf16, Reader => Reader, push 1, pop 1, depth 1;
        next:    Next    = 11, Live<Bf16>, Reader => Writer, push 22, pop 22, depth 22;
        // The writer's
        zeros:   Zeros   = 12, Bf16, Writer => Writer, push 1, pop 1, depth 1;
        flat:    Flat    = 13, Live<Fp32>, Writer => Writer, push 6, pop 6, depth 6;
    }
    tensors {
        p: Bf16, window: Bf16, tap0: Bf16, tap1: Bf16, tap2: Bf16, tap3: Bf16, logits: Bf16, consts: Fp32, next: Bf16,
        q: Bf16, k: Bf16, v: Bf16, g: Fp32, beta: Fp32
    }
    // Units first to end - 1, and the gates of tile row `gate` (`rows`: none). rows: tile rows of the span. The last three are the same for all cores, and rust.py changes them in a program that it keeps:
    // the span's first tile row in p, and the tokens of the span that count: front to real - 1. Those before front were there before, and the window has the last three of them.
    args { first: u32, end: u32, gate: u32, rows: u32, row0: u32, real: u32, front: u32 }
}

/// Where channel i of a head is in a row of p, the window and the taps
#[inline(always)]
fn place(head: u32, i: u32) -> u32 { if i < 4 { head * 4 + i } else if i < 16 { HEADS * 4 + head * 12 + i - 4 } else { HEADS * 16 + head * 6 + i - 16 } }
/// The channel of a column for householder i
#[inline(always)]
fn channel(column: u32, i: u32) -> u32 { if column < 4 { column } else if column < 8 { column + 4 * i } else { 8 + column + 2 * i } }
/// The column of a channel, and its householder
#[inline(always)]
fn column(channel: u32) -> (u32, u32) { if channel < 4 { (channel, 2) } else if channel < 16 { (4 + channel % 4, channel / 4 - 1) } else { (8 + channel % 2, channel / 2 - 8) } }

fn pre(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    // (head, its tile rows from .. to) for each head of this core
    let heads = || (a.first / a.rows..HEADS).map(|h| (h, a.first.max(h * a.rows) - h * a.rows, a.end.min((h + 1) * a.rows).saturating_sub(h * a.rows))).take_while(|x| x.1 < x.2);
    // Only these tile rows have tokens that count
    let rows = a.real.div_ceil(32);
    let live = || heads().map(|(h, from, to)| (h, from, to.min(rows))).filter(|x| x.1 < x.2);
    k.reader(|dm| {
        // These arguments and tensors are of one span: a program that rust.py keeps gets new tensors in each call.
        assert!(t.q.pages() == a.rows * 3 * HEADS * 4 && t.p.pages() >= (a.row0 + a.rows) * WIDTH);
        // Rows of zeros for the next window, on the cores that make a part of it
        let no_rows = live().any(|x| x.2 == rows).then(|| { let [x] = b.no_rows.tx.reserve(dm).tiles(); x.fill(Element::new(0.0)) });
        dm.scope(|s| {
            if a.gate < rows {
                let (logits, consts) = s.reads(|r| (r.pages(b.logits.tx.reserve(r), &t.logits, |i| (a.row0 + a.gate) * 2 + i), r.pages(b.consts.tx.reserve(r), &t.consts, |i| i)));
                logits.push();
                consts.push();
            }
            let (mut xs, mut befores) = (b.x.tx.blocks(s), b.before.tx.blocks(s));
            for (h, from, to) in live() {
                let at = move |row: u32, i: u32| (a.row0 + row) * WIDTH + place(h, i);
                {
                    zone!("taps");
                    let mut block = b.one_tap.tx.blocks(s);
                    let taps = s.reads(|r| (
                        r.tiles(block.next(r), |x, i| r.part(x, &t.tap0, place(h, i))), r.tiles(block.next(r), |x, i| r.part(x, &t.tap1, place(h, i))),
                        r.tiles(block.next(r), |x, i| r.part(x, &t.tap2, place(h, i))), r.tiles(block.next(r), |x, i| r.part(x, &t.tap3, place(h, i)))));
                    taps.0.push(); taps.1.push(); taps.2.push(); taps.3.push();
                    let mut to = b.taps.tx.reserve(s).by_rows();
                    for tap in 0..4 {
                        let from = b.one_tap.rx.wait(s);
                        for i in 0..CHANNELS as u32 { let (column, i_) = column(i); to.copy_row(column, 4 * i_ + 4 + tap, &from.view(s, i), 0) }
                    }
                    to.done().push();
                }
                for row in from..to {
                    zone!("unit");
                    // The window's tokens are front - 3 to front - 1. They are in this unit, or among the 3 before it.
                    let windowed = row == 0 || row == 1 && a.front >= 30;
                    // A read from DRAM keeps the row in the face. So the tokens before the unit go straight to rows 12 to 15, those of the last householder, and the other two copy theirs. The first unit has
                    // them all from the window, whose rows 0 to 3 are first put where nobody reads them.
                    let (mut x, mut before, early, window) = s.reads(|r| {
                        let (mut i, mut j) = (0, 0);
                        (
                            xs.next(r).tiles::<CHANNELS>().map(|x| { i += 1; r.some_rows(x, 0, t.p.rows::<0, 32>(at(row, i - 1))) }),
                            befores.next(r).tiles::<{ COLUMNS as usize }>().map(|x| {
                                let i = channel(j, 2);
                                j += 1;
                                if row == 0 { r.some_rows(x, 0, t.window.rows::<0, 4>(place(h, i))) } else { r.some_rows(x, 12, t.p.rows::<28, 4>(at(row - 1, i))) }
                            }),
                            (row > 0).then(|| r.tiles(b.early.tx.reserve(r), |x, i| r.some_rows(x, 12, t.p.rows::<28, 4>(at(row - 1, if i < 8 { 4 + i } else { 8 + i }))))),
                            windowed.then(|| r.tiles(b.window.tx.reserve(r), |x, i| r.some_rows(x, 0, t.window.rows::<0, 4>(place(h, i))))),
                        )
                    });
                    // Each barrier is for one piece per tile: the library lends a tile to one read at a time.
                    if let Some(early) = early {
                        early.push();
                        let early = b.early.rx.wait(s);
                        for i in 0..2 {
                            s.reads(|r| for (column, to) in (4..COLUMNS).zip(&mut before[4..]) {
                                r.rows(to.rows_mut::<4>(4 * i + 4), early.view(r, if column < 8 { 4 * i + column - 4 } else { 2 * i + column }).rows_at::<4>(12))
                            });
                        }
                    }
                    if let Some(window) = window {
                        window.push();
                        let window = b.window.rx.wait(s);
                        if row == 0 { for i in 0..3 { s.reads(|r| for (column, to) in (0..).zip(&mut before) { if i == 2 || column >= 4 {
                            r.rows(to.rows_mut::<4>(4 * i + 4), window.view(r, channel(column, i)).rows_at::<4>(0))
                        } }) } }
                        for j in 0..3 {
                            let row = (a.front + j) as i32 - 3 - 32 * row as i32;
                            if row >= 0 { s.reads(|r| for (i, x) in x.iter_mut().enumerate() { r.rows(x.rows_mut::<1>(row as u32), window.view(r, i as u32).rows_at::<1>(j)) }) }
                            else if row >= -3 { for i in 0..3 { s.reads(|r| for (column, to) in (0..).zip(&mut before) { if i == 2 || column >= 4 {
                                r.rows(to.rows_mut::<1>((4 * i as i32 + 8 + row) as u32), window.view(r, channel(column, i)).rows_at::<1>(j))
                            } }) } }
                        }
                    }
                    if row + 1 == rows && let Some(no_rows) = &no_rows {
                        zone!("next window");
                        // The last three tokens, of which some can be before this unit
                        let last = a.real as i32 - 32 * row as i32;
                        let mut next = s.reads(|r| b.next.tx.reserve(r).tiles::<CHANNELS>().map(|x| r.some_rows(x, 3, no_rows.rows::<0, 29>())));
                        for j in 0..3 {
                            let row = last - 3 + j;
                            s.reads(|r| for (i, to) in next.iter_mut().enumerate() {
                                let (column, i_) = column(i as u32);
                                r.rows(to.rows_mut::<1>(j as u32), if row >= 0 { x[i].rows_at::<1>(row as u32) } else { before[column as usize].rows_at::<1>((4 * i_ as i32 + 8 + row) as u32) })
                            });
                        }
                        Filled::of(next).push();
                    }
                    Filled::of(before).push();
                    Filled::of(x).push();
                }
            }
        })
    });
    k.compute(|c| {
        if a.gate < rows { zone!("gates"); gates(c, &b.logits.rx.wait(&c.on), &b.consts.rx.wait(&c.on), &mut b.gates.tx) }
        for (_, from, to) in live() {
            let taps = b.taps.rx.wait(c);
            for row in from..to {
                let (x, before) = { zone!("wait for reads"); (b.x.rx.wait(c), b.before.rx.wait(c)) };
                zone!("unit");
                // Which of the 32 tokens count
                let count = (a.front.saturating_sub(32 * row), a.real - 32 * row);
                for column in 0..COLUMNS {
                    if column < 4 { q(c, &x, &before, &taps, column, count, &mut b.out.tx) } else { kv(c, &x, &before, &taps, column, count, &mut b.out.tx) }
                }
            }
        }
    });
    k.writer(|dm| dm.scope(|s| {
        if a.gate < a.rows {
            zone!("gates");
            // Tile n of the 6 is for tile row n % 3 of g, then of beta
            let mut to = b.flat.tx.reserve(s).by_rows();
            for i in 0..6 { for row in 0..32 { to.fill_row(i, row, Element::new(0.0)) } }
            if a.gate < rows {
                let from = b.gates.rx.wait(s);
                for t in a.front.saturating_sub(32 * a.gate)..Ord::min(32, a.real - 32 * a.gate) {
                    for i in 0..3 {
                        let (tile, row) = ((3 * t + i) / 32, (3 * t + i) % 32);
                        for h in 0..HEADS {
                            if i == 0 { to.set(tile, row, h, from.view(s, 0).get(t, h)) }
                            let n = HEADS + 3 * h + i;
                            to.set(3 + tile, row, h, from.view(s, 1 + n / 32).get(t, n % 32));
                        }
                    }
                }
            }
            to.done().push();
            let flat = b.flat.rx.wait(s);
            s.writes(|w| for i in 0..3 { w.same_rows(&flat, i, 0..32, &t.g, 3 * a.gate + i); w.same_rows(&flat, 3 + i, 0..32, &t.beta, 3 * a.gate + i) });
        }
        let mut out = b.out.rx.take(s);
        // So many writes are under way at any time
        let (mut writes, mut n) = ([const { None }; 8], 0);
        // Tile row n of the output, for each of the COLUMNS
        let page = |h: u32, row: u32, column: u32| if column < 8 { (row * HEADS + h) * 4 + column % 4 } else { (row * HEADS + h) * 2 + column - 8 };
        for (h, from, to) in live() {
            for row in from..to {
                for column in 0..COLUMNS {
                    let block = out.next(s);
                    let page = |i| page(h, 3 * row + i, column);
                    let next = s.start_writes(|w| if column < 4 { w.pages(block, &t.q, page) } else if column < 8 { w.pages(block, &t.k, page) } else { w.pages(block, &t.v, page) });
                    if let Some(x) = writes[n].replace(next) { drop(x.wait()) }
                    n = (n + 1) % 8;
                }
                if row + 1 == rows {
                    let next = b.next.rx.wait(s);
                    s.writes(|w| for i in 0..CHANNELS as u32 { w.same_rows(&next, i, 0..32, &t.next, place(h, i)) });
                }
            }
        }
        if heads().any(|x| x.2 > rows) {
            zone!("zeros");
            let [x] = b.zeros.tx.reserve(s).tiles();
            Filled::of([x.fill(Element::new(0.0))]).push();
            let zeros = b.zeros.rx.wait(s);
            // A group for each row of pages: one can have up to 255 writes.
            for (h, from, to) in heads() { for row in 3 * from.max(rows)..3 * to { s.writes(|w| for column in 0..COLUMNS {
                let page = page(h, row, column);
                if column < 4 { w.tile(&zeros, 0, &t.q, page) } else if column < 8 { w.tile(&zeros, 0, &t.k, page) } else { w.tile(&zeros, 0, &t.v, page) }
            }) } }
        }
    }));
}

macro_rules! rows { ($f:ident) => { $f!(0); $f!(4); $f!(8); $f!(12); $f!(16); $f!(20); $f!(24); $f!(28); } }

/// `gates[0] = -A softplus(a + dt)` for a decay in each column, and `gates[1..] = sigmoid(b)`. The constants are dt, then -A.
#[inline(never)]
fn gates(c: &mut Trisc, logits: &Front<Logits>, consts: &Front<Consts>, to: &mut Producer<Gates>) {
    let block = to.reserve(&c.on);
    c.dst.fill(c.pack.to(block), |[x, y], i| {
        let x = c.unpack.copy().tile(x, logits, if i == 0 { 0 } else { i - 1 });
        if i > 0 { return c.sfpu.sigmoid().apply(x).into() }
        let y = c.unpack.copy().tile(y, consts, 0);
        // softplus is for the first 16 rows, so the others go to those of y.
        let [x, y] = c.sfpu.columns(ALL, [x, y], |v| {
            macro_rules! row { ($r:literal $s:literal) => {
                let (x, z) = (add(v.load::<vFloat, 0, $r>(), v.load::<vFloat, 1, $r>()), add(v.load::<vFloat, 0, $s>(), v.load::<vFloat, 1, $s>()));
                v.store::<0, $r>(x);
                v.store::<1, $r>(z);
            } }
            row!(0 16); row!(4 20); row!(8 24); row!(12 28);
        });
        let mut softplus = c.sfpu.softplus_exact_rows::<16>();
        let (x, y) = (softplus.apply(x), softplus.apply(y));
        let [x, y] = c.sfpu.columns(ALL, [x, y], |v| { v.store::<0, 16>(v.load::<vFloat, 1, 0>()); v.store::<0, 20>(v.load::<vFloat, 1, 4>()); v.store::<0, 24>(v.load::<vFloat, 1, 8>()); v.store::<0, 28>(v.load::<vFloat, 1, 12>()) });
        let y = c.unpack.copy().tile(y.spent(), consts, 1);
        let [x, _] = c.sfpu.columns(ALL, [x, y], |v| { macro_rules! row { ($r:literal) => { v.store::<0, $r>(mul(v.load::<vFloat, 0, $r>(), v.load::<vFloat, 1, $r>())) } } rows!(row); });
        x.into()
    }).push();
}

/// Three output tiles of a k or v, of the channels for the three householders. count: which tokens do.
///
/// Dst has the channels in places 0 to 2, the tokens before them in 3, the output in 4 to 6 and the taps in 7.
#[inline(never)]
fn kv(c: &mut Trisc, x: &Front<X>, before: &Front<Before>, taps: &Front<Taps>, column: u32, count: (u32, u32), to: &mut Producer<Out>) {
    let block = to.reserve(&c.on);
    c.dst.fill(c.pack.to(block), |[x0, x1, x2, p, o0, o1, o2, w], _| {
        let mut copy = c.unpack.copy();
        let (x0, x1, x2) = (copy.tile(x0, x, channel(column, 0)), copy.tile(x1, x, channel(column, 1)), copy.tile(x2, x, channel(column, 2)));
        let (p, w) = (copy.tile_like(p, before, column), copy.tile_like(w, taps, column));
        drop(copy);
        let v = (x0, x1, x2, p, o0.scratch(), o1.scratch(), o2.scratch(), w);
        // Each half in a call of its own: the lower one reads row 12 of x, which the upper one changes.
        macro_rules! half { ($v:ident $f:expr) => { {
            let (x0, x1, x2, p, o0, o1, o2, w) = c.sfpu.columns(ALL, $v, $f);
            (x0, x1, x2, p, o0.scratch(), o1.scratch(), o2.scratch(), w)
        } } }
        let v = half!(v #[inline(always)] |v| conv::<false, 0, 3, 4, 5, 6, 7, 4, 16, 20, 24, 28, _, _>(v));
        let v = half!(v #[inline(always)] |v| conv::<true, 0, 3, 4, 5, 6, 7, 4, 0, 4, 8, 12, _, _>(v));
        let v = half!(v #[inline(always)] |v| conv::<false, 1, 3, 4, 5, 6, 7, 8, 16, 20, 24, 28, _, _>(v));
        let v = half!(v #[inline(always)] |v| conv::<true, 1, 3, 4, 5, 6, 7, 8, 0, 4, 8, 12, _, _>(v));
        let v = half!(v #[inline(always)] |v| conv::<false, 2, 3, 4, 5, 6, 7, 12, 16, 20, 24, 28, _, _>(v));
        let (x0, x1, x2, p, o0, o1, o2, w) = c.sfpu.columns(ALL, v, #[inline(always)] |v| conv::<true, 2, 3, 4, 5, 6, 7, 12, 0, 4, 8, 12, _, _>(v));
        let mut silu = c.sfpu.silu();
        let y = [silu.apply(x0), silu.apply(x1), silu.apply(x2)];
        let y = c.sfpu.columns(ALL, y, #[inline(always)] |v| { round::<0, _>(v); round::<1, _>(v); round::<2, _>(v) });
        let [x0, x1, x2] = if count.0 > 0 || count.1 < 32 { c.sfpu.columns(ALL, y, #[inline(always)] |v| { mask::<0, _>(v, count); mask::<1, _>(v, count); mask::<2, _>(v, (count.0, if cfg!(wrong) { count.1 + 1 } else { count.1 })) }) } else { y };
        let v = (x0, x1, x2, p, o0, o1, o2, w);
        let (_, _, _, _, o0, o1, o2, _) = if ROWS_CHECK {
            let v = c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<1, true, 1, 2, 4, 5, 6, _, _>(v));
            let v = c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<2, true, 1, 2, 4, 5, 6, _, _>(v));
            c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<4, true, 1, 2, 4, 5, 6, _, _>(v))
        } else { c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<7, true, 1, 2, 4, 5, 6, _, _>(v)) };
        [o0, o1, o2].into()
    }).push();
}
/// The same for a q, which is only in the last householder's rows: the channel in place 0, the tokens before in 1, the output in 2 to 4 and the taps in 5
#[inline(never)]
fn q(c: &mut Trisc, x: &Front<X>, before: &Front<Before>, taps: &Front<Taps>, column: u32, count: (u32, u32), to: &mut Producer<Out>) {
    let block = to.reserve(&c.on);
    c.dst.fill(c.pack.to(block), |[x2, p, o0, o1, o2, w], _| {
        let mut copy = c.unpack.copy();
        let (x2, p, w) = (copy.tile(x2, x, column), copy.tile_like(p, before, column), copy.tile_like(w, taps, column));
        drop(copy);
        let (x2, p, o0, o1, o2, w) = c.sfpu.columns(ALL, (x2, p, o0.scratch(), o1.scratch(), o2.scratch(), w), #[inline(always)] |v| conv::<false, 0, 1, 2, 3, 4, 5, 12, 16, 20, 24, 28, _, _>(v));
        let (x2, p, o0, o1, o2, w) = c.sfpu.columns(ALL, (x2, p, o0.scratch(), o1.scratch(), o2.scratch(), w), #[inline(always)] |v| conv::<true, 0, 1, 2, 3, 4, 5, 12, 0, 4, 8, 12, _, _>(v));
        let y = [c.sfpu.silu().apply(x2)];
        let y = c.sfpu.columns(ALL, y, #[inline(always)] |v| round::<0, _>(v));
        let [x2] = if count.0 > 0 || count.1 < 32 { c.sfpu.columns(ALL, y, #[inline(always)] |v| mask::<0, _>(v, count)) } else { y };
        let v = (x2, p, o0, o1, o2, w);
        let (_, _, o0, o1, o2, _) = if ROWS_CHECK {
            let v = c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<1, false, 0, 0, 2, 3, 4, _, _>(v));
            let v = c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<2, false, 0, 0, 2, 3, 4, _, _>(v));
            c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<4, false, 0, 0, 2, 3, 4, _, _>(v))
        } else { c.sfpu.columns(ALL, v, #[inline(always)] |v| weave::<7, false, 0, 0, 2, 3, 4, _, _>(v)) };
        [o0, o1, o2].into()
    }).push();
}

/// y for 16 tokens of the channel in place I, before silu, in the places of x, which are its rows Q0, Q1, Q2 and Q3 and the three after each. y[4 a + k] goes to row a of register k: `mask` and `weave` know that.
/// The tokens before are in place P and the taps in W, both in rows R to R + 3, but the lower half (not UPPER) has the ones before in x. O0, O1 and S are free.
#[inline(always)]
fn conv<const UPPER: bool, const I: usize, const P: usize, const O0: usize, const O1: usize, const S: usize, const W: usize, const R: u32, const Q0: u32, const Q1: u32, const Q2: u32, const Q3: u32, const N: usize, M: Marks>(v: &Lanes<N, M>) {
    // Each result has the taps in places of its own. Else the compiler keeps them in registers, and there are too few.
    let tap = v.load::<vFloat, W, R>();
    let ([t0, t1, t2, t3], _) = transpose([tap; 4], [tap; 4]);
    v.store::<O0, 0>(t0); v.store::<O0, 4>(t1); v.store::<O0, 8>(t2); v.store::<O0, 12>(t3);
    v.store::<O0, 16>(t0); v.store::<O0, 20>(t1); v.store::<O0, 24>(t2); v.store::<O0, 28>(t3);
    v.store::<O1, 0>(t0); v.store::<O1, 4>(t1); v.store::<O1, 8>(t2); v.store::<O1, 12>(t3);
    v.store::<O1, 16>(t0); v.store::<O1, 20>(t1); v.store::<O1, 24>(t2); v.store::<O1, 28>(t3);
    let (x0, x1, x2, x3) = (v.load::<vFloat, I, Q0>(), v.load::<vFloat, I, Q1>(), v.load::<vFloat, I, Q2>(), v.load::<vFloat, I, Q3>());
    let p = if UPPER { v.load::<vFloat, P, R>() } else { v.load::<vFloat, I, 12>() };
    // Register k has tokens 4 a + k, and those of a are 4 tokens earlier. The oldest one is added first, as in C++.
    let ([_, a1, a2, a3], [b0, b1, b2, b3]) = transpose([p, x0, x1, x2], [x0, x1, x2, x3]);
    if ROWS_CHECK { v.store::<S, 0>(a1); v.store::<S, 4>(a2); v.store::<S, 8>(a3); v.store::<S, 12>(b0); v.store::<S, 16>(b1); v.store::<S, 20>(b2); v.store::<S, 24>(b3) }
    macro_rules! kept { ($x:ident $r:literal) => { if ROWS_CHECK { v.load::<vFloat, S, $r>() } else { $x } } }
    let y = mul(kept!(a1 0), v.load::<vFloat, O0, 0>()); let y = mad(kept!(a2 4), v.load::<vFloat, O0, 4>(), y); let y = mad(kept!(a3 8), v.load::<vFloat, O0, 8>(), y);
    v.store::<I, Q0>(mad(kept!(b0 12), v.load::<vFloat, O0, 12>(), y));
    let y = mul(kept!(a2 4), v.load::<vFloat, O0, 16>()); let y = mad(kept!(a3 8), v.load::<vFloat, O0, 20>(), y); let y = mad(kept!(b0 12), v.load::<vFloat, O0, 24>(), y);
    v.store::<I, Q1>(mad(kept!(b1 16), v.load::<vFloat, O0, 28>(), y));
    let y = mul(kept!(a3 8), v.load::<vFloat, O1, 0>()); let y = mad(kept!(b0 12), v.load::<vFloat, O1, 4>(), y); let y = mad(kept!(b1 16), v.load::<vFloat, O1, 8>(), y);
    v.store::<I, Q2>(mad(kept!(b2 20), v.load::<vFloat, O1, 12>(), y));
    let y = mul(kept!(b0 12), v.load::<vFloat, O1, 16>()); let y = mad(kept!(b1 16), v.load::<vFloat, O1, 20>(), y);
    // TT_METAL_RUST_FLAGS=--wrong has three errors for the checks. Here, for k0 and v0: every fourth token is without the product with the one before it.
    let y = if cfg!(wrong) && P == 3 && I == 0 { y } else { mad(kept!(b2 20), v.load::<vFloat, O1, 24>(), y) };
    v.store::<I, Q3>(mad(kept!(b3 24), v.load::<vFloat, O1, 28>(), y));
}
#[inline(always)]
fn round<const I: usize, const N: usize>(v: &Lanes<N>) { macro_rules! row { ($r:literal) => { v.store::<I, $r>(bf16(v.load::<vFloat, I, $r>())) } } rows!(row); }
/// 0 for all tokens but from to to - 1. Row a of register k has token 4 a + k.
#[inline(always)]
fn mask<const I: usize, const N: usize>(v: &Lanes<N>, (from, to): (u32, u32)) {
    macro_rules! row { ($r:literal) => { {
        let token = iadd(shft(row(), 2), $r / 16 * 16 + $r % 16 / 4);
        v.store::<I, $r>(select(and(ge(token, from), lt(token, to)), v.load::<vFloat, I, $r>(), 0.0))
    } } }
    rows!(row);
}
/// Token t = 4 a + k of householder i goes to row 3 t + i = 12 a + (3 k + i) of the three tiles in places O0 to O2. So output registers 12 a + 4 b for a = 0 to 3 are the transpose of the four registers (k, i) with
/// 3 k + i = 4 b to 4 b + 3. ALL_THREE: the householders are in places 0, X1 and X2. Else only the last one is there, in X2, and the others are 0. PARTS: which of the three transposes, a bit for each.
#[inline(always)]
fn weave<const PARTS: u32, const ALL_THREE: bool, const X1: usize, const X2: usize, const O0: usize, const O1: usize, const O2: usize, const N: usize, M: Marks>(v: &Lanes<N, M>) {
    macro_rules! from {
        (0 $r:literal) => { if ALL_THREE { v.load::<vFloat, 0, $r>() } else { splat(0.0) } };
        (1 $r:literal) => { if ALL_THREE { v.load::<vFloat, X1, $r>() } else { splat(0.0) } };
        (2 $r:literal) => { v.load::<vFloat, X2, $r>() };
    }
    macro_rules! to { ($x:expr; $t0:ident $r0:literal, $t1:ident $r1:literal, $t2:ident $r2:literal, $t3:ident $r3:literal) => { { let [a, b, c, d] = $x; v.store::<$t0, $r0>(a); v.store::<$t1, $r1>(b); v.store::<$t2, $r2>(c); v.store::<$t3, $r3>(d) } } }
    // The first 16 tokens are 48 rows, 12 a + 4 b for b = 0, 1 and 2, and so are the others from row 48 on.
    if PARTS & 1 != 0 {
        let (x, y) = transpose([from!(0 0), from!(1 0), from!(2 0), from!(0 4)], [from!(1 4), from!(2 4), from!(0 8), from!(1 8)]);
        // The second error of --wrong: in q, tokens 0 and 4 change places. The third is in `kv`: k2 and v2 count a token too many.
        if cfg!(wrong) && !ALL_THREE { to!(x; O0 12, O0 0, O0 24, O1 4) } else { to!(x; O0 0, O0 12, O0 24, O1 4) }
        to!(y; O0 4, O0 16, O0 28, O1 8);
    }
    if PARTS & 2 != 0 {
        let (x, y) = transpose([from!(2 8), from!(0 12), from!(1 12), from!(2 12)], [from!(0 16), from!(1 16), from!(2 16), from!(0 20)]);
        to!(x; O0 8, O0 20, O1 0, O1 12); to!(y; O1 16, O1 28, O2 8, O2 20);
    }
    if PARTS & 4 != 0 {
        let (x, y) = transpose([from!(1 20), from!(2 20), from!(0 24), from!(1 24)], [from!(2 24), from!(0 28), from!(1 28), from!(2 28)]);
        to!(x; O1 20, O2 0, O2 12, O2 24); to!(y; O1 24, O2 4, O2 16, O2 28);
    }
}
