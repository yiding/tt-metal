// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The code of summer.rs, which summer_go.rs has too. Included with `mod`: the kernel above has the constants, the arguments and the buffers.
use super::*;
use sfpu::*;

/// The reader's part: the page with the sums, when all are there
#[inline(always)]
pub fn page(dm: &mut Dm<Reader>, b: &mut Buffers, t: &Tensors, a: &Args) {
    let [page] = b.page.tx.reserve(dm).tiles();
    { zone!("wait for sums"); a.added.wait(dm, 1); }
    Filled::of([dm.reads(|r| r.segment(page, t.sums.numbers::<PAGE>(0, 0)))]).push();
}
/// The compute cores' part
#[inline(always)]
pub fn sum(c: &mut Trisc, b: &mut Buffers) {
    let page = { zone!("wait for page"); b.page.rx.wait(c) };
    zone!("statistic");
    let block = b.found.tx.reserve(c);
    c.dst.fill(c.pack.to(block), |[x], _| {
        let x = c.unpack.copy().tile(x, &page, 0);
        // Two functions: the first needs all registers, without the numbers of the second.
        let [x] = c.sfpu.whole([x], #[inline(always)] |v| totals(v));
        let [x] = c.sfpu.whole([x], #[inline(always)] |v| statistic(v));
        c.unpack.transpose_quarters().apply(x).into()
    }).push();
}

/// The sum over the cores for 8 rows of the hidden, in all of the 4 rows' places, of which only the first counts. Row LANE of the group has cores 8 * LANE to 8 * LANE + 7, so the sum goes on in the
/// next row after each 8.
#[inline(always)]
fn total(v: &WholeLanes<1>, place: u32) -> vFloat {
    let mut x = v.load::<vFloat>(0, 0, place);
    macro_rules! cores { ($lane:literal: $($i:literal)*) => { $(if 8 * $lane + $i < N { x = add(x, v.load::<vFloat>(0, 4 * $i, place)) })* } }
    macro_rules! lanes { ($($lane:literal)*) => { $(if 8 * $lane < N { x = down(x, $lane); cores!($lane: 0 1 2 3 4 5 6 7); })* } }
    cores!(0: 1 2 3 4 5 6 7);
    lanes!(1 2 3);
    let last = (N - 1) / 8;
    if last == 0 { return x }
    // Row `last` of x to row 0
    let (rows, _) = transpose([x, x, x, x], [x, x, x, x]);
    rows[last as usize]
}
/// Row lane - 1 of x in row `lane`
#[inline(always)]
fn down(x: vFloat, lane: u32) -> vFloat {
    let (rows, _) = transpose([x, x, x, x], [x, x, x, x]);
    rows[lane as usize - 1]
}
/// Each sum to the first row of its place
#[inline(always)]
fn totals(v: &WholeLanes<1>) {
    macro_rules! places { ($($s:literal $half:literal)*) => { $(if $s < SUMS { v.store(0, 0, 2 * $s + $half, total(v, 2 * $s + $half)) })* } }
    places!(0 0 0 1 1 0 1 1);
}
/// Row 0 gets the first statistic, row 16 the second, for the row of the hidden that is the column; all else 0.
#[inline(always)]
fn statistic(v: &WholeLanes<1>) {
    let (inv, eps) = (f32::from_bits(INV), f32::from_bits(EPS));
    each::<2>(#[inline(always)] |half| {
        let first = || eq(row(), 0);
        let a = mul(v.load::<vFloat>(0, 0, half), inv);
        let b = if SUMS == 2 { mul(v.load::<vFloat>(0, 0, 2 + half), inv) } else { a };
        let (a, b) = if NORM == 1 { (a, inverse_root(add(sub(b, mul(a, a)), eps))) } else { (inverse_root(add(a, eps)), if SUMS == 2 { inverse_root(add(b, eps)) } else { b }) };
        v.store(0, 0, half, select(first(), as_the_fpu(a), 0.0));
        v.store(0, 16, half, if SUMS == 2 { select(first(), as_the_fpu(b), 0.0) } else { splat(0.0) });
        if cfg!(wrong) { v.store(0, 0, half, mul(v.load::<vFloat>(0, 0, half), 1.0 + 1e-3)) }
    });
    let zero = splat(0.0);
    each::<4>(#[inline(always)] |place| each::<8>(#[inline(always)] |i| {
        if place > 1 || i % 4 != 0 { v.store(0, 4 * i, place, zero) }
    }));
}
