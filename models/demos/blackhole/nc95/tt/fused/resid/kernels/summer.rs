// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The core that adds the sums of all cores, computes the statistic of each row, and gives it back to all of them. The C++ kernels do this on every core.
//!
//! It starts when all sums are there, and adds them in the order of the cores, whatever the order in which they came: the result has the same bits in each run, and those of the C++ kernels.
#![forbid(unsafe_code)]
use crate::safe::*;
mod sums;
use sums::*;

kernel! {
    summer
    // N: the cores. INV: 1 / the numbers of a row of the hidden, EPS: both the bits of a float. NORM: 0: 1 / rms of each of SUMS reads. 1: the mean and 1 / the standard deviation, from the sums of x and x^2
    constants { N, SUMS, ROWS, INV, EPS, NORM }
    buffers {
        page:  Page  = 0, Live<Fp32>, Reader => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        // At the same address as the room for it at the others
        found: Found = 24, Fp32, Compute => Writer, push 1, pop 1, depth 1;
    }
    links { send: Statistics, sent by Writer: Found; }
    tensors { sums: Line<Fp32, PAGE> }
    args { added: Raised<ADDED>, to: Destinations<Statistics> }
}

fn summer(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let [page] = b.page.tx.reserve(dm).tiles();
        { zone!("wait for sums"); a.added.wait(dm, 1); }
        Filled::of([dm.reads(|r| r.segment(page, t.sums.numbers::<PAGE>(0, 0)))]).push();
    });
    k.compute(|c| {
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
    });
    k.writer(|dm| {
        let found = b.found.rx.wait(dm);
        zone!("send");
        b.send.send(dm, &found, a.to);
    });
}

use sfpu::*;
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
/// 1 / sqrt(x) for x > 0: the steps of tt-metal's `rsqrt_tile` for 32 bits (ckernel_sfpu_sqrt.h), without its cases for 0, infinity and x < 0. The statistic has EPS in it.
#[inline(always)]
fn inverse_root(x: vFloat) -> vFloat {
    let y = as_float(isub(splat(0x5f1110a0i32), as_int(shft(as_uint(x), -1))));
    let c = mul(neg(y), mul(x, y));
    let y = mul(y, mad(c, add(c, 2.2533049), 2.2825186));
    let rest = mad(neg(y), mul(x, y), 1.0);
    mad(rest, addexp(y, -1), y)
}
/// x without the bits that it loses in the C++ kernels. They repeat a statistic over the columns with the FPU, as hi * 1 + lo * 1, where hi has 9 bits after the point, and lo, the exact rest, goes through
/// SrcB, which keeps 10. `copy_column` keeps all bits; this is only to give the same ones.
#[inline(always)]
fn as_the_fpu(x: vFloat) -> vFloat {
    let hi = as_float(and(as_int(x), !0x3fffi32));
    add(hi, as_float(and(as_int(sub(x, hi)), !0x1fffi32)))
}
/// Each sum to the first row of its place
#[inline(always)]
fn totals(v: &WholeLanes<1>) {
    macro_rules! places { ($($s:literal $half:literal)*) => { $(if $s < SUMS && $half < ROWS { v.store(0, 0, 2 * $s + $half, total(v, 2 * $s + $half)) })* } }
    places!(0 0 0 1 1 0 1 1);
}
/// Row 0 gets the first statistic, row 16 the second, for the row of the hidden that is the column; all else 0.
#[inline(always)]
fn statistic(v: &WholeLanes<1>) {
    let (inv, eps) = (f32::from_bits(INV), f32::from_bits(EPS));
    each::<2>(#[inline(always)] |half| {
        let first = || eq(row(), 0);
        if half == 1 && ROWS == 1 { return }
        let a = mul(v.load::<vFloat>(0, 0, half), inv);
        let b = if SUMS == 2 { mul(v.load::<vFloat>(0, 0, 2 + half), inv) } else { a };
        let (a, b) = if NORM == 1 { (a, inverse_root(add(sub(b, mul(a, a)), eps))) } else { (inverse_root(add(a, eps)), if SUMS == 2 { inverse_root(add(b, eps)) } else { b }) };
        v.store(0, 0, half, select(first(), as_the_fpu(a), 0.0));
        v.store(0, 16, half, if SUMS == 2 { select(first(), as_the_fpu(b), 0.0) } else { splat(0.0) });
        if cfg!(wrong) { v.store(0, 0, half, mul(v.load::<vFloat>(0, 0, half), 1.0 + 1e-3)) }
    });
    let zero = splat(0.0);
    each::<4>(#[inline(always)] |place| each::<8>(#[inline(always)] |i| {
        if place > 1 || (ROWS == 1 && place == 1) || i % 4 != 0 { v.store(0, 4 * i, place, zero) }
    }));
}
