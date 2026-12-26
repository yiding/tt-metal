// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What the cores that share the hidden do for a norm, in ln.rs and step.rs: the sums of their own tiles, and the way of these to the summer.
use crate::kernel::{ROWS, TILES};
use crate::kernel::sums::*;
use crate::safe::{sfpu::*, *};

pub const ALL: Set = Set::from_bits(!0);
/// Groups of 4 rows
pub const GROUPS: usize = ROWS.div_ceil(4) as usize;
/// Value 0 is the input, 1 + g the sums of group g. If there is no group g, the last one.
const fn of(g: usize) -> usize { if g < GROUPS { g + 1 } else { GROUPS } }

/// x in the lanes of rows below ROWS and 0 in the others, for rows ROW to ROW + 3
#[inline(always)]
pub fn live<const ROW: u32>(x: vFloat) -> vFloat { if ROWS >= ROW + 4 { x } else { select(lt(row(), ROWS.saturating_sub(ROW)), x, 0.0) } }
/// 0 in the groups of rows of value 0 that this step doesn't have
#[inline(always)]
pub fn no_other_rows<const N: usize, M: Marks>(v: &Lanes<N, M>) {
    let zero = splat(0.0);
    macro_rules! rows { ($($r:literal)*) => { $(if $r >= ROWS { v.store::<0, $r>(zero) })* } }
    rows!(4 8 12 16 20 24 28);
}

/// The sum of each row of the TILES tiles of x, and that of the squares: in the first column, the sums in rows 0 to 15, those of the squares in rows 16 to 31.
///
/// `sum_row` adds the columns of rows 0 to 3 and 16 to 19 in one order, and those of the other rows in others. So that a row's sum doesn't depend on where the row is, each group is summed in these rows,
/// in a tile of its own. This is the order of the C++ kernels too (row_sum.h).
pub fn sums(c: &mut Trisc, x: &Front<impl Input>, out: &mut Producer<impl Output>) {
    #[inline(always)]
    fn add_tile<const FIRST: bool, const N: usize, M: Marks>(v: &Lanes<N, M>) {
        macro_rules! group { ($($g:literal)*) => { $(if $g < GROUPS {
            let x = v.load::<vFloat, 0, { 4 * $g }>();
            let square = mul(x, x);
            v.store::<{ of($g) }, 0>(if FIRST { x } else { add(v.load::<vFloat, { of($g) }, 0>(), x) });
            v.store::<{ of($g) }, 16>(if FIRST { square } else { add(v.load::<vFloat, { of($g) }, 16>(), square) });
        })* } }
        group!(0 1 2 3);
    }
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |slots: [_; GROUPS + 1], _| {
        // The first tile to all places, so that nothing is loaded from a place without data.
        let mut v = { let mut copy = c.unpack.copy(); slots.map(#[inline(always)] |to| copy.tile(to, x, 0)) };
        v = c.sfpu.columns(ALL, v, |v| add_tile::<true, _, _>(v));
        for i in 1..TILES {
            let mut copy = c.unpack.copy();
            let mut first = true;
            v = v.map(#[inline(always)] |v| if core::mem::take(&mut first) { copy.tile(v.spent(), x, i) } else { v });
            v = c.sfpu.columns(ALL, v, |v| add_tile::<false, _, _>(v));
        }
        let mut sum = c.sfpu.sum_row();
        let mut first = true;
        let v = v.map(#[inline(always)] |v| if core::mem::take(&mut first) { v } else { sum.apply(v) });
        let v = c.sfpu.columns(Set::from_bits(1), v, |v| {
            macro_rules! group { ($($g:literal)*) => { $(if $g < GROUPS {
                v.store::<0, { 4 * $g }>(live::<{ 4 * $g }>(v.load::<vFloat, { of($g) }, 0>()));
                v.store::<0, { 16 + 4 * $g }>(live::<{ 4 * $g }>(v.load::<vFloat, { of($g) }, 16>()));
            })* } }
            group!(0 1 2 3);
        });
        let mut v = v.into_iter();
        let Some(sums) = v.next() else { unreachable!() };
        sums.into()
    }).push();
}

/// This core's sums to its places in the page of the summer, with 0 for the rows that this step doesn't have, then tell the summer.
#[inline(always)]
pub fn send<P: Buffer<Format = Fp32, To = Writer>, L: Buffer<Format = Line<Fp32, 32>, From = Writer, To = Writer>, const N: usize>(
    dm: &mut Dm<Writer>, sums: &Front<P>, mut line: Ends<L>, to: &Tensor<Line<Fp32, PAGE>, N>, core: u32, count: u32, added: Raise<ADDED>,
) {
    {
        let sums = sums.view(dm, 0);
        line.tx.reserve(dm).numbers(|i| if i % LINE < ROWS && i / LINE < count { sums.get(i, 0) } else { Element::new(0.0) }).push();
    }
    let line = line.rx.wait(dm);
    dm.writes(|w| for s in 0..count { w.numbers(&line, LINE * s..LINE * (s + 1), to, 0, place(s, core)) });
    added.up(dm);
}
