// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What the cores that share the hidden do for a norm, in ln.rs and step.rs: the sums of their own tiles, and the way of these to the summer.
use crate::kernel::{FOURS, TILES};
use crate::kernel::sums::*;
use crate::safe::{sfpu::*, *};

pub const ALL: Set = Set::from_bits(!0);
/// Groups of 4 rows, as the SFPU takes them. Their number is a constant, and how many rows of the last one there are an argument: one program for 1 to 4 rows, one for 5 to 8 and so on.
pub const GROUPS: usize = FOURS as usize;
/// Rows of these groups
pub const TOP: u32 = 4 * FOURS;
const _: () = assert!(FOURS >= 1 && FOURS <= 4);
/// Value 0 is the input, 1 + g the sums of group g. If there is no group g, the last one.
const fn of(g: usize) -> usize { if g < GROUPS { g + 1 } else { GROUPS } }

/// Stop if the program is for another number of groups than these rows need. One processor does it for all.
#[inline(always)]
pub fn check_rows(rows: u32) { assert!(rows + 3 >= TOP && rows <= TOP) }
/// x in the rows that there are and 0 in the others, for rows ROW to ROW + 3. LAST: rows of the last group, 1 to 4, a constant from `live_columns`
#[inline(always)]
pub fn live<const ROW: u32, const LAST: u32>(x: vFloat) -> vFloat { if ROW + 4 < TOP || LAST == 4 { x } else { select(lt(row(), LAST), x, 0.0) } }
/// `c.sfpu.columns(ALL, v, |x| body)` with the rows of the last group as the constant LAST for `live`. So the body is there four times. A number that is only known when the kernel runs would be about 25 instructions for each
/// place in Dst, as the RISC-V core has to make the SFPU's instructions with it. Whole groups are asked for once, before the pass, and are the same code as without all this; the others at each place.
macro_rules! live_columns {
    ($c:expr, $v:expr, $rows:expr, $LAST:ident, |$x:ident| $body:expr) => {
        if $rows == TOP { const $LAST: u32 = 4; $c.sfpu.columns(ALL, $v, #[inline(always)] |$x| $body) } else {
            let last = $rows + 4 - TOP;
            $c.sfpu.columns(ALL, $v, #[inline(always)] |$x| if last == 3 { const $LAST: u32 = 3; $body } else if last == 2 { const $LAST: u32 = 2; $body } else { const $LAST: u32 = 1; $body })
        }
    };
}
pub(crate) use live_columns;
/// 0 in the groups of rows of value 0 that this step doesn't have
#[inline(always)]
pub fn no_other_rows<const N: usize, M: Marks>(v: &Lanes<N, M>) {
    let zero = splat(0.0);
    macro_rules! rows { ($($r:literal)*) => { $(if $r >= TOP { v.store::<0, $r>(zero) })* } }
    rows!(4 8 12 16 20 24 28);
}

/// The sum of each row of the TILES tiles of x, and that of the squares: in the first column, the sums in rows 0 to 15, those of the squares in rows 16 to 31. Rows that this step doesn't have hold anything, NaN too: `send` doesn't read them.
///
/// `sum_row` adds the columns of rows 0 to 3 and 16 to 19 in one order, and those of the other rows in others. So that a row's sum doesn't depend on where the row is, each group is summed in these rows,
/// in a tile of its own.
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
        let v = c.sfpu.columns(Set::from_bits(1), v, #[inline(always)] |v| {
            macro_rules! group { ($($g:literal)*) => { $(if $g < GROUPS {
                v.store::<0, { 4 * $g }>(v.load::<vFloat, { of($g) }, 0>());
                v.store::<0, { 16 + 4 * $g }>(v.load::<vFloat, { of($g) }, 16>());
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
    dm: &mut Dm<Writer>, sums: &Front<P>, mut line: Ends<L>, to: &Tensor<Line<Fp32, PAGE>, N>, core: u32, count: u32, rows: u32, added: Raise<ADDED>,
) {
    {
        let sums = sums.view(dm, 0);
        line.tx.reserve(dm).numbers(|i| if i % LINE < rows && i / LINE < count { sums.get(i, 0) } else { Element::new(0.0) }).push();
    }
    let line = line.rx.wait(dm);
    dm.writes(|w| for s in 0..count { w.numbers(&line, LINE * s..LINE * (s + 1), to, 0, place(s, core)) });
    added.up(dm);
}
