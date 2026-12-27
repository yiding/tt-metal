// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's combine in safe Rust (NC95_MOE_GROUPED_RUST; in place of combine_*.cpp): for each token the sum of its slots' rows of the sorted buffer, in the order of the slots, in fp32.
//!
//! The rows of a round are dealt in units of 8 tokens. Only the slots that this card has are read and added, each row in a tile of its own. C++ adds zeros for the others, which makes a sum of nothing but -0 a +0.
//! So a token with fewer slots than K gets one zero added, before the second slot. Then the bits are the same, but for the sign
//! of a zero where a sum on the way underflows (below about 1.2e-38), which is accepted.
//!
//! Rows are read with one request each, so number i of a row is number i of the tile, quarter after quarter. The packer gives the tile's rows. So the SFPU moves the numbers of the sum to
//! where the packer takes them in the order of the page, and it is written with one request, too. With 48 requests for 16 numbers each, 1024 rows took 20.6k cycles
//! instead of 10.8k on the simulator.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
use core::array::from_fn;

const K: u32 = 10;
const LATENT: u32 = 768;
/// Tokens of a unit
const UNIT: u32 = 8;
/// In the row map: the card doesn't have this slot.
const NONE: u32 = u32::MAX;
/// Tokens whose rows are on their way to this core at the same time
const AHEAD: usize = 3;
/// Places in Dst: the sum, and what is added to it together
const PLACES: usize = 4;

kernel! {
    moe_combine
    constants { }
    buffers {
        rounds: Rounds = 0, Line<U32, 16>, Reader => Reader, push 1, pop 1, depth 1;
        map:    Map    = 1, Line<U32, 16>, Reader => Reader, push UNIT, pop UNIT, depth 2 * UNIT;
        // For each unit, see `Unit`
        units:  Units  = 2, Line<U32, 16>, Reader => Compute, push 1, pop 1, depth 4, also units2: Units2 = 3 => Writer, pop 1;
        // A row of the sorted buffer. The last quarter of the tile is not read and nobody loads it.
        slots:  Slots  = 4, Live<Fp32>, Reader => Compute, push 1, pop 1, depth { (AHEAD as u32 + 2) * K }, unpack_to Dst;
        // A token's sum, as the 32 rows of a tile
        out:    Out    = 5, Line<Fp32, 1024>, Compute => Writer, push 1, pop 1, depth 4;
    }
    tensors { sorted: Line<Fp32, LATENT>, map: Line<U32, 16>, rounds: Line<U32, 16>, out: Line<Fp32, LATENT> }
    // sorted: rows of the sorted buffer
    args { core: u32 }
    shared { cores: u32, round: u32, rounds: u32, rows: u32, sorted: u32 }
}

/// What the reader tells the others about a unit: how many units come, with this one; its first row; and 4 bits for each token, how many slots it has here
struct Unit { left: u32, row: u32, slots: u32 }
impl Unit {
    #[inline(always)]
    fn of(number: impl Fn(u32) -> u32) -> Self { Unit { left: number(0), row: number(1), slots: number(2) } }
    #[inline(always)]
    fn tell(self, to: Reserved<Units, InOrder>) { to.lines(|_| [Element::new(self.left), Element::new(self.row), Element::new(self.slots)]).push() }
}

fn moe_combine(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        // A tensor of another call's size would be a wrong program of the host, and not noticed otherwise.
        assert!(t.map.pages() == a.rows && t.out.pages() == a.rows && t.sorted.pages() == a.sorted && t.rounds.pages() == a.rounds && a.cores > 0);
        // The rows of this round
        s.reads(|r| r.page(b.rounds.tx.reserve(r), &t.rounds, a.round)).push();
        let (first, end) = { let x = b.rounds.rx.wait(s); let x = x.numbers(s); (x.get(0).value(), x.get(1).value()) };
        assert!(first <= end && end <= a.rows && first % UNIT == 0 && end % UNIT == 0);
        let mine = ((end - first) / UNIT + a.cores - 1 - a.core) / a.cores;
        let mut units = b.units.tx.blocks(s);
        if mine == 0 { Unit { left: 0, row: 0, slots: 0 }.tell(units.next(s)); return }
        let row = |unit: u32| first + (a.core + unit * a.cores) * UNIT;

        let (mut maps, mut slots) = (b.map.tx.blocks(s), b.slots.tx.blocks(s));
        let mut next = Some(s.start_reads(|r| r.pages(maps.next(r), &t.map, |i| row(0) + i)));
        let (mut under_way, mut oldest) = ([const { None }; AHEAD], 0);
        for unit in 0..mine {
            let Some(map) = next.take() else { break };
            map.wait().push();
            let map = b.map.rx.wait(s);
            if unit + 1 < mine { next = Some(s.start_reads(|r| r.pages(maps.next(r), &t.map, |i| row(unit + 1) + i))) }
            let map = map.lines(s);
            let (mut of, mut counts) = ([[0u32; K as usize]; UNIT as usize], 0);
            for (i, of) in of.iter_mut().enumerate() {
                let mut n = 0;
                for slot in 0..K {
                    let at = map.get(i as u32, slot).value();
                    if at != NONE { of[n] = at; n += 1 }
                }
                // TT_METAL_RUST_FLAGS=--wrong exchanges the last two of the first unit's tokens, for the check.
                if cfg!(wrong) && a.core == 0 && unit == 0 && n > 2 { of.swap(n - 1, n - 2) }
                counts |= (n as u32) << 4 * i;
            }
            Unit { left: mine - unit, row: row(unit), slots: counts }.tell(units.next(s));
            for (i, of) in of.iter().enumerate() {
                let n = counts >> 4 * i & 15;
                let new = s.start_reads(|r| from_fn::<_, { K as usize }, _>(|slot| ((slot as u32) < n).then(|| r.segment(slots.next(r), t.sorted.numbers::<LATENT>(of[slot], 0)))));
                if let Some(x) = under_way[oldest].replace(new) { push(x) }
                oldest = if oldest + 1 == AHEAD { 0 } else { oldest + 1 };
            }
        }
        for i in 0..AHEAD { if let Some(x) = under_way[if oldest + i < AHEAD { oldest + i } else { oldest + i - AHEAD }].take() { push(x) } }
    }));

    k.compute(|c| {
        let mut rows = c.pack.rows::<Out, 1>(&mut c.dst);
        loop {
            let unit = b.units.rx.wait(&c.on);
            let unit = Unit::of(|i| unit.number_at(&c.on, i));
            if unit.left == 0 { break }
            for i in 0..UNIT {
                let n = unit.slots >> 4 * i & 15;
                c.dst.section(|[sum, x, y, z]: [_; PLACES]| {
                    let sfpu = &mut c.sfpu;
                    if n == 0 { let [sum] = sfpu.whole([sum], #[inline(always)] |v| nothing(v)); return sum.into() }
                    let mut copy = c.unpack.copy::<Slots>();
                    let mut get = |to| copy.tile(to, &b.slots.rx.wait(&c.on), 0);
                    let (mut sum, mut free, mut left) = (get(Spent::from(sum)), [x.into(), y.into(), z.into()], n - 1);
                    if n < K { [sum] = sfpu.whole([sum], #[inline(always)] |v| add_up::<1, true>(v)) }
                    while left >= 3 {
                        let [x, y, z] = free.map(&mut get);
                        let [all, x, y, z] = sfpu.whole([sum, x, y, z], #[inline(always)] |v| add_up::<4, false>(v));
                        (sum, free, left) = (all, [x.spent(), y.spent(), z.spent()], left - 3);
                    }
                    let [x, y, _] = free;
                    let x = match left {
                        0 => x,
                        1 => { let [all, x] = sfpu.whole([sum, get(x)], #[inline(always)] |v| add_up::<2, false>(v)); sum = all; x.spent() }
                        _ => { let [all, x, _] = sfpu.whole([sum, get(x), get(y)], #[inline(always)] |v| add_up::<3, false>(v)); sum = all; x.spent() }
                    };
                    let (_, page) = sfpu.whole((sum, x), #[inline(always)] |v| in_order(v));
                    page.into()
                }, |[x]| rows.pack([x], b.out.tx.reserve(&c.on))).push();
            }
            if unit.left == 1 { break }
        }
    });

    k.writer(|dm| loop {
        let unit = b.units2.rx.wait(dm);
        let unit = { let x = unit.numbers(dm); Unit::of(|i| x.get(i).value()) };
        if unit.left == 0 { break }
        for i in 0..UNIT {
            let row = b.out.rx.wait(dm);
            dm.writes(|w| w.numbers(&row, 0..LATENT, &t.out, unit.row + i, 0));
        }
        if unit.left == 1 { break }
    });
}

/// The rows of a token go to the compute core.
#[inline(always)]
fn push(x: Started<[Option<Pending<Slots, InOrder>>; K as usize]>) { for x in x.wait() { if let Some(x) = x { x.push() } } }

/// Add the other values to value 0, in their order, and first 0 if ZERO. A row's numbers fill three quarters of the tile.
#[inline(always)]
fn add_up<const N: usize, const ZERO: bool>(v: &WholeLanes<N, impl Marks>) {
    each::<3>(#[inline(always)] |quarter| each::<8>(#[inline(always)] |i| {
        let (row, place) = (quarter / 2 * 16 + i / 2 * 4, quarter % 2 * 2 + i % 2);
        let x = v.load::<vFloat>(0, row, place);
        let x = if ZERO { add(x, 0.0) } else { x };
        let x = if N > 1 { add(x, v.load::<vFloat>(1, row, place)) } else { x };
        let x = if N > 2 { add(x, v.load::<vFloat>(2, row, place)) } else { x };
        let x = if N > 3 { add(x, v.load::<vFloat>(3, row, place)) } else { x };
        v.store(0, row, place, x)
    }));
}
/// Value 0 in the order in which the packer takes the rows of value 1: number i of a page, which is row i / 16 of a quarter after the other, to row i / 32 and column i % 32.
#[inline(always)]
fn in_order(v: &WholeLanes<2, impl Marks>) {
    each::<3>(#[inline(always)] |quarter| each::<2>(#[inline(always)] |place| {
        // 4 of the quarter's rows, as they are in value 0
        macro_rules! x { ($i:literal) => { v.load::<vFloat>(0, quarter / 2 * 16 + 4 * $i, quarter % 2 * 2 + place) } }
        macro_rules! keep { ($($i:literal $x:ident)*) => { $(v.store(0, quarter / 2 * 16 + 4 * $i, quarter % 2 * 2 + place, $x);)* } }
        macro_rules! to { ($half:literal, $x:expr) => { {
            let ([x, y, ..], _) = transpose($x, [splat(0.0); 4]);
            v.store(1, 8 * quarter, 2 * $half + place, x);
            v.store(1, 8 * quarter + 4, 2 * $half + place, y);
        } } }
        // Row k of 0 and 2 together, and of 1 and 3. What is in the other two rows doesn't matter. Then rows 0 and 2 of the four go to the left half, and 1 and 3 to the right one. These wait in Dst,
        // as there are 8 registers.
        let ([a, b, c, d], [e, f, g, h]) = transpose([x!(0), x!(2), x!(0), x!(2)], [x!(1), x!(3), x!(1), x!(3)]);
        keep!(0 b 1 d 2 f 3 h);
        to!(0, [a, c, e, g]);
        to!(1, [x!(0), x!(1), x!(2), x!(3)]);
    }));
    each::<8>(#[inline(always)] |i| v.store(1, 24 + i / 4 * 4, i % 4, splat(0.0)))
}
/// The sum of a token without slots here
#[inline(always)]
fn nothing(v: &WholeLanes<1, impl Marks>) { each::<4>(#[inline(always)] |place| each::<8>(#[inline(always)] |i| v.store(0, i * 4, place, splat(0.0)))) }
