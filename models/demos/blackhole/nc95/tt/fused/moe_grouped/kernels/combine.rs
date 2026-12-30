// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's combine in safe Rust: for each token the sum of its slots' rows of the sorted buffer, in the order of the slots, in fp32.
//!
//! The tokens are dealt in units of 8. A token has all K slots or, behind the prompt's end, none; then its row is 0. Each slot's row is in a tile of its own.
//!
//! HOST: with the expert cache a token has only the slots whose expert is in it. The host computes the others and gives their sum, a row for each token, which comes
//! first here. A token that has all slots doesn't need it, and a row before `front` or from `real` on is 0 whatever the host's rows have there.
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
/// In the row map: the token has no slots.
const NONE: u32 = u32::MAX;
/// Tokens whose rows are on their way to this core at the same time
const AHEAD: usize = 3;
/// Places in Dst: the sum, and what is added to it together
const PLACES: usize = 4;

kernel! {
    moe_combine
    // HOST: 1 with the host's rows
    constants { HOST }
    buffers {
        map:    Map    = 1, Line<U32, 16>, Reader => Reader, push UNIT, pop UNIT, depth 2 * UNIT;
        // For each unit, see `Unit`
        units:  Units  = 2, Line<U32, 16>, Reader => Compute, push 1, pop 1, depth 4, also units2: Units2 = 3 => Writer, pop 1;
        // A row of the sorted buffer. The last quarter of the tile is not read and nobody loads it.
        slots:  Slots  = 4, Live<Fp32>, Reader => Compute, push 1, pop 1, depth { (AHEAD as u32 + 2) * K }, unpack_to Dst;
        // A token's sum, as the 32 rows of a tile
        out:    Out    = 5, Line<Fp32, 1024>, Compute => Writer, push 1, pop 1, depth 4;
    }
    tensors { sorted: Line<Fp32, LATENT>, map: Line<U32, 16>, out: Line<Fp32, LATENT>, host: Line<Fp32, LATENT> }
    // sorted: rows of the sorted buffer. front, real: the tokens that count, only for HOST
    args { core: u32 }
    shared { cores: u32, rows: u32, sorted: u32, front: u32, real: u32 }
}

/// What the reader tells the others about a unit: how many units come, with this one; its first row; and how many rows each token has to add, 4 bits for each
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
        assert!(t.map.pages() == a.rows && t.out.pages() == a.rows && t.sorted.pages() == a.sorted && a.cores > 0 && a.rows % UNIT == 0);
        let mine = (a.rows / UNIT + a.cores - 1 - a.core) / a.cores;
        let mut units = b.units.tx.blocks(s);
        if mine == 0 { Unit { left: 0, row: 0, slots: 0 }.tell(units.next(s)); return }
        let row = |unit: u32| (a.core + unit * a.cores) * UNIT;

        let (mut maps, mut slots) = (b.map.tx.blocks(s), b.slots.tx.blocks(s));
        let mut next = Some(s.start_reads(|r| r.pages(maps.next(r), &t.map, |i| row(0) + i)));
        let (mut under_way, mut oldest) = ([const { None }; AHEAD], 0);
        for unit in 0..mine {
            let Some(map) = next.take() else { break };
            map.wait().push();
            let map = b.map.rx.wait(s);
            if unit + 1 < mine { next = Some(s.start_reads(|r| r.pages(maps.next(r), &t.map, |i| row(unit + 1) + i))) }
            let map = map.lines(s);
            let has = |i: u32, slot: u32| map.get(i, slot).value() != NONE;
            // For HOST: a token's slots, and whether it has the host's row, too
            let from_host = |i: u32| { let token = row(unit) + i; token >= a.front && token < a.real && !(0..K).all(|slot| has(i, slot)) };
            let rows_of = |i: u32| if HOST == 1 { (0..K).filter(|slot| has(i, *slot)).count() as u32 + from_host(i) as u32 } else if has(i, 0) { K } else { 0 };
            let have = (0..UNIT).fold(0, |have, i| have | rows_of(i) << 4 * i);
            Unit { left: mine - unit, row: row(unit), slots: have }.tell(units.next(s));
            // A token without slots takes its turn, too: otherwise rows of tokens before it are never pushed while the compute core waits for them.
            for i in 0..UNIT {
                // TT_METAL_RUST_FLAGS=--wrong exchanges the last two slots of the first unit's tokens, for the check.
                let slot = |slot: u32| if cfg!(wrong) && a.core == 0 && unit == 0 && slot >= K - 2 { 2 * K - 3 - slot } else { slot };
                let count = have >> 4 * i & 15;
                let new = (count != 0).then(|| s.start_reads(|r| {
                    let (mut next, mut host) = (0, HOST == 1 && from_host(i));
                    from_fn::<_, { K as usize }, _>(|n| {
                        if HOST == 1 {
                            if n as u32 >= count { return None }
                            if host { host = false; return Some(r.segment(slots.next(r), t.host.numbers::<LATENT>(row(unit) + i, 0))) }
                            while !has(i, slot(next)) { next += 1 }
                        }
                        next += 1;
                        Some(r.segment(slots.next(r), t.sorted.numbers::<LATENT>(map.get(i, slot(next - 1)).value(), 0)))
                    })
                }));
                if let Some(x) = core::mem::replace(&mut under_way[oldest], new) { push(x) }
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
                c.dst.section(|[sum, x, y, z]: [_; PLACES]| {
                    let sfpu = &mut c.sfpu;
                    let mut left = unit.slots >> 4 * i & 15;
                    if left == 0 { let [sum] = sfpu.whole([sum], #[inline(always)] |v| nothing(v)); return sum.into() }
                    let mut copy = c.unpack.copy::<Slots>();
                    let mut get = |to| copy.tile(to, &b.slots.rx.wait(&c.on), 0);
                    let (mut sum, mut free) = (get(Spent::from(sum)), [x.into(), y.into(), z.into()]);
                    const { assert!(K % 3 == 1) }
                    left -= 1;
                    for _ in 0..K / 3 {
                        if HOST == 1 && left == 0 { break }
                        // Places for which there is no row are 0.
                        let [x, y, z] = free.map(|to| if HOST == 0 || left > 0 { left -= 1; get(to) } else { let [x] = sfpu.whole([to], #[inline(always)] |v| nothing(v)); x });
                        let [all, x, y, z] = sfpu.whole([sum, x, y, z], #[inline(always)] |v| add_up(v));
                        (sum, free) = (all, [x.spent(), y.spent(), z.spent()]);
                    }
                    let [x, ..] = free;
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

/// Add the other values to value 0, in their order. A row's numbers fill three quarters of the tile.
#[inline(always)]
fn add_up(v: &WholeLanes<{ PLACES }, impl Marks>) {
    each::<3>(#[inline(always)] |quarter| each::<8>(#[inline(always)] |i| {
        let (row, place) = (quarter / 2 * 16 + i / 2 * 4, quarter % 2 * 2 + i % 2);
        let x = add(v.load::<vFloat>(0, row, place), v.load::<vFloat>(1, row, place));
        let x = add(add(x, v.load::<vFloat>(2, row, place)), v.load::<vFloat>(3, row, place));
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
/// The sum of a token without slots
#[inline(always)]
fn nothing(v: &WholeLanes<1, impl Marks>) { each::<4>(#[inline(always)] |place| each::<8>(#[inline(always)] |i| v.store(0, i * 4, place, splat(0.0)))) }
