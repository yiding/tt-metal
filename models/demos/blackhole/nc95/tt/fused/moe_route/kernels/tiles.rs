// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's router tail in safe Rust, with rows.rs in place of the C++ kernels (NC95_ROUTE_RUST=1; the tensors are the same). On each of these cores: the keys of one tile of experts,
//! sigmoid(logits) + bias, for all rows, and each row's ten best of them, which go to the core of that row. A tile has two such cores, with half of the rows each.
//!
//! The SFPU sorts the 32 keys of each row, eight rows at once, so this hardly depends on the number of rows. Its sort leaves equal keys in any order: the data movement cores, which take
//! the scores of the ten from the tile anyway, put them in the order of their numbers. All 32 are there for that, so also those of more than ten equal ones are right.
//! The note "2026-12-26 - nc95 moe_route in rust" has the design and its numbers.
#![forbid(unsafe_code)]
use crate::safe::*;
mod links;
use links::*;

/// The rows that are read, as the SFPU computes with four together.
const LIVE: u32 = ROWS.next_multiple_of(4);

kernel! {
    route_tiles
    // LINES: the most rows that one processor sends
    constants { ROWS, LINES }
    buffers {
        logits: Logits = 0, Live<Fp32>, Reader => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        bias:   Bias   = 1, Live<Fp32>, Writer => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        // As bits: the scores, one row for each row. Then the sorted keys and their experts, one column for each row.
        sorted: Sorted = 2, U32, Compute => Reader, push 3, pop 3, depth 3, also sorted2: Sorted2 = 3 => Writer, pop 3;
        lists:  Lists  = 4, TenBest, Reader => Reader, push LINES, pop LINES, depth LINES;
        lists2: Lists2 = 5, TenBest, Writer => Writer, push LINES, pop LINES, depth LINES;
    }
    links { to: ByReaders, scattered by Reader: Lists; to2: ByWriters, scattered by Writer: Lists2; }
    tensors { logits: Fp32, bias: Fp32 }
    // The rows that the reader sends, and those of the writer: line i is the i-th of them.
    args { tile: u32, by_reader: u32, to: Places<ByReaders>, by_writer: u32, to2: Places<ByWriters> }
}

fn route_tiles(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        { zone!("read logits"); dm.reads(|r| r.tiles(b.logits.tx.reserve(r), |x, _| r.some_rows(x, 0, t.logits.rows::<0, LIVE>(a.tile)))).push() }
        let sorted = { zone!("wait"); b.sorted.rx.wait(dm) };
        { zone!("lists"); b.lists.tx.reserve(dm).lines(lists(dm, &sorted, a.by_reader)).push() }
        zone!("send");
        b.to.scatter(dm, &b.lists.rx.wait(dm), a.to);
    });
    k.compute(|c| {
        let (logits, bias) = { zone!("wait for inputs"); (b.logits.rx.wait(c), b.bias.rx.wait(c)) };
        zone!("keys and sort");
        c.dst.section(|[x, y, i]| {
            let (x, y) = (c.unpack.copy().tile(x, &logits, 0), c.unpack.copy().tile(y, &bias, 0));
            let scores = c.sfpu.sigmoid_rows::<LIVE>().apply(x);
            let keys = c.sfpu.add_rows::<LIVE>().apply(y, &scores);
            let keys = c.unpack.transpose_value().apply(keys);
            let mut sort = c.sfpu.sort_columns_fast(Set::from_bits(a.by_reader | a.by_writer));
            let experts = sort.numbers(i, a.tile * 32);
            let [keys, experts] = sort.all(keys, experts);
            [scores, keys, experts].into()
        }, |[scores, keys, experts]| c.pack.tiles([scores, keys, experts], b.sorted.tx.reserve(&c.on))).push();
    });
    k.writer(|dm| {
        { zone!("read bias"); dm.reads(|r| r.tiles(b.bias.tx.reserve(r), |x, _| r.some_rows(x, 0, t.bias.rows::<0, LIVE>(a.tile)))).push() }
        let sorted = { zone!("wait"); b.sorted2.rx.wait(dm) };
        { zone!("lists"); b.lists2.tx.reserve(dm).lines(lists(dm, &sorted, a.by_writer)).push() }
        zone!("send");
        b.to2.scatter(dm, &b.lists2.rx.wait(dm), a.to2);
    });
}

/// Line i: the list of the i-th of these rows, or zeros if there are fewer.
#[inline(always)]
fn lists<'s, B: Buffer<Format = U32, To: DataMovement>>(dm: &On<B::To>, sorted: &'s Front<B>, rows: u32) -> impl FnMut(u32) -> [Element<U32>; 3 * N] + use<'s, B> {
    let (scores, keys, experts) = (sorted.view(dm, 0), sorted.view(dm, 1), sorted.view(dm, 2));
    let mut rows = rows;
    move |_| {
        if rows == 0 { return [Element::new(0); 3 * N] }
        let row = rows.trailing_zeros();
        rows &= rows - 1;
        list(&scores, &keys, &experts, row)
    }
}
#[inline(never)]
fn list(scores: &View<U32>, keys: &View<U32>, experts: &View<U32>, row: u32) -> [Element<U32>; 3 * N] {
    let mut list = [Element::new(0); 3 * N];
    // With the eleventh: ten different ones can still have an equal one behind them.
    let key: [u32; N + 1] = core::array::from_fn(#[inline(always)] |i| keys.get(i as u32, row).value());
    let mut equal = false;
    for i in 0..N { equal |= key[i] == key[i + 1] }
    if equal && !cfg!(wrong) { in_order(&mut list, keys, experts, row) } else {
        for i in 0..N { (list[i], list[N + i]) = (Element::new(ordered(key[i])), experts.get(i as u32, row)) }
    }
    for i in 0..N { list[2 * N + i] = scores.get(row, list[N + i].value() % 32) }
    list
}
/// The ten best of 32 sorted keys if some are equal: of those, the lower expert goes first. The keys and experts of `list`.
#[inline(never)]
fn in_order(list: &mut [Element<U32>; 3 * N], keys: &View<U32>, experts: &View<U32>, row: u32) {
    let mut n = 0;
    for i in 0..32 {
        let (key, expert) = (ordered(keys.get(i, row).value()), experts.get(i, row).value());
        let before = |list: &[Element<U32>; 3 * N], at: usize| { let k = list[at].value(); k > key || k == key && list[N + at].value() < expert };
        if n == N {
            // Those that follow are smaller still.
            if list[N - 1].value() > key { return }
            if before(list, N - 1) { continue }
        } else { n += 1 }
        let mut at = n - 1;
        while at > 0 && !before(list, at - 1) { (list[at], list[N + at]) = (list[at - 1], list[N + at - 1]); at -= 1 }
        (list[at], list[N + at]) = (Element::new(key), Element::new(expert));
    }
}
/// The bits of a float as a whole number with the same order: below 2^31 if it is negative.
#[inline(always)]
fn ordered(bits: u32) -> u32 { if bits >> 31 != 0 { !bits } else { bits | 1 << 31 } }
