// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The indexer's scores in safe Rust, for all rows of one to four lanes in one program. For each row and each key s that it can see
//!
//!     score[s] = bf16(relu(q0 . k_s) w0 + relu(q1 . k_s) w1 + relu(q2 . k_s) w2 + relu(q3 . k_s) w3)
//!
//! and minus infinity for the keys behind the row's position. The products and sums are in fp32.
//!
//! The reader of each core reads all lanes' positions and works out the same shares: each lane has a run of cores, and these its tiles of 32 keys. The top-k looks at the first `end` keys of a row, a number
//! that follows from the position alone; behind the last tile with a key that counts, the lane's cores fill them with minus infinity. What is behind `end` is not written, and nobody reads it.
//!
//! A tile of scores has the lane's rows where the query's tiles have them. Of up to 8 of them the packer makes rows of the page, so that a row is written with one request.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
use core::array::from_fn;
mod share;
use share::*;

const HEADS: u32 = 4;
/// Tiles of a head
const DIM: u32 = 4;
/// Tiles of keys whose scores are written together
const GROUP: u32 = 8;
/// Numbers of a row of these
const RUN: u32 = GROUP * 32;
/// Of the top-k: it looks at whole chunks, and at least at one
const CHUNK: u32 = 2048;
/// Numbers that a page of minus infinity has
const FILL: u32 = 2048;
const ALL: Set = Set::from_bits(!0);

kernel! {
    score
    // WIDTH: numbers of a row of the output. TABLE: of the page table
    constants { WIDTH, TABLE }
    buffers {
        // For each lane its rows' positions, and `base`
        at:      At      = 0, Part<Fp32, 16, 1>, Reader => Reader, push 1, pop 1, depth 8;
        given:   Given   = 1, Part<Fp32, 16, 4>, Reader => Reader, push 1, pop 1, depth 1;
        table:   Table   = 2, Line<I32, { TABLE }>, Reader => Reader, push 1, pop 1, depth 1;
        // Only the first 16 rows are read.
        q:       Q       = 3, Live<Bf16>, Reader => Compute, push { HEADS * DIM }, pop { HEADS * DIM }, depth { HEADS * DIM };
        // Tile 0: in each column the weights of head 0, and from row 16 on those of head 1; tile 1: of heads 2 and 3; tile 2: the rows' positions
        weights: Weights = 4, Live<Fp32>, Reader => Compute, push 3, pop 3, depth 3, unpack_to Dst;
        keys:    Keys    = 5, Bf16, Reader => Compute, push DIM, pop DIM, depth { 16 * DIM };
        // Numbers of bfloat16. With 32 bits they come back to Dst as they are: a copy of 16 bits goes through the FPU, which adds 2^-127 to the smallest ones (on cards, not in the simulator).
        scores:  Scores  = 6, Live<Fp32>, Compute => Compute, push 1, pop 1, depth GROUP, unpack_to Dst;
        // The first 16 rows of GROUP tiles
        rows:    Rows    = 7, Line<Bf16, { 16 * RUN }>, Compute => Writer, push 1, pop 1, depth 2;
        fill:    Fill    = 8, Line<Bf16, { FILL }>, Writer => Writer, push 1, pop 1, depth 1;
        length:  Length  = 9, Line<U32, 1>, Writer => Writer, push 1, pop 1, depth 1;
    }
    numbers { share: [u32; 6 + ROWS] = 10 from Reader; }
    tensors { q: Bf16, keys: Bf16, weights: Fp32, at: [Fp32; { 2 * LANES }], table: Line<I32, { TABLE }>, out: [Line<Bf16, { WIDTH }>; LANES], length: [Line<U32, 1>; LANES] }
    args { core: u32 }
    // at: the lanes' positions, then the tiles with their `base`. rows: of each lane. first: each lane's first row in the query. entry: its row of the page table, whose blocks have 1 << shift keys. The end of the search follows from the bucket: `fixed`, or if that is 0
    // the smallest one of least, 2 least, 4 least... that has base + add keys, but no more than most.
    shared { cores: u32, lanes: u32, rows: u32, first: [u32; LANES], entry: [u32; LANES], shift: u32, paged: bool, fixed: u32, add: u32, least: u32, most: u32 }
}

fn score(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        let lanes = a.lanes as usize;
        assert!(lanes <= LANES && a.lanes <= a.cores && a.core < a.cores && a.rows <= ROWS as u32 && t.q.pages() == HEADS * DIM && WIDTH % CHUNK == 0);
        let (mut at, mut keys) = (b.at.tx.blocks(s), b.keys.tx.blocks(s));
        let (given, got) = s.reads(|r| (r.part(b.given.tx.reserve(r), &t.weights, 0), from_fn::<_, { 2 * LANES }, _>(|i| {
            let (lane, base) = (i as u32 / 2, i % 2 == 1);
            (lane < a.lanes && !(base && a.fixed != 0)).then(|| r.part(at.next(r), &t.at.get(lane + if base { LANES as u32 } else { 0 }), 0))
        })));
        given.push();
        for x in got.into_iter().flatten() { x.push() }

        let mut of: [Share; LANES] = [Share { lane: 0, i: 0, n: 0, start: 0, end: 0, search: 0, positions: [0; ROWS] }; LANES];
        for of in &mut of[..lanes] {
            { let x = b.at.rx.wait(s); let x = x.view(s, 0); for r in 0..a.rows { of.positions[r as usize] = x.get(r, 0).value() as u32 } }
            let bucket = if a.fixed != 0 { a.fixed } else {
                let (x, mut bucket) = (b.at.rx.wait(s), a.least);
                let need = x.view(s, 0).get(0, 0).value() as u32 + a.add;
                while bucket < need { bucket *= 2 }
                bucket.min(a.most)
            };
            of.search = bucket.max(CHUNK).next_multiple_of(CHUNK);
            // As many as there are, if a position is behind the bucket
            of.end = of.tiles().min(bucket.max(CHUNK) / 32);
        }
        let mine = share(of, lanes, a.core, a.cores);
        b.share.tx.tell(s, mine.words());
        if mine.start == mine.end { return }

        let row = a.first[mine.lane];
        let mut under_way = Queue::<_, 7>::new();
        let table = a.paged.then(|| s.start_reads(|r| r.page(b.table.tx.reserve(r), &t.table, a.entry[mine.lane])));
        let q = s.start_reads(|r| r.tiles(b.q.tx.reserve(r), |x, i| r.some_rows(x, 0, t.q.rows::<0, 16>(i))));
        let mut weights = b.weights.tx.reserve(s).by_rows();
        {
            let given = b.given.rx.wait(s);
            let given = given.view(s, 0);
            // The SFPU takes 4 rows together. Those that aren't the lane's get numbers that change nothing.
            for r in row & !3..(row + a.rows).next_multiple_of(4) {
                let its = (r >= row && r < row + a.rows).then(|| r - row);
                for h in 0..HEADS { weights.fill_row(h / 2, 16 * (h % 2) + r, if its.is_some() { given.get(r, h) } else { Element::new(0.0) }) }
                weights.fill_row(2, r, Element::new(its.map_or(0.0, |i| mine.positions[i as usize] as f32)));
            }
        }
        weights.done().push();
        let table = table.map(|x| { x.wait().push(); b.table.rx.wait(s) });
        let table = table.as_ref().map(|x| x.numbers(s));
        let mut q = Some(q);
        for tile in mine.start..mine.end {
            let place = match &table { Some(x) => { let shift = a.shift - 5; (x.get(tile >> shift).value() as u32) << shift | tile & (1 << shift) - 1 } None => tile };
            under_way.add(s.start_reads(|r| r.pages(keys.next(r), &t.keys, |i| place * DIM + i)));
            if let Some(q) = q.take() { q.wait().push() }
        }
        while !under_way.poll() {}
    }));

    k.compute(|c| {
        let mine = Share::of(b.share.rx.get(&c.on));
        if mine.start == mine.end { return }
        let (q, weights) = (b.q.rx.wait(&c.on), b.weights.rx.wait(&c.on));
        // The groups of 4 rows that have the lane's
        let row = a.first[mine.lane];
        let live = row / 4..(row + a.rows).div_ceil(4);
        // Up to there all rows see all keys.
        let least = mine.positions[..a.rows as usize].iter().fold(u32::MAX, |least, &p| least.min(p));
        let mut first = mine.start;
        while first < mine.end {
            let tiles = GROUP.min(mine.end - first);
            for tile in first..first + tiles {
                let keys = b.keys.rx.wait(&c.on);
                let unseen = tile * 32 + 31 > least;
                c.dst.section(|[h0, h1, h2, h3, w0, w1]| {
                    let mut product = c.unpack.matmul_transposed();
                    let mut h = 0;
                    let [h0, h1, h2, h3] = [h0, h1, h2, h3].map(|x| {
                        let mut sum = FpuSum::from(x);
                        for d in 0..DIM { sum = product.tile(sum, &q, h * DIM + d, &keys, d).into() }
                        h += 1;
                        sum.value()
                    });
                    drop(product);
                    let [w0, w1] = c.unpack.copy().tiles([w0, w1], &weights, 0);
                    let [y, p, ..] = c.sfpu.columns(ALL, [h0, h1, h2, h3, w0, w1], |v| add_heads(v, live.start, live.end));
                    if unseen {
                        let p = c.unpack.copy().tile(p.spent(), &weights, 2);
                        // Not in the function: this conversion is a call, which no register of the SFPU outlives.
                        let keys = [0, 1, 16, 17].map(|column| (tile * 32 + column) as f32);
                        let [y, _] = c.sfpu.whole([y, p], #[inline(always)] |v| only_seen(v, live.start, live.end, keys));
                        return y.into()
                    }
                    y.into()
                }, |[y]| c.pack.tile(y, b.scores.tx.reserve(&c.on))).push();
            }
            let mut rows = c.pack.rows::<Rows, { GROUP as usize }>(&mut c.dst);
            c.dst.section(|x: [_; GROUP as usize]| {
                let mut i = 0;
                x.map(|x| {
                    i += 1;
                    // Without a tile: nobody reads this part of the rows.
                    if i <= tiles { c.unpack.copy().tile(x, &b.scores.rx.wait(&c.on), 0) } else { let [x] = c.sfpu.zeros([x]); x }
                }).into()
            }, |x| rows.pack(x, b.rows.tx.reserve(&c.on))).push();
            first += tiles
        }
    });

    k.writer(|dm| {
        let mine = Share::of(b.share.rx.get(dm));
        if mine.n == 0 { return }
        let (out, lane) = (t.out.get(mine.lane as u32), mine.lane as u32);
        assert!(out.pages() == a.rows && mine.search <= WIDTH);
        // The lane's cores have a part each of what no row can see.
        let from = mine.tiles().min(mine.search / 32);
        let part = (mine.search / 32 - from).div_ceil(mine.n);
        let (mut key, end) = ((from + mine.i * part) * 32, mine.search.min((from + (mine.i + 1) * part) * 32));
        if key < end { b.fill.tx.reserve(dm).numbers(|_| Element::new(-f32::INFINITY)).push() }
        if mine.i == 0 {
            b.length.tx.reserve(dm).numbers(|_| Element::new(mine.search)).push();
            let length = b.length.rx.wait(dm);
            dm.writes(|w| w.page(&length, &t.length.get(lane), 0));
        }
        let mut first = mine.start;
        while first < mine.end {
            let (tiles, rows) = (GROUP.min(mine.end - first), b.rows.rx.wait(dm));
            dm.writes(|w| for r in 0..a.rows {
                let start = (a.first[mine.lane] + r) * RUN;
                // TT_METAL_RUST_FLAGS=--wrong: the first row of lane 0 is that of the next keys
                let start = if cfg!(wrong) && lane == 0 && r == 0 && first == 0 { start + 32 } else { start };
                w.numbers(&rows, start..start + tiles * 32, &out, r, first * 32)
            });
            first += tiles
        }
        if key < end {
            let fill = b.fill.rx.wait(dm);
            dm.writes(|w| while key < end {
                let n = FILL.min(end - key);
                for r in 0..a.rows { w.numbers(&fill, 0..n, &out, r, key) }
                key += n
            });
        }
    });
}

macro_rules! groups { ($f:ident) => { $f!(0 16); $f!(4 20); $f!(8 24); $f!(12 28); } }
/// Values 0 to 3: a head's products each. 4 and 5: the heads' weights, see `weights`. The sum goes to value 0, in the groups of 4 rows from the first to before the last.
#[inline(always)]
fn add_heads(v: &Lanes<6>, first: u32, last: u32) {
    macro_rules! group { ($r:literal $r2:literal) => { if $r / 4 >= first && $r / 4 < last {
        let x = mul(max(v.load::<vFloat, 0, $r>(), 0.0), v.load::<vFloat, 4, $r>());
        let x = add(x, mul(max(v.load::<vFloat, 1, $r>(), 0.0), v.load::<vFloat, 4, $r2>()));
        let x = add(x, mul(max(v.load::<vFloat, 2, $r>(), 0.0), v.load::<vFloat, 5, $r>()));
        let x = add(x, mul(max(v.load::<vFloat, 3, $r>(), 0.0), v.load::<vFloat, 5, $r2>()));
        v.store::<0, $r>(bf16(x));
    } } }
    groups!(group);
}
/// Minus infinity for the keys behind a row's position, which is value 1. keys: of columns 0, 1, 16 and 17, the first ones of the four places
#[inline(always)]
fn only_seen(v: &WholeLanes<2, impl Marks>, first: u32, last: u32, keys: [f32; 4]) {
    each::<4>(#[inline(always)] |place| {
        let key = splat(keys[place as usize]);
        // The place's 8 columns are every second one.
        let key = select(column_bit::<0>(), add(key, 2.0), key);
        let key = select(column_bit::<1>(), add(key, 4.0), key);
        let key = select(column_bit::<2>(), add(key, 8.0), key);
        each::<4>(#[inline(always)] |group| if group >= first && group < last {
            v.store(0, 4 * group, place, select(le(key, v.load::<vFloat>(1, 4 * group, place)), v.load::<vFloat>(0, 4 * group, place), -f32::INFINITY))
        })
    })
}
