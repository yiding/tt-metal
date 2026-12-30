// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's product in safe Rust. A core has the jobs of one column (map.rs): each is one expert e and up to JOB tile rows of tokens. For each token
//!
//!     h = bf16(relu(LIMIT tanh(bf16(latent * w1[e]) / LIMIT))^2),   its sorted row = weight[token, e] * (h * w2[e])
//!
//! All tile rows of a job go through the two products together: each tile of the weights is read once. It is unpacked once for up to GROUP rows and multiplied with a tile of each. The sums go over the hidden columns in their order, which
//! settles the bits. Each of two cards has half of the hidden columns of every expert, so the rows are this half's part of the sum. The reader reads one column of the weights at a time: with several on the way it wasn't faster on the cards, as all cores read from the same eight banks (note
//! "2026-12-27 - nc95 moe_grouped in rust").
//!
//! CACHE: the weights are those in the expert cache, and its table's row for the layer has the place of each expert. count.rs has left only experts that have one.
//!
//! Rows without a token are 0 in all that is computed, and in the sorted rows.
//! So are those behind the last expert's, which nobody reads: each core writes a part of them whenever it waits for a product.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
#[path = "../../kernels/expert_format.rs"]
mod expert_format;
use expert_format::*;
mod relu_square;
use relu_square::*;

const LATENT: u32 = 24;
const EXPERTS: u32 = 512;
/// The hidden tiles that the card has of each expert
const HIDDEN: u32 = 64;
/// The most tile rows that are computed together: with a place for the routing weights Dst has no room for more
const GROUP: u32 = 3;
/// The most tile rows of a job, as in pages.rs: h of all of them is in L1
const JOB: u32 = 5;
/// Banks of DRAM, over which each expert's columns go. w1 has a column in one piece, w2 in pieces of `PIECE` tiles.
const BANKS: u32 = 8;
const PIECE: u32 = 32;
const PIECES: u32 = HIDDEN / PIECE;
/// Columns of w2 that are read together: 4 pieces of Bfp4 or 2 of Bfp8, about as many bytes. L1 has no room for more: beside the served model 63,712 bytes were left with Bfp4
/// (note "2026-12-28 - nc95 experts split by hidden columns")
const COLUMNS: u32 = 16 / WEIGHT_BITS / PIECES;
type Weight = <Bits<WEIGHT_BITS> as ExpertFormat>::Format;
/// Rows of the routing weights that are read together
const ROUTES: u32 = 8;
/// Numbers of a page of jobs, and the most jobs, as in map.rs
const JOBS_PAGE: u32 = 784;
const MOST: u32 = 64;
const WORDS: u32 = (2 + 2 * MOST).next_multiple_of(8);
/// The tile rows of all experts: in a page of jobs, as in map.rs, and in `plan`
const USED: u32 = JOBS_PAGE - 1;
const PLAN_USED: u32 = 1 + 2 * MOST;
/// In the sorted tokens: nothing
const NONE: u32 = u32::MAX;
/// In the table: not in the cache
const AWAY: u32 = 0xffff;

kernel! {
    moe_gemm
    // The experts' format: 4 (Bfp4) or 8 (Bfp8). ../rust.py says which fidelity it needs. CACHE: 1 with a table
    constants { WEIGHT_BITS, CACHE }
    buffers {
        jobs:    Jobs    = 0,  Line<U32, { JOBS_PAGE }>, Reader => Reader, push 1, pop 1, depth 1;
        // How many jobs, then first sorted row and rows of each
        plan:    Plan    = 1,  Line<U32, { WORDS }>, Reader => Compute, push 1, pop 1, depth 1, also plan2: Plan2 = 2 => Writer, pop 1;
        tokens:  Tokens  = 3,  Line<U32, 32>, Reader => Reader,  push JOB, pop JOB, depth JOB;
        // For some tokens: its row of the routing weights, in row token % 16, as reads need the same place in a face
        routes:  Routes  = 4,  Live<Fp32>, Reader  => Reader,  push ROUTES, pop ROUTES, depth ROUTES;
        lines:   Lines   = 5,  Line<Bf16, { LATENT * 32 }>, Reader => Compute, push 32, pop 32, depth 32;
        // x, product and h have only the tile rows that the job has, one after the other without gaps.
        x:       X       = 6,  Bf16,       Compute => Compute, push LATENT, pop LATENT * JOB, depth LATENT * JOB;
        w1:      W1      = 7,  Weight,       Reader  => Compute, push LATENT, pop LATENT, depth 3 * LATENT;
        w2:      W2      = 8,  Weight,       Reader  => Compute, push HIDDEN * COLUMNS, pop HIDDEN, depth 2 * HIDDEN * COLUMNS;
        product: Product = 9,  Bf16,       Compute => Compute, push 1, pop GROUP, depth 2 * GROUP;
        // The columns in the order in which they are computed, the job's tile rows of each
        h:       H       = 10, Bf16,       Compute => Compute, push 1, pop HIDDEN * JOB, depth HIDDEN * JOB;
        // Row i has the weight of token i in all columns. The tiles of tile rows that a job doesn't have have no data.
        weights: Weights = 12, Live<Fp32>, Reader  => Compute, push 1, pop JOB, depth 2 * JOB, unpack_to Dst;
        out:     Out     = 13, Fp32,       Compute => Writer,  push 1, pop 1, depth 2 * JOB;
        // A sorted row of zeros
        zeros:   Zeros   = 14, Line<Fp32, { LATENT * 32 }>, Writer => Writer, push 1, pop 1, depth 1;
        table:   Table   = 15, Line<U16, { if CACHE == 1 { EXPERTS } else { 16 } }>, Reader => Reader, push 1, pop 1, depth 1;
    }
    tensors { latent: Line<Bf16, { LATENT * 32 }>, jobs: Line<U32, { JOBS_PAGE }>, tokens: Line<U32, 32>, routing: Fp32, w1: Weight, w2: Weight, sorted: Line<Fp32, { LATENT * 32 }>, table: Line<U16, { if CACHE == 1 { EXPERTS } else { 16 } }> }
    args { core: u32 }
    // rows: of the prompt's form. capacity: tile rows of the sorted rows. entry: the row of the table
    shared { columns: u32, rows: u32, capacity: u32, entry: u32 }
}

/// With TT_LANG_ROWS the library looks at each load and store, and the constants would need a register too many between them: they are made again for each part, the same numbers.
macro_rules! squares { ($l:ident, $k:ident, $tile:literal: $($row:literal)*) => { $(let x = $l.load::<vFloat, $tile, $row>(); $l.store::<$tile, $row>(relu_square(x, if cfg!(TT_LANG_ROWS) { constants() } else { $k }));)* } }

fn moe_gemm(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    // Each core starts at another column of the weights, so that not all read from one bank.
    let hidden = |i: u32| (i + a.core) % HIDDEN;
    let column = |i: u32| (i + a.core) % LATENT;
    // Where hidden column n is in h
    let place = |n: u32| (n + HIDDEN - a.core % HIDDEN) % HIDDEN;

    k.reader(|dm| {
        assert!(a.core < a.columns && a.rows % 32 == 0);
        assert!(t.latent.pages() == a.rows && t.jobs.pages() == a.columns && t.tokens.pages() == a.capacity && t.sorted.pages() == a.capacity * 32 && t.routing.pages() == a.rows / 32 * (EXPERTS / 32));
        dm.reads(|r| r.page(b.jobs.tx.reserve(r), &t.jobs, a.core)).push();
        let jobs = b.jobs.rx.wait(dm);
        let job_number = |dm: &On<Reader>, i: u32| jobs.numbers(dm).get(i);
        let count = job_number(dm, 0).value();
        assert!(count <= MOST);
        b.plan.tx.reserve(dm).numbers(|i| if i == 0 { Element::new(count) } else if i == PLAN_USED { job_number(dm, USED) } else { let (job, what) = ((i - 1) / 2, (i - 1) % 2); if job < count { job_number(dm, 3 + 3 * job + what) } else { Element::new(0) } }).push();
        let table = (CACHE == 1).then(|| { dm.reads(|r| r.page(b.table.tx.reserve(r), &t.table, a.entry)).push(); b.table.rx.wait(dm) });
        for job in 0..count {
            let [expert, first, rows] = [0, 1, 2].map(|i| job_number(dm, 2 + 3 * job + i).value());
            let tiles = rows.div_ceil(32);
            assert!(expert < EXPERTS && tiles > 0 && tiles <= JOB);
            // Where its weights are
            let place = match &table { Some(table) => table.numbers(dm).get(expert).value(), None => expert };
            assert!(place != AWAY);
            dm.reads(|r| r.pages(b.tokens.tx.reserve(r), &t.tokens, |i| first + Ord::min(i, tiles - 1))).push();
            let tokens = b.tokens.rx.wait(dm);
            let token = |dm: &On<Reader>, tile: u32, i: u32| if tile * 32 + i < rows { tokens.lines(dm).get(tile, i).value() } else { NONE };
            for tile in 0..tiles { dm.reads(|r| r.pages_or_zeros(b.lines.tx.reserve(r), &t.latent, |i| { let token = token(r, tile, i); (token != NONE).then_some(token) })).push() }
            for i in 0..HIDDEN {
                let part = hidden(i);
                dm.reads(|r| r.runs(b.w1.tx.reserve(r), t.w1.shard(part % BANKS), 1, LATENT, |_| (0, (part / BANKS + place * (HIDDEN / BANKS)) * LATENT))).push();
            }
            for tile in 0..tiles {
                let mut weights = b.weights.tx.reserve(dm).by_rows();
                for at in (0..32).step_by(ROUTES as usize) {
                    if (at..at + ROUTES).all(|i| token(dm, tile, i) == NONE) { for i in at..at + ROUTES { weights.fill_row(0, i, Element::new(0.0)) } continue }
                    // For rows without a token the first one's is read again, and not used.
                    dm.reads(|r| r.tiles(b.routes.tx.reserve(r), |x, i| {
                        let token = token(r, tile, if token(r, tile, at + i) == NONE { 0 } else { at + i });
                        r.some_rows(x, token % 16, t.routing.rows_at::<1>(token / 32 * (EXPERTS / 32) + expert / 32, token % 32))
                    })).push();
                    let routes = b.routes.rx.wait(dm);
                    for i in at..at + ROUTES { weights.fill_row(0, i, match token(dm, tile, i) { NONE => Element::new(0.0), token => routes.view(dm, i - at).get(token % 16, expert % 32) }) }
                }
                weights.done().push();
            }
            for _ in tiles..JOB { b.weights.tx.reserve(dm).by_rows().done().push() }
            for i in (0..LATENT).step_by(COLUMNS as usize) {
                dm.reads(|r| r.runs_of(b.w2.tx.reserve(r), COLUMNS * PIECES, PIECE, |piece| {
                    let part = column(i + piece / PIECES) * PIECES + piece % PIECES;
                    (t.w2.shard(part % BANKS), (0, (part / BANKS + place * (PIECES * LATENT / BANKS)) * PIECE))
                })).push();
            }
        }
    });

    k.compute(|c| {
        let (mut xs, mut hs, mut products) = (b.x.partial(), b.h.partial(), b.product.partial());
        let plan = b.plan.rx.wait(&c.on);
        for job in 0..plan.number_at(&c.on, 0) {
            let tiles = plan.number_at(&c.on, 2 + 2 * job).div_ceil(32);
            let x = xs.fill(c, |c, p| for _ in 0..tiles { let lines = b.lines.rx.wait(&c.on); p.add(|to| c.tilize(&lines, to)) });
            // A hidden column of N tile rows of the job, from the at-th on
            macro_rules! hidden { ($c:ident $p:ident $w:ident $at:ident $n:literal: $($tile:literal)*) => { {
                let (c, p, w) = (&mut *$c, &mut *$p, &$w);
                let product = products.fill(c, |c, p| c.dst.section(|y: [Slot; $n]| {
                    let (mut matmul, mut sums) = (c.unpack.matmul_column::<X, W1, $n>(LATENT), y.map(FpuSum::from));
                    for n in 0..LATENT { sums = matmul.add(sums, &x, $at * LATENT + n, w, n).map(FpuSum::from) }
                    sums.map(FpuSum::value).into()
                }, |y| for y in y { p.add(|to| c.pack.tile(y, to)) }));
                c.dst.section(|y: [Slot; $n]| {
                    let y = c.unpack.copy().tiles(y, &product, 0);
                    c.sfpu.columns(Set::from_bits(!0), y, |l| {
                        let k = constants();
                        $(squares!(l, k, $tile: 0 4 8 12 16 20 24 28);)*
                    }).into()
                }, |y| for y in y { p.add(|to| c.pack.tile(y, to)) });
            } } }
            let h = hs.fill(c, |c, p| for _ in 0..HIDDEN {
                let w = b.w1.rx.wait(&c.on);
                for at in (0..tiles).step_by(GROUP as usize) { match tiles - at { 1 => hidden!(c p w at 1: 0), 2 => hidden!(c p w at 2: 0 1), _ => hidden!(c p w at 3: 0 1 2) } }
            });
            drop(x);
            let weights = b.weights.rx.wait(&c.on);
            // The same for a column of the result
            macro_rules! column { ($w:ident $at:ident $n:literal, $places:literal: $($y:ident $tile:literal)*) => { {
                c.dst.section(|places: [Slot; $places]| {
                    let (y, [free]) = split::<$n, 1, _>(places);
                    let (mut matmul, mut sums) = (c.unpack.matmul_column::<H, W2, $n>(1), y.map(FpuSum::from));
                    for n in 0..HIDDEN { sums = matmul.add(sums, &h, place(n) * tiles + $at, &$w, n).map(FpuSum::from) }
                    let [$($y),*] = sums;
                    let (mut copy, mut mul, free) = (c.unpack.copy(), c.sfpu.mul(), Spent::from(free));
                    $(let factor = copy.tile(free, &weights, $at + $tile); let $y = mul.apply($y.value(), &factor); let free = factor.spent();)*
                    let _ = free;
                    [$($y),*].into()
                }, |y| for y in y { c.pack.tile(y, b.out.tx.reserve(&c.on)).push() });
            } } }
            for _ in 0..LATENT {
                let w = b.w2.rx.wait(&c.on);
                for at in (0..tiles).step_by(GROUP as usize) { match tiles - at { 1 => column!(w at 1, 2: y0 0), 2 => column!(w at 2, 3: y0 0 y1 1), _ => column!(w at 3, 4: y0 0 y1 1 y2 2) } }
            }
        }
    });

    k.writer(|dm| {
        let plan = b.plan2.rx.wait(dm);
        b.zeros.tx.reserve(dm).numbers(|_| Element::new(0.0)).push();
        let zeros = b.zeros.rx.wait(dm);
        // This core's part of the rows behind the last expert's.
        let used = plan.numbers(dm).get(PLAN_USED).value() * 32;
        let mut rest = (used + a.core..a.capacity * 32).step_by(a.columns as usize);
        for job in 0..plan.numbers(dm).get(0).value() {
            let [first, rows] = [1, 2].map(|i| plan.numbers(dm).get(2 * job + i).value());
            // TT_METAL_RUST_FLAGS=--wrong: the first job's first two rows change places, for the check.
            let to = |row: u32| first * 32 + if cfg!(wrong) && a.core == 0 && job == 0 && row < 2 { 1 - row } else { row };
            // The rows without a token, each with one request, while the job's first tiles are computed
            dm.writes(|w| for row in rows..rows.next_multiple_of(32) { w.page(&zeros, &t.sorted, to(row)); });
            for i in 0..LATENT { for tile in 0..rows.div_ceil(32) {
                while !b.out.rx.ready(dm) { if let Some(row) = rest.next() { dm.writes(|w| { w.page(&zeros, &t.sorted, row); }) } }
                let out = b.out.rx.wait(dm);
                dm.writes(|w| for row in 0..Ord::min(rows - tile * 32, 32) { w.segment(&out, (0, row), &t.sorted, to(tile * 32 + row), column(i) * 32) });
            } }
        }
        dm.writes(|w| for row in rest { w.page(&zeros, &t.sorted, row); });
    });
}
