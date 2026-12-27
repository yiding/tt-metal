// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's product in safe Rust (in place of gemm_reader, gemm_compute and gemm_writer.cpp). A core has the jobs of one column (map.rs): each is one expert e and up to JOB tile rows of tokens. For each token
//!
//!     h = bf16(relu(LIMIT tanh(bf16(latent * w1[e]) / LIMIT))^2),   its sorted row = weight[token, e] * (h * w2[e])
//!
//! h goes in quarters of 32 tiles, as w2 is stored: 32 hidden columns of w1, then that quarter's part of the 24 columns of w2, whose sums are kept with all 32 bits until the next quarter. So a job needs little L1, and its
//! weights are read once. The sums go over the hidden columns in their order, as C++'s do, so the bits are the same.
//!
//! Rows without a token are 0 in all that is computed, and so in the sorted rows. C++ leaves what is in L1 there and doesn't write them.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
mod relu_square;
use relu_square::*;

const LATENT: u32 = 24;
const HIDDEN: u32 = 32;
const QUARTERS: u32 = 4;
/// Banks of DRAM, over which each expert's columns go
const BANKS: u32 = 8;
/// Numbers of a page of jobs, and the most jobs, as in map.rs
const JOBS_PAGE: u32 = 784;
const MOST: u32 = 64;
const WORDS: u32 = (1 + 2 * MOST).next_multiple_of(8);
/// In the sorted tokens: nothing
const NONE: u32 = u32::MAX;

kernel! {
    moe_gemm
    // LOCAL: the card's experts. JOB: the most tile rows of a job.
    constants { LOCAL, JOB }
    buffers {
        jobs:    Jobs    = 0,  Line<U32, { JOBS_PAGE }>, Reader => Reader, push 1, pop 1, depth 1;
        // How many jobs, then first sorted row and rows of each
        plan:    Plan    = 1,  Line<U32, { WORDS }>, Reader => Compute, push 1, pop 1, depth 1, also plan2: Plan2 = 2 => Writer, pop 1;
        tokens:  Tokens  = 3,  Line<U32, 32>, Reader => Reader,  push JOB, pop JOB, depth JOB;
        // For each token of a tile row: its row of the routing weights, in row token % 16, as reads need the same place in a face
        routes:  Routes  = 4,  Live<Fp32>, Reader  => Reader,  push 32, pop 32, depth 32;
        lines:   Lines   = 5,  Line<Bf16, { LATENT * 32 }>, Reader => Compute, push 32, pop 32, depth 64;
        x:       X       = 6,  Bf16,       Compute => Compute, push LATENT, pop LATENT * JOB, depth LATENT * JOB;
        w1:      W1      = 7,  Bfp4,       Reader  => Compute, push LATENT, pop LATENT, depth 3 * LATENT;
        w2:      W2      = 8,  Bfp4,       Reader  => Compute, push HIDDEN, pop HIDDEN, depth 3 * HIDDEN;
        product: Product = 9,  Bf16,       Compute => Compute, push 1, pop 1, depth 2;
        // The quarter's columns in the order in which they are computed, JOB tiles of each. For tile rows that a job doesn't have there are copies of its last one.
        h:       H       = 10, Bf16,       Compute => Compute, push 1, pop HIDDEN * JOB, depth HIDDEN * JOB;
        sums:    Sums_   = 11, Fp32,       Compute => Compute, push 1, pop 1, depth LATENT * JOB + 1, unpack_to Dst;
        // Row i has the weight of token i in all columns.
        weights: Weights = 12, Live<Fp32>, Reader  => Compute, push JOB, pop JOB, depth 2 * JOB, unpack_to Dst;
        out:     Out     = 13, Fp32,       Compute => Writer,  push 1, pop 1, depth 4;
    }
    tensors { latent: Line<Bf16, { LATENT * 32 }>, jobs: Line<U32, { JOBS_PAGE }>, tokens: Line<U32, 32>, routing: Fp32, w1: Bfp4, w2: Bfp4, sorted: Line<Fp32, { LATENT * 32 }> }
    args { core: u32 }
    // rows: of the prompt's form. capacity: tile rows of a round
    shared { columns: u32, round: u32, rounds: u32, rows: u32, capacity: u32 }
}

fn moe_gemm(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    // Each core starts at another column of the weights, so that not all read from one bank.
    let hidden = |i: u32| (i + a.core) % HIDDEN;
    let column = |i: u32| (i + a.core) % LATENT;
    // Where hidden column n of a quarter is in h
    let place = |n: u32| (n + HIDDEN - a.core % HIDDEN) % HIDDEN;

    k.reader(|dm| dm.scope(|s| {
        assert!(a.core < a.columns && a.round < a.rounds && a.rows % 32 == 0);
        assert!(t.latent.pages() == a.rows && t.jobs.pages() == a.rounds * a.columns && t.tokens.pages() == a.rounds * a.capacity && t.sorted.pages() == a.capacity * 32 && t.routing.pages() == a.rows / 32 * (LOCAL / 32));
        s.reads(|r| r.page(b.jobs.tx.reserve(r), &t.jobs, a.round * a.columns + a.core)).push();
        let jobs = b.jobs.rx.wait(s);
        let jobs = jobs.numbers(s);
        let count = jobs.get(0).value();
        assert!(count <= MOST);
        b.plan.tx.reserve(s).numbers(|i| if i == 0 { Element::new(count) } else { let (job, what) = ((i - 1) / 2, (i - 1) % 2); if job < count { jobs.get(3 + 3 * job + what) } else { Element::new(0) } }).push();
        let (mut w1, mut w2) = (b.w1.tx.blocks(s), b.w2.tx.blocks(s));
        for job in 0..count {
            let [expert, first, rows] = [0, 1, 2].map(|i| jobs.get(2 + 3 * job + i).value());
            let tiles = rows.div_ceil(32);
            assert!(expert < LOCAL && tiles > 0 && tiles <= JOB);
            s.reads(|r| r.pages(b.tokens.tx.reserve(r), &t.tokens, |i| a.round * a.capacity + first + Ord::min(i, tiles - 1))).push();
            let tokens = b.tokens.rx.wait(s);
            let tokens = tokens.lines(s);
            let token = |tile: u32, i: u32| if tile * 32 + i < rows { tokens.get(tile, i).value() } else { NONE };
            for tile in 0..JOB { s.reads(|r| r.pages_or_zeros(b.lines.tx.reserve(r), &t.latent, |i| { let token = token(tile, i); (token != NONE).then_some(token) })).push() }
            let mut weights = b.weights.tx.reserve(s).by_rows();
            for tile in 0..JOB {
                if tile < tiles {
                    // For rows without a token the first one's is read again, and not used.
                    s.reads(|r| r.tiles(b.routes.tx.reserve(r), |x, i| { let token = token(tile, if token(tile, i) == NONE { 0 } else { i }); r.some_rows(x, token % 16, t.routing.rows_at::<1>(token / 32 * (LOCAL / 32) + expert / 32, token % 32)) })).push();
                    let routes = b.routes.rx.wait(s);
                    for i in 0..32 { weights.fill_row(tile, i, if token(tile, i) == NONE { Element::new(0.0) } else { routes.view(s, i).get(token(tile, i) % 16, expert % 32) }) }
                } else { for i in 0..32 { weights.fill_row(tile, i, Element::new(0.0)) } }
            }
            weights.done().push();
            for quarter in 0..QUARTERS {
                let mut reads = Queue::<_, 1>::new();
                for i in 0..HIDDEN {
                    let part = quarter * HIDDEN + hidden(i);
                    reads.add(s.start_reads(|r| r.runs(w1.next(r), t.w1.shard(part % BANKS), 1, LATENT, |_| (0, (part / BANKS + expert * (QUARTERS * HIDDEN / BANKS)) * LATENT))));
                }
                reads.wait();
                let mut reads = Queue::<_, 1>::new();
                for i in 0..LATENT {
                    let part = column(i) * QUARTERS + quarter;
                    reads.add(s.start_reads(|r| r.runs(w2.next(r), t.w2.shard(part % BANKS), 1, HIDDEN, |_| (0, (part / BANKS + expert * (QUARTERS * LATENT / BANKS)) * HIDDEN))));
                }
                reads.wait();
            }
        }
    }));

    k.compute(|c| {
        let plan = b.plan.rx.wait(&c.on);
        for job in 0..plan.number_at(&c.on, 0) {
            let tiles = plan.number_at(&c.on, 2 + 2 * job).div_ceil(32);
            for _ in 0..JOB { let lines = b.lines.rx.wait(&c.on); c.tilize(&lines, b.x.tx.reserve(&c.on)).push() }
            let x = b.x.rx.wait(&c.on);
            let weights = b.weights.rx.wait(&c.on);
            for quarter in 0..QUARTERS {
                for _ in 0..HIDDEN {
                    let w = b.w1.rx.wait(&c.on);
                    for tile in 0..tiles {
                        c.dst.section(|[y]| {
                            let (mut matmul, mut sum) = (c.unpack.matmul::<X, W1>(), FpuSum::from(y));
                            for n in 0..LATENT { sum = matmul.tile(sum, &x, tile * LATENT + n, &w, n).into() }
                            sum.into()
                        }, |[y]| c.pack.tile(y, b.product.tx.reserve(&c.on))).push();
                        let product = b.product.rx.wait(&c.on);
                        c.dst.section(|[y]| {
                            let y = c.unpack.copy().tile(y, &product, 0);
                            c.sfpu.columns(Set::from_bits(!0), [y], |l| {
                                let k = constants();
                                macro_rules! rows { ($($row:literal)*) => { $(let x = l.load::<vFloat, 0, $row>(); l.store::<0, $row>(relu_square(x, k));)* } }
                                rows!(0 4 8 12 16 20 24 28);
                            }).into()
                        }, |[y]| for _ in 0..if tile + 1 == tiles { 1 + JOB - tiles } else { 1 } { c.pack.tile(y, b.h.tx.reserve(&c.on)).push() });
                    }
                }
                let h = b.h.rx.wait(&c.on);
                for _ in 0..LATENT {
                    let w = b.w2.rx.wait(&c.on);
                    for tile in 0..tiles {
                        macro_rules! add { ($sum:expr) => { {
                            let (mut sum, mut matmul): (FpuSum, _) = ($sum, c.unpack.matmul::<H, W2>());
                            for n in 0..HIDDEN { sum = matmul.tile(sum, &h, place(n) * JOB + tile, &w, n).into() }
                            sum
                        } } }
                        if quarter == 0 {
                            c.dst.section(|[y]| add!(y.into()).into(), |[y]| c.pack.tile(y, b.sums.tx.reserve(&c.on))).push();
                        } else {
                            let before = b.sums.rx.wait(&c.on);
                            if quarter + 1 < QUARTERS {
                                c.dst.section(|[y]| add!(c.unpack.copy().tile(y, &before, 0).into()).into(), |[y]| c.pack.tile(y, b.sums.tx.reserve(&c.on))).push();
                            } else {
                                c.dst.section(|[y, w]| {
                                    let y = add!(c.unpack.copy().tile(y, &before, 0).into()).value();
                                    let w = c.unpack.copy().tile(w, &weights, tile);
                                    c.sfpu.mul().apply(y, &w).into()
                                }, |[y]| c.pack.tile(y, b.out.tx.reserve(&c.on))).push();
                            }
                        }
                    }
                }
            }
        }
    });

    k.writer(|dm| {
        let plan = b.plan2.rx.wait(dm);
        for job in 0..plan.numbers(dm).get(0).value() {
            let [first, rows] = [1, 2].map(|i| plan.numbers(dm).get(2 * job + i).value());
            for i in 0..LATENT { for tile in 0..rows.div_ceil(32) {
                let out = b.out.rx.wait(dm);
                // TT_METAL_RUST_FLAGS=--wrong: the first job's first two rows change places, for the check.
                let to = |row: u32| if cfg!(wrong) && a.core == 0 && job == 0 && tile == 0 && row < 2 { 1 - row } else { row };
                dm.writes(|w| for row in 0..32 { w.segment(&out, (0, row), &t.sorted, (first + tile) * 32 + to(row), column(i) * 32) });
            } }
        }
    });
}
