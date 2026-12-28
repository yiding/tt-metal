// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For checks (tools/unused_rows.py): looks at every number of moe_grouped's sorted rows (TOKENS = 0) or sorted tokens (1) behind the last expert's, and adds up how many there are and how many aren't
//! 0, or "none". The sorted rows are as the last round with tokens left them, or the first one, if none has any; each round has its own tokens.
#![forbid(unsafe_code)]
use crate::safe::*;

const LATENT: u32 = 768;
/// As in moe_grouped's map.rs
const JOBS_PAGE: u32 = 784;
const USED: u32 = JOBS_PAGE - 1;
pub struct Pages<const T: u32>;
pub trait Of { type Page: Format; }
impl Of for Pages<0> { type Page = Line<Fp32, LATENT>; }
impl Of for Pages<1> { type Page = Line<U32, 32>; }

kernel! {
    rows_count
    constants { TOKENS }
    buffers {
        row:    Row_   = 0, Line<Fp32, LATENT>, Reader => Reader, push 1, pop 1, depth 1;
        tokens: Token_ = 1, Line<U32, 32>,      Reader => Reader, push 1, pop 1, depth 1;
        jobs:   Jobs   = 2, Line<U32, { JOBS_PAGE }>, Reader => Reader, push 1, pop 1, depth 1;
        before: Before = 3, Line<U32, 16>,      Reader => Reader, push 1, pop 1, depth 1;
        sum:    Sum    = 4, Line<U32, 16>,      Reader => Reader, push 1, pop 1, depth 1;
    }
    tensors { of: <Pages<TOKENS> as Of>::Page, jobs: Line<U32, { JOBS_PAGE }>, counts: Line<U32, 16> }
    args { core: u32 }
    // capacity: tile rows of a round. first: this place's first page of counts
    shared { cores: u32, columns: u32, rounds: u32, capacity: u32, first: u32 }
}

/// How many numbers of a page are wrong
trait Look: Of { const NUMBERS: u32; fn wrong<const N: usize>(dm: &mut Dm<Reader>, b: &mut Buffers, of: &Tensor<Self::Page, N>, page: u32) -> u32; }
impl Look for Pages<0> {
    const NUMBERS: u32 = LATENT;
    fn wrong<const N: usize>(dm: &mut Dm<Reader>, b: &mut Buffers, of: &Tensor<Self::Page, N>, page: u32) -> u32 {
        dm.reads(|r| r.page(b.row.tx.reserve(r), of, page)).push();
        let row = b.row.rx.wait(dm);
        let row = row.numbers(dm);
        (0..LATENT).filter(|&i| row.get(i).value().to_bits() != 0).count() as u32
    }
}
impl Look for Pages<1> {
    const NUMBERS: u32 = 32;
    fn wrong<const N: usize>(dm: &mut Dm<Reader>, b: &mut Buffers, of: &Tensor<Self::Page, N>, page: u32) -> u32 {
        dm.reads(|r| r.page(b.tokens.tx.reserve(r), of, page)).push();
        let tokens = b.tokens.rx.wait(dm);
        let tokens = tokens.numbers(dm);
        (0..32).filter(|&i| tokens.get(i).value() != u32::MAX).count() as u32
    }
}

fn rows_count(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let pages = if TOKENS != 0 { a.rounds * a.capacity } else { a.capacity * 32 };
        assert!(a.core < a.cores && t.of.pages() == pages && t.jobs.pages() == a.rounds * a.columns);
        let (mut seen, mut wrong, mut last) = (0, 0, 0);
        for round in 0..a.rounds {
            dm.reads(|r| r.page(b.jobs.tx.reserve(r), &t.jobs, round * a.columns)).push();
            let used = b.jobs.rx.wait(dm).numbers(dm).get(USED).value();
            assert!(used <= a.capacity);
            if TOKENS != 0 {
                for page in (round * a.capacity + used + a.core..(round + 1) * a.capacity).step_by(a.cores as usize) { wrong += <Pages<TOKENS> as Look>::wrong(dm, &mut b, &t.of, page); seen += <Pages<TOKENS> as Look>::NUMBERS }
            } else if used > 0 { last = used }
        }
        if TOKENS == 0 { for page in (last * 32 + a.core..pages).step_by(a.cores as usize) { wrong += <Pages<TOKENS> as Look>::wrong(dm, &mut b, &t.of, page); seen += <Pages<TOKENS> as Look>::NUMBERS } }
        dm.reads(|r| r.page(b.before.tx.reserve(r), &t.counts, a.first + a.core)).push();
        let before = b.before.rx.wait(dm);
        let more = [1, seen, wrong];
        b.sum.tx.reserve(dm).numbers(|i| Element::new(before.numbers(dm).get(i).value() + if i < 3 { more[i as usize] } else { 0 })).push();
        let sum = b.sum.rx.wait(dm);
        dm.writes(|w| { w.page(&sum, &t.counts, a.first + a.core); });
    });
}
