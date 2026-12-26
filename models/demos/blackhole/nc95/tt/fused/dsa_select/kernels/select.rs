// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The DSA's selection for all lanes in one program: of each row its 2048 largest scores, as rows of the KV pool, the best first. ../deal.py says which core does what. dealer.rs tells it to all cores, from the lanes' positions, so one recording serves all depths.
//!
//! In a block of 32 chunks a score and its place are one word, so equal scores have one order whatever the number of cores. The first core of a block then takes them apart and makes rows of the pool. The blocks of a row are merged by the score alone, always the same ones.
//! The sort only runs on a card. For the simulator: `TT_LANG_CFG=unsorted`.
#![forbid(unsafe_code)]
use crate::safe::{sfpu::*, *};
mod deal;
mod lanes;
use deal::*;
use lanes::*;

const NONE: u32 = u32::MAX;
/// A score of minus infinity, as bf16 in 32 bits: a key that the row doesn't have
const NO_SCORE: u32 = 0xff80_0000;

kernel! {
    dsa_select
    // CHUNKS: those that the score tensors have room for, WIDTH = CHUNKS * 2048. TABLE: blocks in a lane's row of the page table
    constants { LANES, ROWS, CHUNKS, WIDTH, TABLE }
    buffers {
        told:    Told         = 0, Lanes16, Where => Reader, push 1, pop 1, depth 1;
        scores:  Chunk        = 1, Live<Bf16>, Reader => Compute, push 2, pop 2, depth 4;
        entries: Entries      = 2, Line<I32, { TABLE }>, Reader => Reader, push 1, pop 1, depth 1;
        runs:    LandedRuns   = 3, SortedRun<true, Fused<2048>>, Runs1 => Compute, push 2, pop 2, depth 8;
        blocks:  LandedBlocks = 4, SortedRun<true, Apart<2048>>, Blocks => Compute, push 4, pop 4, depth 8;
        run:     Run          = 5, SortedRun<true, Fused<2048>>, Compute => Writer, push 2, pop 2, depth 2;
        block:   Block        = 6, SortedRun<true, Apart<2048>>, Compute => Writer, push 4, pop 4, depth 4;
        row:     Row          = 7, Line<U32, 2048>, Compute => Writer, push 1, pop 1, depth 1;
    }
    numbers { work: [u32; WORDS + 2] = 8 from Reader; table: [u32; 32] = 9 from Reader; }
    links { heard: Where, received by Reader: Told; all_runs: Runs1, collected by Writer: LandedRuns; all_blocks: Blocks, collected by Writer: LandedBlocks; send_run: Runs1, handed by Writer: Run; send_block: Blocks, handed by Writer: Block; }
    // Of each lane its scores and the tensor for its rows, which lanes can share
    tensors { s0: Line<Bf16, { WIDTH }>, s1: Line<Bf16, { WIDTH }>, s2: Line<Bf16, { WIDTH }>, s3: Line<Bf16, { WIDTH }>, table: Line<I32, { TABLE }>, o0: Line<U32, 2048>, o1: Line<U32, 2048>, o2: Line<U32, 2048>, o3: Line<U32, 2048> }
    // `pages`: each lane's page of the table. `first`: that of its first row in its output. A core's partners are the same ones whatever the deal, in both trees: deal.py's `peers`.
    args { core: u32, heard: Takes<Where>, pages: [u32; 4], first: [u32; 4], runs: Turns<Runs1>, blocks: Turns<Blocks>, run: Option<Turn<Runs1>>, block: Option<Turn<Blocks>> }
}
link! {
    Runs1 = semaphores 0, 1 in turn { 3: SortedRun<true, Fused<2048>>, 2 };
    Blocks = semaphores 2, 3 in some turns { 4: SortedRun<true, Apart<2048>>, 4 };
}

/// To the other processors: the work, the turn with which the other blocks' ones start, and the chunks of all cores of the block. The last is 0 without work.
fn from_words(w: [u32; WORDS + 2]) -> Option<(Work, u32, u32)> {
    let [lane, row, block, place, first, chunks, tail, children, others, split, in_block] = w;
    (in_block > 0).then_some((Work { lane, row, block, place, first, chunks, tail, children, others }, split, in_block))
}

fn dsa_select(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        b.heard.receive(dm, a.heard).push();
        let told = b.told.rx.wait(dm);
        let line = told.numbers(dm);
        let Some(work) = work(&line, a.core, LANES as usize, ROWS, CHUNKS) else { b.work.tx.tell(dm, [0; WORDS + 2]); return };
        let split = Share::of(line.get(LANES_MAX as u32 + work.lane).value()).split;
        let in_block = Ord::min(chunks_of(line.get(work.lane).value() + work.row, CHUNKS) - work.block * BLOCK, BLOCK);
        let words = work.words();
        b.work.tx.tell(dm, core::array::from_fn(|i| if i < WORDS { words[i] } else if i == WORDS { split } else { in_block }));
        if work.place == 0 {
            let entries = dm.reads(|r| r.page(b.entries.tx.reserve(r), &t.table, a.pages[work.lane as usize]));
            let entries = entries.numbers(dm);
            b.table.tx.tell(dm, core::array::from_fn(|i| { let i = work.block * BLOCK + i as u32; if i < TABLE { entries.get(i).value() as u32 } else { 0 } }));
        }
        for n in work.first..work.first + work.chunks {
            let first = K * n;
            dm.reads(|r| {
                let to = b.scores.tx.reserve(r);
                match work.lane { 0 => r.numbers(to, t.s0.numbers::<K>(work.row, first)), 1 => r.numbers(to, t.s1.numbers::<K>(work.row, first)), 2 => r.numbers(to, t.s2.numbers::<K>(work.row, first)), _ => r.numbers(to, t.s3.numbers::<K>(work.row, first)) }
            }).push()
        }
    });
    k.compute(|c| {
        let Some((work, _, in_block)) = from_words(b.work.rx.get(&c.on)) else { return };
        let mut search = Search { on: &c.on, unpack: &mut c.unpack, sfpu: &mut c.sfpu, scores: &mut b.scores.rx, runs: &mut b.runs.rx, blocks: &mut b.blocks.rx, work, in_block };
        if work.place > 0 {
            c.dst.section(|[p, q, r, s]| { let (best, _) = search.in_block([p, q, r, s].map(Spent::from)); search.sfpu.runs(search.unpack).up(best).to::<Run>() }, |x| c.pack.tiles(x, b.run.tx.reserve(&c.on))).push()
        } else if work.block > 0 {
            let table = b.table.rx.get(&c.on);
            c.dst.section(|places: [Slot; 8]| search.in_row::<true>(places.map(Spent::from), &table).to::<Block>(), |x| c.pack.tiles(x, b.block.tx.reserve(&c.on))).push()
        } else {
            let table = b.table.rx.get(&c.on);
            let mut rows = c.pack.rows(&mut c.dst);
            c.dst.section(|places: [Slot; 8]| { let best = search.in_row::<false>(places.map(Spent::from), &table); best.ranks::<Row>(search.unpack, search.sfpu) }, |x| rows.pack(x, b.row.tx.reserve(&c.on))).push()
        }
    });
    k.writer(|dm| {
        let Some((work, split, _)) = from_words(b.work.rx.get(dm)) else { return };
        // Compute takes all runs before the first block, so they come in this order.
        let mut runs = b.all_runs.collect(dm, a.runs.first(work.children));
        while let Some(x) = runs.next(dm) { x.push() }
        if work.others > 0 {
            let mut blocks = b.all_blocks.collect(dm, a.blocks.range(split, split + work.others));
            while let Some(x) = blocks.next(dm) { x.push() }
        }
        if work.place > 0 {
            if let Some(to) = a.run { b.send_run.hand(dm, &b.run.rx.wait(dm), to) }
        } else if work.block > 0 {
            if let Some(to) = a.block { b.send_block.hand(dm, &b.block.rx.wait(dm), to) }
        } else {
            let row = b.row.rx.wait(dm);
            let page = a.first[work.lane as usize] + work.row;
            dm.writes(|w| match work.lane { 0 => w.page(&row, &t.o0, page), 1 => w.page(&row, &t.o1, page), 2 => w.page(&row, &t.o2, page), _ => w.page(&row, &t.o3, page) })
        }
    });
}

struct Search<'c> { on: &'c On<Compute>, unpack: &'c mut Unpack, sfpu: &'c mut Sfpu, scores: &'c mut Consumer<Chunk>, runs: &'c mut Consumer<LandedRuns>, blocks: &'c mut Consumer<LandedBlocks>, work: Work, /** Chunks of all cores of the block */ in_block: u32 }
impl Search<'_> {
    /// The best of this core's chunks and of the runs of its block that come here: not in order yet, and two free places.
    #[inline(never)]
    fn in_block<'d>(&mut self, [p, q, r, s]: [Spent<'d>; 4]) -> (Merged<'d, Fused<2048>>, [Spent<'d>; 2]) {
        let Work { first, chunks, tail, .. } = self.work;
        // The number of a chunk in its block, and its valid scores
        let (n, live) = (first % BLOCK, |i| if i + 1 == chunks { tail } else { K });
        let mut runs = self.sfpu.runs(self.unpack);
        let mut best = Merged::from(runs.chunk::<false, K, _, _, _>([p, q], &self.scores.wait(self.on), 0, live(0), n));
        let mut free = [r, s];
        for i in 1..chunks {
            let so_far = runs.down(best);
            let next = runs.chunk::<true, K, _, _, _>(free, &self.scores.wait(self.on), 0, live(i), n + i);
            (best, free) = runs.merge(so_far, next);
        }
        drop(runs);
        for _ in 0..self.work.children {
            let so_far = self.sfpu.runs(self.unpack).down(best);
            let next = self.unpack.copy_sorted().block(free, &self.runs.wait(self.on));
            (best, free) = self.sfpu.runs(self.unpack).merge(so_far, next);
        }
        (best, free)
    }
    /// The best of the block and of the other blocks that come here, as rows of the pool, or NONE without a score.
    fn in_row<'d, const UP: bool>(&mut self, [p0, p1, p2, p3, p4, p5, p6, p7]: [Spent<'d>; 8], table: &[u32; 32]) -> Sorted<'d, Apart<2048>, UP> {
        let (best, free) = self.in_block([p0, p1, p2, p3]);
        // Without other blocks it already needs the order at the end.
        if self.work.others == 0 { let best = self.sfpu.runs(self.unpack).order(best); return self.pooled(best, free, table) }
        let best = self.sfpu.runs(self.unpack).down(best);
        let (mut best, mut free) = (self.pooled(best, free, table), [p4, p5, p6, p7]);
        for left in (0..self.work.others).rev() {
            let next = self.unpack.copy_sorted().block(free, &self.blocks.wait(self.on));
            let mut runs = self.sfpu.runs(self.unpack);
            let both;
            (both, free) = runs.merge(best, next);
            if left == 0 { return runs.order(both) }
            best = runs.down(both);
        }
        unreachable!()
    }
    /// Takes scores and places apart, and makes rows of the pool of the places.
    fn pooled<'d, const UP: bool>(&mut self, best: Sorted<'d, Fused<2048>, UP>, to: [Spent<'d>; 2], table: &[u32; 32]) -> Sorted<'d, Apart<2048>, UP> {
        // No place is in a chunk after those of the row, so nothing looks for them.
        let chunks = self.in_block;
        let best = self.sfpu.runs(self.unpack).split(best, to, 0);
        best.renumber(self.sfpu, #[inline(always)] |score, place| {
            let (chunk, mut block) = (shft(place, -11), splat(0u32));
            for i in 0..chunks { block = select(eq(chunk, i), splat(table[i as usize]), block) }
            select(eq(as_uint(score), NO_SCORE), splat(NONE), or(shft(block, 11), and(place, K - 1)))
        })
    }
}
