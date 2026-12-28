// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's dispatch in safe Rust, step 3 of 3. All cores derive the same plan from the chunks' numbers of pairs:
//!  - rounds: chunks in order, as many as surely fit in the sorted rows' `capacity`. Nearly always one. The caller launches as many rounds as there can be, the others are empty;
//!  - in a round: the rows of expert e from tile row first[e] on, in the order of the tokens.
//! Then each core writes a part:
//!  - the row map of its chunk: the sorted row of each slot;
//!  - the tokens of the sorted rows of the experts core, core + cores, ...;
//!  - the jobs of the columns core, core + cores, ... of the product, in each round. Each column's jobs can be derived alone (deal.rs), so no core has to deal them all;
//!  - core 0: the first and the last row of each round.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::array::from_fn;
mod deal;
mod pages;
use deal::*;
use pages::*;

/// Numbers of a page of jobs: how many, their tile rows, then expert, first tile row and rows of each
const JOBS_PAGE: u32 = 784;
/// The page's last number: the tile rows of all experts in the round, for gemm.rs
const USED: u32 = JOBS_PAGE - 1;
/// The most jobs of a column that this kernel can deal; rust.py checks it.
const MOST: usize = 64;
/// Pages of which a part is read together: chunks or experts. For chunks that there are not nothing is read: they would all be reads of one page, and its bank would
/// serve them one after the other. For 16 experts more than there are the last one is read again.
const READ: u32 = 32;
/// Pieces of the chunks' lists that are read together, 32 tokens each, in up to `BLOCKS` blocks. Only as many blocks as have a piece are read, and a block's last piece
/// is read again in place of those it doesn't have: with few tokens each expert has one piece, and all are in the pages of one or a few banks.
const PIECES: usize = BLOCKS * BLOCK as usize;
const BLOCKS: usize = 8;
const BLOCK: u32 = 4;

kernel! {
    moe_map
    constants { LOCAL }
    buffers {
        parts:  Parts  = 0, Line<U32, 16>, Reader => Reader, push READ, pop READ, depth { 3 * READ };
        hist:   Hist   = 1, Line<U32, { LOCAL + 16 }>, Reader => Reader, push 1, pop 1, depth 1;
        list:   List   = 8, Line<U16, { LIST }>, Reader => Reader, push 1, pop 1, depth 1;
        runs:   Runs   = 2, Line<U32, { RUNS }>, Reader => Reader, push 1, pop 1, depth 1;
        pieces: Pieces = 3, Line<U16, 32>, Reader => Reader, push BLOCK, pop BLOCK, depth { PIECES as u32 };
        map:    Map    = 4, Line<U32, 16>, Reader => Reader, push 32, pop 32, depth 96;
        tokens: Tokens = 5, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 8;
        jobs:   Jobs   = 6, Line<U32, { JOBS_PAGE }>, Reader => Reader, push 1, pop 1, depth 2;
        rounds: Rounds = 7, Line<U32, 16>, Reader => Reader, push 1, pop 1, depth 2;
        totals: Totals = 9, Live<U32>, Reader => Reader, push READ, pop READ, depth READ;
    }
    tensors {
        hist: Line<U32, { LOCAL + 16 }>, lists: Line<U16, { LIST }>, runs: Line<U32, { RUNS }>,
        map: Line<U32, 16>, sorted: Line<U32, 32>, jobs: Line<U32, { JOBS_PAGE }>, rounds: Line<U32, 16>
    }
    // chunk: rows of a chunk. capacity: tile rows of a round.
    // limit: the most tile rows of a job, or 0: as few as give each core at most one job if all were full, and at most what gemm.rs can have
    args { core: u32 }
    shared { cores: u32, chunks: u32, chunk: u32, rows: u32, capacity: u32, rounds: u32, columns: u32, limit: u32 }
}

/// The chunk after the round that starts with chunk `start`. `last`: no other round comes.
fn end_of_round(pairs: &[u16], start: u32, last: bool, capacity: u32) -> u32 {
    let (chunks, mut all) = (pairs.len() as u32, 0);
    for j in start..chunks {
        all += pairs[j as usize] as u32;
        if !last && j > start && tiles_of(all) + LOCAL > capacity { return j }
    }
    chunks
}

fn moe_map(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        assert!(a.chunks <= CHUNKS as u32 && a.cores > 0 && a.chunk % 32 == 0 && a.rows % 32 == 0 && a.capacity < most_tiles(LOCAL));
        assert!(t.map.pages() == a.rows && t.sorted.pages() == a.rounds * a.capacity && t.jobs.pages() == a.rounds * a.columns && t.rounds.pages() == a.rounds && t.hist.pages() == a.chunks && t.lists.pages() == a.chunks && t.runs.pages() == LOCAL);
        let first_row = a.core * a.chunk;
        let tiles = if a.core < a.chunks { assert!(first_row < a.rows); Ord::min(a.chunk, a.rows - first_row) / 32 } else { 0 };
        assert!(tiles <= CHUNK_TILES as u32);
        let own = (tiles > 0).then(|| s.start_reads(|r| (r.page(b.hist.tx.reserve(r), &t.hist, a.core), r.page(b.list.tx.reserve(r), &t.lists, a.core))));
        let mut pairs = [0u16; CHUNKS];
        let pairs = &mut pairs[..a.chunks as usize];
        for (group, pairs) in pairs.chunks_mut(READ as usize).enumerate() {
            // The tiles after those of the group's chunks stay without data; `pairs` ends before them.
            let n = pairs.len() as u32;
            s.reads(|r| r.tiles(b.totals.tx.reserve(r), |total, i| {
                if i < n { r.segment(total, t.hist.numbers::<16>(group as u32 * READ + i, LOCAL)) } else { r.segments(total, 0..0, |_| t.hist.numbers(0, 0)) }
            })).push();
            let totals = b.totals.rx.wait(s);
            for (i, x) in pairs.iter_mut().enumerate() { *x = totals.view(s, i as u32).get(0, 0).value() as u16 }
        }
        let (own, pairs) = (own.map(|x| x.wait()), &*pairs);

        let (mut maps, mut map_out, mut sent_maps) = (b.map.tx.blocks(s), b.map.rx.take(s), OnTheWay::<_, 2>::new());
        let (mut tokens, mut tokens_out, mut sent_tokens) = (b.tokens.tx.blocks(s), b.tokens.rx.take(s), OnTheWay::<_, 6>::new());
        let (mut jobs, mut jobs_out, mut sent_jobs) = (b.jobs.tx.blocks(s), b.jobs.rx.take(s), OnTheWay::<_, 1>::new());
        let (mut rounds, mut rounds_out, mut sent_rounds) = (b.rounds.tx.blocks(s), b.rounds.rx.take(s), OnTheWay::<_, 1>::new());

        let mut end = 0;
        for round in 0..a.rounds {
            // Chunks start..end. Without one the round is empty.
            let start = end;
            if start < a.chunks { end = end_of_round(pairs, start, round + 1 == a.rounds, a.capacity) }
            let mine = start <= a.core && a.core < end;

            // Rows of each expert, and the first tile row of each READ-th one
            let (mut count, mut first, mut all) = ([0u16; LOCAL as usize], [0u16; (LOCAL as usize).div_ceil(READ as usize)], 0);
            if start < end {
                // For this chunk the row of each slot + 1, or 0. With all experts here it has 17 bits, the last one in `high`.
                let (mut rows, mut high, mut at) = ([[0u16; SLOTS as usize]; CHUNK], [0u32; if LOCAL == EXPERTS { LIST as usize / 32 } else { 0 }], 0);
                let here = if mine { own.as_ref().map(|(hist, list)| (hist.numbers(s), list.numbers(s))) } else { None };
                // Of each expert's page the numbers of chunks 'end', 'start' and this one: the tokens before them
                let of = [Some(end), (start > 0).then_some(start), mine.then_some(a.core)];
                let mut e0 = 0;
                while e0 < LOCAL {
                    let mut room = b.parts.tx.room::<3>(s);
                    let parts = s.reads(|r| of.map(|chunk| chunk.map(|chunk| r.tiles(room.block(), |x, i| r.segment(x, t.runs.numbers::<16>(Ord::min(e0 + i, LOCAL - 1), chunk & !15))))));
                    // The group's experts: how many of their tokens in this round are in chunks before this one
                    let mut before = [0u16; READ as usize];
                    for (which, part) in parts.into_iter().enumerate() {
                        let (Some(part), Some(chunk)) = (part, of[which]) else { continue };
                        part.push();
                        let part = b.parts.rx.wait(s);
                        let part = part.lines(s);
                        for i in 0..Ord::min(READ, LOCAL - e0) {
                            let (count, before, n) = (&mut count[(e0 + i) as usize], &mut before[i as usize], lower(part.get(i, chunk & 15)) as u16);
                            match which { 0 => *count = n, 1 => { *count -= n; *before = n } _ => *before = n - *before }
                        }
                    }
                    first[(e0 / READ) as usize] = all as u16;
                    for (e, before) in (e0..Ord::min(e0 + READ, LOCAL)).zip(before) {
                        if let Some((hist, list)) = &here {
                            let row = all * 32 + before as u32 + 1;
                            for row in row..row + lower(hist.get(e)) {
                                let pair = list.get(at).value() as usize;
                                rows[pair >> 4][pair & 15] = row as u16;
                                if LOCAL == EXPERTS && row > 0xffff { let i = (pair >> 4) * SLOTS as usize + (pair & 15); high[i / 32] |= 1 << i % 32 }
                                at += 1;
                            }
                        }
                        all += tiles_of(count[e as usize] as u32);
                    }
                    e0 += READ;
                }
                assert!(all <= a.capacity);
                for tile in 0..if mine { tiles } else { 0 } {
                    maps.next(s).lines(|row| {
                        let row = (tile * 32 + row) as usize;
                        from_fn::<_, { SLOTS as usize + 6 }, _>(|slot| Element::new(if slot < SLOTS as usize {
                            let i = row * SLOTS as usize + slot;
                            let high = if LOCAL == EXPERTS { high[i / 32] >> i % 32 & 1 } else { 0 };
                            (high << 16 | rows[row][slot] as u32).wrapping_sub(1)
                        } else { NONE }))
                    }).push();
                    let (block, page) = (map_out.next(s), first_row + tile * 32);
                    sent_maps.add(s.start_writes(|w| w.pages(block, &t.map, |i| page + i)));
                }
            }

            let mut e = a.core;
            while e < LOCAL {
                let rows = count[e as usize] as u32;
                if rows > 0 {
                    let mut page = round * a.capacity + first[(e / READ) as usize] as u32 + count[(e / READ * READ) as usize..e as usize].iter().map(|n| tiles_of(*n as u32)).sum::<u32>();
                    let runs = s.reads(|r| r.page(b.runs.tx.reserve(r), &t.runs, e));
                    let runs = runs.numbers(s);
                    let (mut line, mut have) = ([NONE; 32], 0);
                    macro_rules! write { () => { {
                        tokens.next(s).numbers(|i| Element::new(line[i as usize])).push();
                        let block = tokens_out.next(s);
                        sent_tokens.add(s.start_writes(|w| w.page(block, &t.sorted, page)));
                        page += 1;
                        (line, have) = ([NONE; 32], 0);
                    } } }
                    // The expert's tokens of chunk j, from the done-th on: pieces of the chunk's list that start at a multiple of 32
                    let (mut j, mut done) = (start, 0);
                    loop {
                        let (mut n, mut of) = (0, [(0u16, 0u16, 0u8, 0u8); PIECES]);
                        while n < PIECES && j < end {
                            let run = runs.get(j);
                            let (at, stop) = (upper(run) + done, upper(run) + lower(runs.get(j + 1)) - lower(run));
                            if at == stop { j += 1; done = 0; continue }
                            let piece = at & !31;
                            let to = Ord::min(piece + 32, stop);
                            of[n] = (j as u16, piece as u16, (at - piece) as u8, (to - piece) as u8);
                            done += to - at;
                            n += 1;
                        }
                        if n == 0 { break }
                        let mut room = b.pieces.tx.room::<BLOCKS>(s);
                        let blocks = s.reads(|r| from_fn::<_, BLOCKS, _>(|block| {
                            let first = block * BLOCK as usize;
                            (first < n).then(|| r.tiles(room.block(), |x, i| { let of = of[Ord::min(first + i as usize, n - 1)]; r.segment(x, t.lists.numbers::<32>(of.0 as u32, of.1 as u32)) }))
                        }));
                        for (block, of) in blocks.into_iter().zip(of[..n].chunks(BLOCK as usize)) {
                            let Some(block) = block else { break };
                            block.push();
                            let pieces = b.pieces.rx.wait(s);
                            let pieces = pieces.lines(s);
                            for (piece, of) in of.iter().enumerate() {
                                for i in of.2..of.3 {
                                    line[have] = of.0 as u32 * a.chunk + (pieces.get(piece as u32, i as u32).value() >> 4);
                                    have += 1;
                                    if have == 32 { write!() }
                                }
                            }
                        }
                    }
                    #[allow(unused_assignments)]
                    { if have > 0 { write!() } }
                }
                e += a.cores;
            }
            // Nor do the pages behind the last expert's have a token, and nobody reads them.
            let mut page = all + a.core;
            while page < a.capacity {
                tokens.next(s).numbers(|_| Element::new(NONE)).push();
                let block = tokens_out.next(s);
                sent_tokens.add(s.start_writes(|w| w.page(block, &t.sorted, round * a.capacity + page)));
                page += a.cores;
            }

            let limit = Limit::new(if a.limit > 0 { a.limit } else { (1..most_of_a_job(LOCAL)).map(|n| (all > n * a.columns) as u32).sum::<u32>() + 1 });
            let mut column = a.core;
            while column < a.columns {
                let (mut n, mut tiles, mut of) = (0, 0, [(0u16, 0u16, 0u16); MOST]);
                // TT_METAL_RUST_FLAGS=--wrong gives the first two columns each other's jobs, for the check.
                let which = if cfg!(wrong) && column < 2 { 1 - column } else { column };
                deal::jobs(&count, limit, which, a.columns, |e, at, rows| { of[n] = (e as u16, at as u16, rows as u16); n += 1; tiles += tiles_of(rows) });
                jobs.next(s).numbers(|i| Element::new(match i {
                    0 => n as u32,
                    1 => tiles,
                    USED => all,
                    i => { let job = (i - 2) / 3; if job < n as u32 { let (e, at, rows) = of[job as usize]; [e, at, rows][(i - 2 - job * 3) as usize] as u32 } else { 0 } }
                })).push();
                let block = jobs_out.next(s);
                sent_jobs.add(s.start_writes(|w| w.page(block, &t.jobs, round * a.columns + column)));
                column += a.cores;
            }

            if a.core == 0 {
                rounds.next(s).numbers(|i| Element::new(if start == end { 0 } else { match i { 0 => start * a.chunk, 1 => Ord::min(end * a.chunk, a.rows), _ => 0 } })).push();
                let block = rounds_out.next(s);
                sent_rounds.add(s.start_writes(|w| w.page(block, &t.rounds, round)));
            }
        }
    }));
}
