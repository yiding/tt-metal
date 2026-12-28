// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's dispatch in safe Rust, step 3 of 3. All cores derive the same plan from the experts' numbers of pairs: the rows of
//! expert e are from tile row first[e] on, in the order of the tokens. Then each core writes a part:
//!  - the row map of its chunk: the sorted row of each slot;
//!  - the tokens of the sorted rows of the experts core, core + cores, ...;
//!  - the jobs of the columns core, core + cores, ... of the product. Each column's jobs can be derived alone (deal.rs), so no core has to deal them all.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::array::from_fn;
mod deal;
mod pages;
use deal::*;
use pages::*;

/// Numbers of a page of jobs: how many, their tile rows, then expert, first tile row and rows of each
const JOBS_PAGE: u32 = 784;
/// The page's last number: the tile rows of all experts, for gemm.rs
const USED: u32 = JOBS_PAGE - 1;
/// The most jobs of a column that this kernel can deal; rust.py checks it.
const MOST: usize = 64;
/// Experts of whose pages a part is read together
const READ: u32 = 32;
/// Pieces of the chunks' lists that are read together, 32 tokens each, in up to `BLOCKS` blocks. Only as many blocks as have a piece are read, and a block's last piece
/// is read again in place of those it doesn't have: with few tokens each expert has one piece, and all are in the pages of one or a few banks.
const PIECES: usize = BLOCKS * BLOCK as usize;
const BLOCKS: usize = 8;
const BLOCK: u32 = 4;

kernel! {
    moe_map
    constants { }
    buffers {
        parts:  Parts  = 0, Line<U32, 16>, Reader => Reader, push READ, pop READ, depth { 2 * READ };
        hist:   Hist   = 1, Line<U32, { EXPERTS }>, Reader => Reader, push 1, pop 1, depth 1;
        list:   List   = 8, Line<U16, { LIST }>, Reader => Reader, push 1, pop 1, depth 1;
        runs:   Runs   = 2, Line<U32, { RUNS }>, Reader => Reader, push 1, pop 1, depth 1;
        pieces: Pieces = 3, Line<U16, 32>, Reader => Reader, push BLOCK, pop BLOCK, depth { PIECES as u32 };
        map:    Map    = 4, Line<U32, 16>, Reader => Reader, push 32, pop 32, depth 96;
        tokens: Tokens = 5, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 8;
        jobs:   Jobs   = 6, Line<U32, { JOBS_PAGE }>, Reader => Reader, push 1, pop 1, depth 2;
    }
    tensors {
        hist: Line<U32, { EXPERTS }>, lists: Line<U16, { LIST }>, runs: Line<U32, { RUNS }>,
        map: Line<U32, 16>, sorted: Line<U32, 32>, jobs: Line<U32, { JOBS_PAGE }>
    }
    // chunk: rows of a chunk. capacity: tile rows of the sorted rows.
    // limit: the most tile rows of a job, or 0: as few as give each core at most one job if all were full, and at most what gemm.rs can have
    args { core: u32 }
    shared { cores: u32, chunks: u32, chunk: u32, rows: u32, capacity: u32, columns: u32, limit: u32 }
}

fn moe_map(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        assert!(a.chunks <= CHUNKS as u32 && a.cores > 0 && a.chunk % 32 == 0 && a.rows % 32 == 0 && a.capacity < MOST_TILES);
        assert!(t.map.pages() == a.rows && t.sorted.pages() == a.capacity && t.jobs.pages() == a.columns && t.hist.pages() == a.chunks && t.lists.pages() == a.chunks && t.runs.pages() == EXPERTS);
        let first_row = a.core * a.chunk;
        let tiles = if a.core < a.chunks { assert!(first_row < a.rows); Ord::min(a.chunk, a.rows - first_row) / 32 } else { 0 };
        assert!(tiles <= CHUNK_TILES as u32);
        let own = (tiles > 0).then(|| s.start_reads(|r| (r.page(b.hist.tx.reserve(r), &t.hist, a.core), r.page(b.list.tx.reserve(r), &t.lists, a.core))));
        let (mut maps, mut map_out, mut sent_maps) = (b.map.tx.blocks(s), b.map.rx.take(s), OnTheWay::<_, 2>::new());
        let (mut tokens, mut tokens_out, mut sent_tokens) = (b.tokens.tx.blocks(s), b.tokens.rx.take(s), OnTheWay::<_, 6>::new());
        let (mut jobs, mut jobs_out, mut sent_jobs) = (b.jobs.tx.blocks(s), b.jobs.rx.take(s), OnTheWay::<_, 1>::new());

        // Rows of each expert, and the first tile row of each READ-th one
        let (mut count, mut first, mut all) = ([0u16; EXPERTS as usize], [0u16; (EXPERTS / READ) as usize], 0);
        {
            // For this chunk the row of each slot + 1, or 0. It has 17 bits, the last one in `high`.
            let (mut rows, mut high, mut at) = ([[0u16; SLOTS as usize]; CHUNK], [0u32; LIST as usize / 32], 0);
            let own = own.map(|x| x.wait());
            let here = own.as_ref().map(|(hist, list)| (hist.numbers(s), list.numbers(s)));
            // Of each expert's page two numbers: all its tokens, and those before this chunk
            let of = [Some(a.chunks), here.is_some().then_some(a.core)];
            for e0 in (0..EXPERTS).step_by(READ as usize) {
                let mut room = b.parts.tx.room::<2>(s);
                let parts = s.reads(|r| of.map(|chunk| chunk.map(|chunk| r.tiles(room.block(), |x, i| r.segment(x, t.runs.numbers::<16>(e0 + i, chunk & !15))))));
                let mut before = [0u16; READ as usize];
                for (which, part) in parts.into_iter().enumerate() {
                    let (Some(part), Some(chunk)) = (part, of[which]) else { continue };
                    part.push();
                    let part = b.parts.rx.wait(s);
                    let part = part.lines(s);
                    let to = if which == 0 { &mut count[e0 as usize..][..READ as usize] } else { &mut before[..] };
                    for (i, to) in to.iter_mut().enumerate() { *to = lower(part.get(i as u32, chunk & 15)) as u16 }
                }
                first[(e0 / READ) as usize] = all as u16;
                for (e, before) in (e0..e0 + READ).zip(before) {
                    if let Some((hist, list)) = &here {
                        let row = all * 32 + before as u32 + 1;
                        for row in row..row + lower(hist.get(e)) {
                            let pair = list.get(at).value() as usize;
                            rows[pair >> 4][pair & 15] = row as u16;
                            if row > 0xffff { let i = (pair >> 4) * SLOTS as usize + (pair & 15); high[i / 32] |= 1 << i % 32 }
                            at += 1;
                        }
                    }
                    all += tiles_of(count[e as usize] as u32);
                }
            }
            assert!(all <= a.capacity);
            for tile in 0..tiles {
                maps.next(s).lines(|row| {
                    let row = (tile * 32 + row) as usize;
                    from_fn::<_, { SLOTS as usize + 6 }, _>(|slot| Element::new(if slot < SLOTS as usize {
                        let i = row * SLOTS as usize + slot;
                        ((high[i / 32] >> i % 32 & 1) << 16 | rows[row][slot] as u32).wrapping_sub(1)
                    } else { NONE }))
                }).push();
                let (block, page) = (map_out.next(s), first_row + tile * 32);
                sent_maps.add(s.start_writes(|w| w.pages(block, &t.map, |i| page + i)));
            }
        }

        let mut e = a.core;
        while e < EXPERTS {
            let rows = count[e as usize] as u32;
            if rows > 0 {
                let mut page = first[(e / READ) as usize] as u32 + count[(e / READ * READ) as usize..e as usize].iter().map(|n| tiles_of(*n as u32)).sum::<u32>();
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
                let (mut j, mut done) = (0, 0);
                loop {
                    let (mut n, mut of) = (0, [(0u16, 0u16, 0u8, 0u8); PIECES]);
                    while n < PIECES && j < a.chunks {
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
            sent_tokens.add(s.start_writes(|w| w.page(block, &t.sorted, page)));
            page += a.cores;
        }

        let limit = Limit::new(if a.limit > 0 { a.limit } else { (1..JOB).map(|n| (all > n * a.columns) as u32).sum::<u32>() + 1 });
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
            sent_jobs.add(s.start_writes(|w| w.page(block, &t.jobs, column)));
            column += a.cores;
        }
    }));
}
