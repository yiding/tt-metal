// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! dsa_glue's q_pack in safe Rust: a prompt's queries in tiles, as the row-major queries of sparse_sdpa. A row of head h is a page of 512 numbers: 256 zeros, then the query. The heads that the model doesn't have are 0.
//!
//! A unit is one head's 32 rows, 8 tiles; each core has a run of them. The packer gives the rows. Nearly all the time goes into writing to DRAM, so both data movement cores write: the writer the queries, the reader the
//! zeros beside them, and then both of them pages of zeros.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/on_the_way.rs"]
mod on_the_way;
use on_the_way::*;

/// Of sparse_sdpa's query
const HEADS: u32 = 16;
/// Numbers of a head, and its tiles
const HEAD: u32 = 256;
const TILES: u32 = HEAD / 32;

type Page = Line<Bf16, { 2 * HEAD }>;
kernel! {
    q_pack
    constants {}
    buffers {
        q:      Q      = 0, Bf16, Reader => Compute, push TILES, pop TILES, depth 3 * TILES;
        // A unit's rows
        rows:   Rows   = 1, Line<Bf16, { 32 * HEAD }>, Compute => Writer, push 1, pop 1, depth 3;
        // Each data movement core has its own page of zeros.
        zeros:  Zeros  = 2, Page, Reader => Reader, push 1, pop 1, depth 1;
        zeros2: Zeros2 = 3, Page, Writer => Writer, push 1, pop 1, depth 1;
    }
    tensors { q: Bf16, out: Line<Bf16, { 2 * HEAD }> }
    args { core: u32 }
    // heads: that q has. rows: of a head
    shared { cores: u32, heads: u32, rows: u32 }
}

fn q_pack(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let units = || share(a.rows / 32 * a.heads, a.core, a.cores);
    k.reader(|dm| {
        assert!(a.core < a.cores && a.heads <= HEADS && a.rows % 32 == 0 && t.q.pages() == a.rows / 32 * a.heads * TILES && t.out.pages() == HEADS * a.rows);
        dm.reads(|r| r.pages_or_zeros(b.zeros.tx.reserve(r), &t.out, |_| None)).push();
        let zeros = b.zeros.rx.wait(dm);
        dm.scope(|s| {
            let (mut q, mut under_way, mut sent) = (b.q.tx.blocks(s), Queue::<_, 2>::new(), OnTheWay::<_, 2>::new());
            let (first, end) = units();
            for unit in first..end {
                under_way.add(s.start_reads(|r| r.pages(q.next(r), &t.q, |i| unit * TILES + i)));
                let page = first_page(unit, &a);
                sent.add(s.start_writes(|w| for i in 0..32 { w.numbers(&zeros, 0..HEAD, &t.out, page + i, 0) }));
            }
            let (mut page, end) = zero_pages(0, &a);
            while page < end {
                let to = end.min(page + 32);
                sent.add(s.start_writes(|w| for page in page..to { w.page(&zeros, &t.out, page) }));
                page = to;
                under_way.poll();
            }
            while !under_way.poll() {}
        });
    });
    k.compute(|c| {
        let mut rows = c.pack.rows::<Rows, { TILES as usize }>(&mut c.dst);
        let (first, end) = units();
        for _ in first..end {
            let q = b.q.rx.wait(&c.on);
            c.dst.section(|x: [_; TILES as usize]| c.unpack.copy().tiles(x, &q, 0).into(), |x| rows.pack(x, b.rows.tx.reserve(&c.on))).push();
        }
    });
    k.writer(|dm| {
        let (first, end) = units();
        for unit in first..end {
            let (rows, page) = (b.rows.rx.wait(dm), first_page(unit, &a));
            // TT_METAL_RUST_FLAGS=--wrong: the first row of the prompt is another one
            let from = |i: u32| if cfg!(wrong) && unit == 0 && i == 0 { HEAD } else { i * HEAD };
            dm.writes(|w| for i in 0..32 { w.numbers(&rows, from(i)..from(i) + HEAD, &t.out, page + i, HEAD) });
        }
        dm.reads(|r| r.pages_or_zeros(b.zeros2.tx.reserve(r), &t.out, |_| None)).push();
        let zeros = b.zeros2.rx.wait(dm);
        let (first, end) = zero_pages(1, &a);
        dm.writes(|w| for page in first..end { w.page(&zeros, &t.out, page) });
    });
}
/// The part of `all` things that one of `n` has: from the first to the second number, without that
#[inline(always)]
fn share(all: u32, i: u32, n: u32) -> (u32, u32) {
    let (each, more) = (all / n, all % n);
    let first = i * each + i.min(more);
    (first, first + each + (i < more) as u32)
}
/// The units go through all heads of 32 rows, then through those of the next ones, as the tiles of q do.
#[inline(always)]
fn first_page(unit: u32, a: &Args) -> u32 { unit % a.heads * a.rows + unit / a.heads * 32 }
/// The pages of heads that q doesn't have, for one of the two data movement cores
#[inline(always)]
fn zero_pages(second: u32, a: &Args) -> (u32, u32) {
    let (first, end) = share((HEADS - a.heads) * a.rows, 2 * a.core + second, 2 * a.cores);
    (a.heads * a.rows + first, a.heads * a.rows + end)
}
