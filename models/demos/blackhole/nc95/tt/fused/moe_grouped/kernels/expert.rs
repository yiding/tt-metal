// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's dispatch in safe Rust, step 2 of 3 (in place of dispatch_expert.cpp). Core i has the experts i, i + cores, ...: from all chunks' `hist` it makes the expert's page of `runs`, so that no core
//! of map.rs has to read all of `hist`.
//!
//! Only the call's chunks are read. All cores together read each of them 256 times, and a bank gives about 80 of these small pieces in 1 us: reading the last chunk again to fill a block of 32 made 256 rows
//! take 78 us on a card, as 25 of 32 requests went to one bank.
#![forbid(unsafe_code)]
use crate::safe::*;
mod pages;
use pages::*;

/// Chunks whose numbers are read together
const READ: u32 = 32;

kernel! {
    moe_expert
    constants { LOCAL }
    buffers {
        // Each has 16 numbers, in row 0. Only tiles can stay empty.
        parts: Parts = 0, Live<U32>, Reader => Reader, push READ, pop READ, depth READ;
        page:  Page  = 1, Line<U32, { RUNS }>, Reader => Reader, push 1, pop 1, depth 2;
    }
    tensors { hist: Line<U32, { LOCAL + 16 }>, runs: Line<U32, { RUNS }> }
    args { core: u32 }
    shared { cores: u32, chunks: u32 }
}

fn moe_expert(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        assert!(a.chunks <= CHUNKS as u32 && a.cores > 0 && t.hist.pages() == a.chunks && t.runs.pages() == LOCAL);
        let (mut pages, mut out, mut sent) = (b.page.tx.blocks(s), b.page.rx.take(s), OnTheWay::<_, 1>::new());
        let mut e = a.core;
        while e < LOCAL {
            let (mut x, mut before) = ([0u32; CHUNKS + 1], 0);
            for (group, x) in x[..a.chunks as usize].chunks_mut(READ as usize).enumerate() {
                let (first, n) = (group as u32 * READ, x.len() as u32);
                s.reads(|r| r.tiles(b.parts.tx.reserve(r), |part, i| {
                    if i < n { r.segment(part, t.hist.numbers::<16>(first + i, e & !15)) } else { r.segments(part, 0..0, |_| t.hist.numbers(0, 0)) }
                })).push();
                let parts = b.parts.rx.wait(s);
                for (i, x) in x.iter_mut().enumerate() {
                    let of = parts.view(s, i as u32).get(0, e & 15);
                    *x = upper(of) << 16 | before;
                    before += lower(of);
                }
            }
            x[a.chunks as usize] = before;
            pages.next(s).numbers(|i| Element::new(if i <= a.chunks { x[i as usize] } else { 0 })).push();
            let page = out.next(s);
            sent.add(s.start_writes(|w| w.page(page, &t.runs, e)));
            e += a.cores;
        }
    }));
}
