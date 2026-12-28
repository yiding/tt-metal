// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! dsa_glue's o_unpack in safe Rust: the row-major output of sparse_sdpa for rows of a prompt, to those rows of a tensor in tiles, where a row has all heads one after the other. The other rows stay as they are.
//!
//! A unit is one head's 32 rows; each core has a run of them.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/on_the_way.rs"]
mod on_the_way;
use on_the_way::*;

/// Numbers of a head, and its tiles
const HEAD: u32 = 256;
const TILES: u32 = HEAD / 32;

kernel! {
    o_unpack
    constants {}
    buffers {
        rows: Rows = 0, Line<Bf16, { HEAD }>, Reader => Compute, push 32, pop 32, depth 96;
        out:  Out  = 1, Bf16, Compute => Writer, push TILES, pop TILES, depth 3 * TILES;
    }
    tensors { o: Line<Bf16, { HEAD }>, out: Bf16 }
    args { core: u32 }
    // heads: that count, o can have more. rows: of a head. start: the first tile row of out
    shared { cores: u32, heads: u32, rows: u32, start: u32 }
}

fn o_unpack(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let units = || {
        let all = a.rows / 32 * a.heads;
        let (each, more) = (all / a.cores, all % a.cores);
        let first = a.core * each + a.core.min(more);
        first..first + each + (a.core < more) as u32
    };
    k.reader(|dm| dm.scope(|s| {
        assert!(a.core < a.cores && a.rows % 32 == 0 && t.o.pages() >= a.heads * a.rows && t.out.pages() >= (a.start + a.rows / 32) * a.heads * TILES);
        let (mut rows, mut under_way) = (b.rows.tx.blocks(s), Queue::<_, 2>::new());
        for unit in units() {
            let page = unit % a.heads * a.rows + unit / a.heads * 32;
            // TT_METAL_RUST_FLAGS=--wrong: the first row is another one
            under_way.add(s.start_reads(|r| r.pages(rows.next(r), &t.o, |i| page + if cfg!(wrong) && unit == 0 && i == 0 { 1 } else { i })));
        }
        while !under_way.poll() {}
    }));
    k.compute(|c| for _ in units() {
        let rows = b.rows.rx.wait(&c.on);
        let out = b.out.tx.reserve(&c.on);
        c.tilize(&rows, out).push();
    });
    k.writer(|dm| dm.scope(|s| {
        let (mut out, mut sent) = (b.out.rx.take(s), OnTheWay::<_, 2>::new());
        for unit in units() {
            let x = out.next(s);
            sent.add(s.start_writes(|w| w.pages(x, &t.out, |i| (a.start * a.heads + unit) * TILES + i)));
        }
    }));
}
