// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! ar_rows' unshard in safe Rust: the first rows of a product whose tiles are in shards on the cores that made them, packed in the pages that resid's step reads (../../kernels/ar_pages.rs). The bits stay as they are, and
//! nothing is computed. The rows are an argument, so one program does all.
//!
//! Each core has whole pieces of the hidden. If they are also for the other card, it writes them a second time, to `staging` in L1 of the core that sends them (../../line_gather), and tells that core when they are there.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/ar_pages.rs"]
mod ar_pages;
use ar_pages::*;

kernel! {
    unshard
    constants { }
    buffers {
        // What is behind the rows that there are is old. It isn't written.
        piece: Piece = 0, Halves<Fp32, { PIECE }>, Reader => Writer, push 1, pop 1, depth 2;
    }
    tensors { y: OwnShard<Live<Fp32>>, staging: Staging, out: Parts }
    // ready: of the core that sends this core's tiles to the other card
    args { shard: u32, ready: Option<Raise<4>> }
    // live: rows of the tiles. tiles: of a shard. This card's part is number `part` of `parts` in `out`. rows: pages of a part, which are what line_gather calls rows
    shared { live: u32, tiles: u32, part: u32, parts: u32, rows: u32 }
}

fn unshard(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let y = t.y.shard(dm, a.shard);
        assert!(y.tiles() == a.tiles && a.tiles % PIECE == 0);
        for first in (0..a.tiles).step_by(PIECE as usize) {
            // TT_METAL_RUST_FLAGS=--wrong: the first tile of the first core is the next one
            let wrong = (cfg!(wrong) && a.shard == 0 && first == 0) as u32;
            dm.reads(|r| r.to_halves(b.piece.tx.reserve(r), a.live, |i| y.first_rows(first + i.max(wrong)))).push();
        }
    });
    k.writer(|dm| {
        let out = t.out.of_rows(a.live);
        assert!(t.out.pages() == a.parts * a.rows);
        let staging = a.ready.is_some().then(|| t.staging.of_rows(a.live));
        for first in (0..a.tiles).step_by(PIECE as usize) {
            let (piece, column) = (b.piece.rx.wait(dm), a.shard * a.tiles + first);
            dm.writes(|w| {
                w.halves(&piece, out.place(a.part, a.parts, column));
                if let Some(staging) = staging { w.halves(&piece, staging.place(0, 1, column)) }
            });
        }
        if let Some(ready) = a.ready { ready.up(dm) }
    });
}
