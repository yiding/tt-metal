// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! ar_rows' unshard in safe Rust: the rows of a product whose tiles are in shards on the cores that made them, to a tensor with a page for each row. The bits stay as they are.
//!
//! Each core has the same tiles of all rows, so a run of numbers in each page. It makes rows of PIECE tiles at a time. If the rows are also for the other card, it writes them a second time, to
//! `staging` in L1 of the core that sends them (../../line_gather), and tells that core when they are there.
#![forbid(unsafe_code)]
use crate::safe::*;

/// Tiles that become rows together
const PIECE: u32 = 4;

kernel! {
    unshard
    // N: numbers of a row
    constants { ROWS, N }
    buffers {
        // The rows from ROWS on are whatever was there. They are not written.
        tiles: Tiles = 0, Live<Fp32>, Reader => Compute, push PIECE, pop PIECE, depth { 2 * PIECE }, unpack_to Dst;
        // The first 16 rows of PIECE tiles
        lines: Lines_ = 1, Line<Fp32, { PIECE * 512 }>, Compute => Writer, push 1, pop 1, depth 2;
    }
    tensors { y: OwnShard<Part<Fp32, ROWS, 32>>, staging: Line<Fp32, { N / 2 }>, out: Line<Fp32, { N }> }
    args { shard: u32, gather: Option<Gather> }
    // tiles: of a shard. first_page: of out
    shared { tiles: u32, first_page: u32 }
}
arguments! {
    /// Each of the two cores that send has half of every row: the pages of `staging` from `first_page` on.
    pub struct Gather { first_page: u32, ready: Raise<4> }
}

fn unshard(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let y = t.y.shard(dm, a.shard);
        assert!(y.tiles() == a.tiles && ROWS <= 16);
        for first in (0..a.tiles).step_by(PIECE as usize) {
            // Behind the last tile: that one again, which nobody writes
            dm.reads(|r| r.tiles(b.tiles.tx.reserve(r), |x, i| r.some_rows(x, 0, y.rows::<0, ROWS>((first + i).min(a.tiles - 1))))).push();
        }
    });
    k.compute(|c| {
        let mut lines = c.pack.rows::<Lines_, { PIECE as usize }>(&mut c.dst);
        for _ in 0..a.tiles.div_ceil(PIECE) {
            let x = b.tiles.rx.wait(&c.on);
            c.dst.section(|to: [_; PIECE as usize]| c.unpack.copy().tiles(to, &x, 0).into(), |y| lines.pack(y, b.lines.tx.reserve(&c.on))).push();
        }
    });
    k.writer(|dm| {
        for first in (0..a.tiles).step_by(PIECE as usize) {
            let (lines, numbers) = (b.lines.rx.wait(dm), PIECE.min(a.tiles - first) * 32);
            let column = (a.shard * a.tiles + first) * 32;
            dm.writes(|w| for row in 0..ROWS {
                // TT_METAL_RUST_FLAGS=--wrong: the first row of the first core is the next one
                let start = if cfg!(wrong) && row == 0 && column == 0 { 1 } else { row } * PIECE * 32;
                w.numbers(&lines, start..start + numbers, &t.out, a.first_page + row, column);
                if let Some(to) = a.gather { w.numbers(&lines, start..start + numbers, &t.staging, to.first_page + row, column % (N / 2)) }
            });
        }
        if let Some(to) = a.gather { to.ready.up(dm) }
    });
}
