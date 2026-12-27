// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! sparse_attend's q_rows in safe Rust, in place of q_rows.cpp and q_rows_lanes.cpp and with the same bytes: the queries of a step, one row of tiles, as the row-major queries of up to four attention calls. Each has the next `rows` rows.
//! A row of head h is a page of 512 numbers: 256 zeros, then the query. sparse_sdpa wants 32 heads, those that the model doesn't have are 0.
//!
//! Only data movement, and no number goes through the RISC-V cores: the writer reads a head's tiles and writes each half row of them to its place, the reader writes the zeros. They write different bytes, so neither waits for the other.
#![forbid(unsafe_code)]
use crate::safe::*;

/// Of sparse_sdpa's query
const HEADS: u32 = 32;
/// Numbers of a head, and its tiles
const HEAD: u32 = 256;
const TILES: u32 = HEAD / 32;
const CALLS: u32 = 4;

kernel! {
    q_rows
    constants {}
    buffers {
        zeros: Zeros = 0, Line<Bf16, { 2 * HEAD }>, Reader => Reader, push 1, pop 1, depth 1;
        tiles: Head  = 1, Bf16, Writer => Writer, push TILES, pop TILES, depth TILES;
    }
    tensors { q: Bf16, outs: [Line<Bf16, { 2 * HEAD }>; CALLS as usize] }
    args { head: u32 }
    // rows: of each call. heads: that q has
    shared { heads: u32, rows: [u32; CALLS as usize] }
}

fn q_rows(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        dm.reads(|r| r.pages_or_zeros(b.zeros.tx.reserve(r), &t.outs.get(0), |_| None)).push();
        let zeros = b.zeros.rx.wait(dm);
        dm.writes(|w| for (call, &rows) in a.rows.iter().enumerate().filter(|x| *x.1 != 0) {
            let out = t.outs.get(call as u32);
            for r in 0..rows { w.numbers(&zeros, 0..HEAD, &out, a.head * rows + r, 0) }
            let mut head = a.head + a.heads;
            while head < HEADS {
                for r in 0..rows { w.page(&zeros, &out, head * rows + r) }
                head += a.heads
            }
        });
    });
    k.writer(|dm| {
        dm.reads(|r| r.pages(b.tiles.tx.reserve(r), &t.q, |i| a.head * TILES + i)).push();
        let q = b.tiles.rx.wait(dm);
        dm.writes(|w| {
            let mut row = 0;
            for (call, &rows) in a.rows.iter().enumerate().filter(|x| *x.1 != 0) {
                let out = t.outs.get(call as u32);
                for r in 0..rows {
                    for i in 0..TILES { w.segment(&q, (i, (row + (cfg!(wrong) && a.head == 0) as u32) % 32), &out, a.head * rows + r, HEAD + 32 * i) }
                    row += 1
                }
            }
        });
    });
}
