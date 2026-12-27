// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! kv_write's chunk_rows in safe Rust, in place of chunk_rm.cpp and with the same bytes: the rows of a prompt's part, v and k as tiles, to a packed row-major cache, through a page table or not. Only rows `lo` to `end - 1` are written.
//!
//! Only data movement, by both data movement cores of all tiles, each with rows of tiles of its own. No number goes through the RISC-V cores: each half row of a tile is written straight to its place.
#![forbid(unsafe_code)]
use crate::safe::*;
mod places;
use places::Places;

/// Tiles of v or k in a row, and numbers
const COLUMNS: u32 = 8;
const WIDTH: u32 = 32 * COLUMNS;

kernel! {
    chunk_rows
    // TABLE: blocks in a lane's row of the page table
    constants { TABLE }
    buffers {
        tiles0: Tiles0 = 0, Bf16, Reader => Reader, push COLUMNS, pop 2 * COLUMNS, depth 2 * COLUMNS;
        tiles1: Tiles1 = 1, Bf16, Writer => Writer, push COLUMNS, pop 2 * COLUMNS, depth 2 * COLUMNS;
        table0: Table0 = 2, Line<I32, { TABLE }>, Reader => Reader, push 1, pop 1, depth 1;
        table1: Table1 = 3, Line<I32, { TABLE }>, Writer => Writer, push 1, pop 1, depth 1;
    }
    tensors { v: Bf16, k: Bf16, packed: Line<Bf16, { 2 * WIDTH }>, table: Line<I32, { TABLE }> }
    args { core: u32 }
    // start: the lane's row for row 0. paged: whether the table is for the cache. entry: the lane's row of the table. shift: of the rows of a block
    shared { cores: u32, start: u32, lo: u32, end: u32, paged: bool, entry: u32, shift: u32 }
}

fn chunk_rows(mut k: Kernel, b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| write(dm, 2 * a.core, b.tiles0, b.table0, &t, &a));
    k.writer(|dm| write(dm, 2 * a.core + 1, b.tiles1, b.table1, &t, &a));
}

#[inline(always)]
fn write<P: DataMovement, T, L>(dm: &mut Dm<P>, first: u32, mut tiles: Ends<T>, mut table: Ends<L>, t: &Tensors, a: &Args)
where T: Buffer<Format = Bf16, From = P, To = P>, L: Buffer<Format = Line<I32, { TABLE }>, From = P, To = P> {
    // Rows of tiles that have a row to write
    let mut part = first + a.lo / 32;
    if 32 * part >= a.end { return }
    let blocks = dm.reads(|r| a.paged.then(|| r.page(table.tx.reserve(r), &t.table, a.entry)));
    let places = Places { blocks: blocks.as_ref().map(|x| x.numbers(dm)), shift: a.shift };
    while 32 * part < a.end {
        let (v, k) = dm.reads(|r| {
            let (mut room, page) = (tiles.tx.room::<2>(r), |i| part * COLUMNS + i);
            (r.pages(room.block(), &t.v, page), r.pages(room.block(), &t.k, page))
        });
        v.push();
        k.push();
        let x = tiles.rx.wait(dm);
        let row = 32 * part;
        dm.writes(|w| for i in a.lo.saturating_sub(row)..Ord::min(32, a.end - row) {
            if let Some(to) = places.row(a.start + row + i) {
                let to = to ^ (cfg!(wrong) && row + i == a.lo) as u32;
                for column in 0..2 * COLUMNS { w.segment(&x, (column, i), &t.packed, to, 32 * column) }
            }
        });
        part += 2 * a.cores;
    }
}
