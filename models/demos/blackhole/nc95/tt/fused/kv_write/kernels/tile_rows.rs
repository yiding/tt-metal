// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! kv_write's tile_rows in safe Rust, in place of tile_rows.cpp and with the same bytes: whole rows of tiles of a prompt's part to a cache, through a page table or not.
//!
//! Only data movement, by both data movement cores of all tiles, each with tiles of its own. The next tile is read while the last one is written.
#![forbid(unsafe_code)]
use crate::safe::*;
mod places;
use places::Places;

/// Tiles of a data movement core in L1: one that is read, one or two that are written
const TILES: u32 = 3;

kernel! {
    tile_rows
    // TABLE: blocks in a lane's row of the page table
    constants { TABLE }
    buffers {
        tile0:  Tile0  = 0, Bf16, Reader => Reader, push 1, pop 1, depth TILES;
        tile1:  Tile1  = 1, Bf16, Writer => Writer, push 1, pop 1, depth TILES;
        table0: Table0 = 2, Line<I32, { TABLE }>, Reader => Reader, push 1, pop 1, depth 1;
        table1: Table1 = 3, Line<I32, { TABLE }>, Writer => Writer, push 1, pop 1, depth 1;
    }
    tensors { x: Bf16, cache: Bf16, table: Line<I32, { TABLE }> }
    args { core: u32 }
    // columns, rows: of tiles. start: the cache's row of tiles for the first one. paged: whether the table is for it. entry: the lane's row of the table. shift: of the rows of a block
    shared { cores: u32, columns: u32, rows: u32, start: u32, paged: bool, entry: u32, shift: u32 }
}

fn tile_rows(mut k: Kernel, b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| copy(dm, 2 * a.core, b.tile0, b.table0, &t, &a));
    k.writer(|dm| copy(dm, 2 * a.core + 1, b.tile1, b.table1, &t, &a));
}

#[inline(always)]
fn copy<P: DataMovement, T, L>(dm: &mut Dm<P>, first: u32, mut tile: Ends<T>, mut table: Ends<L>, t: &Tensors, a: &Args)
where T: Buffer<Format = Bf16, From = P, To = P>, L: Buffer<Format = Line<I32, { TABLE }>, From = P, To = P> {
    let tiles = a.rows * a.columns;
    if first >= tiles { return }
    let blocks = dm.reads(|r| a.paged.then(|| r.page(table.tx.reserve(r), &t.table, a.entry)));
    let places = Places { blocks: blocks.as_ref().map(|x| x.numbers(dm)), shift: a.shift };
    dm.scope(|s| {
        let (mut room, mut ready, mut written) = (tile.tx.blocks(s), tile.rx.take(s), None);
        let mut i = first;
        let mut next = Some(s.start_reads(|r| r.page(room.next(r), &t.x, i)));
        while let Some(x) = next.take() {
            let after = i + 2 * a.cores;
            if after < tiles { next = Some(s.start_reads(|r| r.page(room.next(r), &t.x, after))) }
            x.wait().push();
            let x = ready.next(s);
            if let Some(to) = places.row((a.start + i / a.columns) * 32) {
                let to = to / 32 * a.columns + (i % a.columns ^ (cfg!(wrong) && i == 0) as u32);
                if let Some(before) = written.replace(s.start_writes(|w| w.page(x, &t.cache, to))) { drop(before.wait()) }
            }
            i = after;
        }
    })
}
