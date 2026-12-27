// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! kv_write's keep_front in safe Rust, in place of keep_front.cpp and with the same bytes: the first rows of a prompt's part, in its first row of tiles, get what the cache has in the rows where the part will go. Each core has a column of tiles.
#![forbid(unsafe_code)]
use crate::safe::*;
mod places;
use places::Places;

kernel! {
    keep_front
    // TABLE: blocks in a lane's row of the page table
    constants { TABLE }
    buffers {
        tile:  Old   = 0, Bf16, Writer => Writer, push 1, pop 1, depth 1;
        table: Table = 1, Line<I32, { TABLE }>, Writer => Writer, push 1, pop 1, depth 1;
    }
    tensors { x: Bf16, cache: Bf16, table: Line<I32, { TABLE }> }
    args { column: u32 }
    // columns: of tiles. start: the cache's row of tiles. rows: how many. paged: whether the table is for the cache. entry: the lane's row of the table. shift: of the rows of a block
    shared { columns: u32, start: u32, rows: u32, paged: bool, entry: u32, shift: u32 }
}

fn keep_front(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.writer(|dm| {
        let blocks = dm.reads(|r| a.paged.then(|| r.page(b.table.tx.reserve(r), &t.table, a.entry)));
        let places = Places { blocks: blocks.as_ref().map(|x| x.numbers(dm)), shift: a.shift };
        let Some(row) = places.row(32 * a.start) else { return };
        dm.reads(|r| r.page(b.tile.tx.reserve(r), &t.cache, row / 32 * a.columns + a.column)).push();
        let old = b.tile.rx.wait(dm);
        dm.writes(|w| w.same_rows(&old, 0, 0..a.rows + (cfg!(wrong) && a.column == 0) as u32, &t.x, a.column))
    });
}
