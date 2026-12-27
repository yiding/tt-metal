// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! kv_write's rows of a step in safe Rust, in place of rows.cpp and rows_rm.cpp and with the same bytes: the new rows of up to four lanes to their places in the caches, from the position on that each lane's tensor says.
//!
//! An input tile holds rows of all lanes. A data movement core has one tile of one lane, and writes the lane's rows of it to the tiles of a cache, to the packed cache, or to both. Only these bytes are written, so the caches aren't read, and what is beside the rows can't change.
//! With a page table a cache is a pool of blocks that the lanes share, but the small caches of the first rows have none.
#![forbid(unsafe_code)]
use crate::safe::*;

const LANES: usize = 4;
/// k, v and the index keys
const INPUTS: usize = 3;
/// Instead of a column of the packed cache: the input isn't there
const NONE: u32 = !0;

kernel! {
    kv_rows
    // TABLE: blocks in a lane's row of the page table
    constants { TABLE }
    buffers {
        tile0:  Tile0  = 0, Bf16, Reader => Reader, push 1, pop 1, depth 1;
        tile1:  Tile1  = 1, Bf16, Writer => Writer, push 1, pop 1, depth 1;
        at0:    At0    = 2, Line<I32, 1>, Reader => Reader, push 1, pop 1, depth 1;
        at1:    At1    = 3, Line<I32, 1>, Writer => Writer, push 1, pop 1, depth 1;
        table0: Table0 = 4, Line<I32, { TABLE }>, Reader => Reader, push 1, pop 1, depth 1;
        table1: Table1 = 5, Line<I32, { TABLE }>, Writer => Writer, push 1, pop 1, depth 1;
    }
    // caches: of lane l those of the inputs from INPUTS * l on
    tensors { inputs: [Bf16; INPUTS], position: [Line<I32, 1>; LANES], caches: [Bf16; LANES * INPUTS], packed: [Line<Bf16, 512>; LANES], table: Line<I32, { TABLE }> }
    args { core: u32 }
    // inputs, lanes, rows: how many. first: of each lane, its first row of the inputs. column: of each input, its first number in a packed row.
    // limit: of each cache, the rows that it has. paged: whether the table is for it, a bit for each. pages: whether it is for the packed ones. entry: of each lane, its row of the table. shift: of the rows of a block
    shared { inputs: u32, lanes: u32, rows: u32, first: [u32; LANES], column: [u32; INPUTS], limit: [u32; LANES * INPUTS], paged: u32, pages: bool, entry: [u32; LANES], shift: u32 }
}

fn kv_rows(mut k: Kernel, b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| write(dm, 2 * a.core, b.tile0, b.at0, b.table0, &t, &a));
    k.writer(|dm| write(dm, 2 * a.core + 1, b.tile1, b.at1, b.table1, &t, &a));
}

/// What one data movement core does: the `job`-th tile of all lanes.
#[inline(always)]
fn write<P: DataMovement, T, N, L>(dm: &mut Dm<P>, job: u32, mut tile: Ends<T>, mut at: Ends<N>, mut table: Ends<L>, t: &Tensors, a: &Args)
where T: Buffer<Format = Bf16, From = P, To = P>, N: Buffer<Format = Line<I32, 1>, From = P, To = P>, L: Buffer<Format = Line<I32, { TABLE }>, From = P, To = P> {
    let all: u32 = (0..a.inputs).map(|i| t.inputs.get(i).pages()).sum();
    let (lane, mut tile_column, mut i) = (job / all, job % all, 0);
    if lane >= a.lanes { return }
    while tile_column >= t.inputs.get(i).pages() { tile_column -= t.inputs.get(i).pages(); i += 1 }
    let (input, l) = (t.inputs.get(i), lane as usize);
    let cache = l * INPUTS + i as usize;
    let cache_paged = a.paged >> cache & 1 != 0;
    let (x, start, blocks) = dm.reads(|r| (
        r.page(tile.tx.reserve(r), &input, tile_column),
        r.page(at.tx.reserve(r), &t.position.get(lane), 0),
        (cache_paged || a.pages).then(|| r.page(table.tx.reserve(r), &t.table, a.entry[l]))));
    x.push();
    let (x, start) = (tile.rx.wait(dm), start.numbers(dm).get(0).value() as u32);
    let blocks = blocks.as_ref().map(|x| x.numbers(dm));
    // The place of the lane's row `row`. None behind the table's end, where C++ takes what is in memory there.
    let place = |row: u32, paged: bool| match &blocks {
        Some(x) if paged => (row >> a.shift < TABLE).then(|| (x.get(row >> a.shift).value() as u32) << a.shift | row & (1 << a.shift) - 1),
        _ => Some(row)
    };
    dm.writes(|w| for r in 0..a.rows {
        let (from, row) = (a.first[l] + r, start.wrapping_add(r));
        if row < a.limit[cache] && let Some(to) = place(row, cache_paged) {
            let to = to ^ (cfg!(wrong) && job == 0) as u32;
            w.rows(x.rows_at::<1>(0, from), t.caches.get(cache as u32).rows_at::<1>(to / 32 * input.pages() + tile_column, to % 32))
        }
        if a.column[i as usize] != NONE && let Some(to) = place(row, a.pages) {
            let packed = t.packed.get(lane);
            if to < packed.pages() { w.segment(&x, (0, from), &packed, to, a.column[i as usize] + 32 * tile_column) }
        }
    });
}
