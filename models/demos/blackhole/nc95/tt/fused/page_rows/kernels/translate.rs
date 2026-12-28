// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! page_rows.translate in safe Rust, in place of translate.cpp and with the same results: the ids of the keys that a lane's rows selected, from the lane's rows to rows of the pool. 0xFFFFFFFF, no key, stays, and so does the order.
//!
//! Only data movement, by both data movement cores of all tiles, each with reads and writes of its own. What takes the time is loading an id from L1, at least 8 cycles, and its block of the page table. So
//!  - 8 ids are loaded one after the other before the first is needed;
//!  - the page table is in the core's own memory, where a load takes 2 cycles, and as what to add to an id, so that one comparison finds the ids to leave alone, too;
//!  - the next page is read while this one is translated, and nobody waits for a write but for its room.
//! A call with fewer pages than that has work for is dealt out by quarters of a page.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::array::from_fn;
mod law;

/// Ids of a row
const K: u32 = 2048;
const PIECES: u32 = 4;
const PIECE: u32 = K / PIECES;
/// Ids that are loaded together
const TOGETHER: u32 = 8;
/// Pages of a processor in L1: one that is read, one that is translated and one that is written
const PAGES: u32 = 3;

kernel! {
    page_rows
    // TABLE: blocks in a lane's row of the page table
    constants { TABLE }
    buffers {
        table0: Table0 = 0, Line<I32, { TABLE }>, Reader => Reader, push 1, pop 1, depth 1;
        table1: Table1 = 1, Line<I32, { TABLE }>, Writer => Writer, push 1, pop 1, depth 1;
        page0:  Page0  = 2, Line<U32, K>, Reader => Reader, push 1, pop 1, depth PAGES;
        page1:  Page1  = 3, Line<U32, K>, Writer => Writer, push 1, pop 1, depth PAGES;
        piece0: Piece0 = 4, Line<U32, PIECE>, Reader => Reader, push 1, pop 1, depth 1;
        piece1: Piece1 = 5, Line<U32, PIECE>, Writer => Writer, push 1, pop 1, depth 1;
    }
    tensors { ids: Line<U32, K>, table: Line<I32, { TABLE }>, out: Line<U32, K> }
    // lane: its page of the table. shift: of the rows of a block. first: the output's page for the first one of `ids`, which can be the output itself.
    args { core: u32 }
    shared { cores: u32, lane: u32, shift: u32, first: u32 }
}

fn page_rows(mut k: Kernel, b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| translate(dm, 0, b.table0, b.page0, b.piece0, &t, &a));
    k.writer(|dm| translate(dm, 1, b.table1, b.page1, b.piece1, &t, &a));
}

/// The ids of a block, as rows of the pool. `wrong`: with an error in the first one, for the check.
#[inline(always)]
fn pooled<'a, const N: u32, B: Buffer<Format = Line<U32, N>, From: DataMovement>, S: Size<B>>(ids: Filled<'a, B, S>, steps: &[u32], shift: u32, wrong: bool) -> Filled<'a, B, S> {
    let mut ids = ids.table();
    for i in 0..N / TOGETHER {
        let some: [u32; TOGETHER as usize] = from_fn(|j| ids[i * TOGETHER + j as u32]);
        for (j, id) in some.into_iter().enumerate() { ids[i * TOGETHER + j as u32] = law::pool_row(id, steps, shift) }
    }
    if cfg!(wrong) && wrong { ids[0] ^= 1 }
    ids.done()
}

/// What data movement core `which` of a tile does.
#[inline(always)]
fn translate<P: DataMovement, T, L, S>(dm: &mut Dm<P>, which: u32, mut table: Ends<T>, mut pages: Ends<L>, mut piece: Ends<S>, t: &Tensors, a: &Args)
where T: Buffer<Format = Line<I32, { TABLE }>, From = P, To = P>, L: Buffer<Format = Line<U32, K>, From = P, To = P>, S: Buffer<Format = Line<U32, PIECE>, From = P, To = P> {
    let (rows, workers, me) = (t.ids.pages(), 2 * a.cores, 2 * a.core + which);
    let whole = !law::by_pieces(rows, PIECES, workers);
    if me >= if whole { rows } else { rows * PIECES } { return }
    let mut steps = [0; TABLE as usize];
    {
        let blocks = dm.reads(|r| r.page(table.tx.reserve(r), &t.table, a.lane));
        let blocks = blocks.numbers(dm);
        for (i, step) in steps.iter_mut().enumerate() { *step = law::step(i as u32, blocks.get(i as u32).value() as u32, a.shift) }
    }
    if !whole {
        let (row, first) = (me / PIECES, me % PIECES * PIECE);
        let ids = dm.reads(|r| r.segment(piece.tx.reserve(r), t.ids.numbers::<PIECE>(row, first)));
        pooled(ids, &steps, a.shift, me == 0).push();
        let ids = piece.rx.wait(dm);
        dm.writes(|w| w.numbers(&ids, 0..PIECE, &t.out, a.first + row, first));
        return
    }
    dm.scope(|s| {
        let (mut room, mut ready, mut written) = (pages.tx.blocks(s), pages.rx.take(s), None);
        let mut row = me;
        let mut next = Some(s.start_reads(|r| r.page(room.next(r), &t.ids, row)));
        while let Some(ids) = next.take() {
            if row + workers < rows { next = Some(s.start_reads(|r| r.page(room.next(r), &t.ids, row + workers))) }
            pooled(ids.wait(), &steps, a.shift, row == 0).push();
            let (ids, to) = (ready.next(s), a.first + row);
            if let Some(before) = written.replace(s.start_writes(|w| w.page(ids, &t.out, to))) { drop(before.wait()) }
            row += workers;
        }
    })
}
