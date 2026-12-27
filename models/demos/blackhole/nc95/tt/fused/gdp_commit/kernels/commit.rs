// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! gdp_commit in safe Rust, in place of copy.cpp and with the same bytes: each GDP state goes back to where it was after an accepted row. S gets the row's snapshot, and the rows of the convolution's window those that the history has behind it.
//!
//! A state has two cores. Of each the reader copies half of S, the writer half of the window's tiles. Only the window's three rows are written, its tiles aren't read.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::array::from_fn;

/// Tiles that are read together
const BATCH: usize = 4;
const CORES: u32 = 2;
/// Rows of the window
const WINDOW: u32 = 3;

kernel! {
    commit
    constants { STATES }
    buffers {
        s:       S       = 0, Fp32, Reader => Reader, push 1, pop 1, depth 2 * BATCH as u32;
        history: History = 1, Bf16, Writer => Writer, push 1, pop 1, depth 1;
        rows0:   Rows0   = 2, Line<U32, 32>, Reader => Reader, push 1, pop 1, depth 1;
        rows1:   Rows1   = 3, Line<U32, 32>, Writer => Writer, push 1, pop 1, depth 1;
    }
    tensors { snapshots: [Fp32; STATES as usize], states: [Fp32; STATES as usize], histories: [Bf16; STATES as usize], windows: [Bf16; STATES as usize], accepted: Line<U32, 32> }
    args { state: u32, half: u32 }
    // told: `row` is each state's number in `accepted`, and nothing is copied if all rows were accepted. Else it is the accepted row
    shared { told: bool, row: [u32; STATES as usize] }
}

fn commit(mut k: Kernel, b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| state(dm, b.s, b.rows0, &t, &a));
    k.writer(|dm| window(dm, b.history, b.rows1, &t, &a));
}
/// The accepted row, None if there is nothing to copy.
#[inline(always)]
fn accepted<P: DataMovement, B: Buffer<Format = Line<U32, 32>, From = P, To = P>>(dm: &mut Dm<P>, mut rows: Ends<B>, t: &Tensors, a: &Args) -> Option<u32> {
    let row = a.row[a.state as usize];
    if !a.told { return Some(row) }
    let all = t.snapshots.get(a.state).pages() / t.states.get(a.state).pages();
    let told = dm.reads(|r| r.page(rows.tx.reserve(r), &t.accepted, 0));
    let row = told.numbers(dm).get(row).value();
    (row < all - 1).then_some(row)
}
/// This core's half of n tiles
#[inline(always)]
fn mine(n: u32, a: &Args) -> core::ops::Range<u32> { a.half * n / CORES..(a.half + 1) * n / CORES }

#[inline(always)]
fn state(dm: &mut Dm<Reader>, mut tile: Ends<S>, rows: Ends<Rows0>, t: &Tensors, a: &Args) {
    let Some(row) = accepted(dm, rows, t, a) else { return };
    let (from, to) = (t.snapshots.get(a.state), t.states.get(a.state));
    let (n, tiles) = (to.pages(), mine(to.pages(), a));
    dm.scope(|s| {
        let (mut room, mut ready, mut written) = (tile.tx.blocks(s), tile.rx.take(s), None);
        let mut i = tiles.start;
        while i < tiles.end {
            let some = Ord::min(tiles.end - i, BATCH as u32);
            let got: [Option<_>; BATCH] = s.reads(|r| from_fn(|k| (k < some as usize).then(|| r.page(room.next(r), &from, row * n + i + k as u32))));
            for x in got.into_iter().flatten() { x.push() }
            let x: [Option<_>; BATCH] = from_fn(|k| (k < some as usize).then(|| ready.next(s)));
            let mut to_tile = i;
            let leaving = s.start_writes(|w| x.map(|x| x.map(|x| { to_tile += 1; w.page(x, &to, to_tile - 1) })));
            if let Some(before) = written.replace(leaving) { for x in before.wait() { drop(x) } }
            i += some
        }
    })
}
#[inline(always)]
fn window(dm: &mut Dm<Writer>, mut tile: Ends<History>, rows: Ends<Rows1>, t: &Tensors, a: &Args) {
    let Some(row) = accepted(dm, rows, t, a) else { return };
    let (from, to) = (t.histories.get(a.state), t.windows.get(a.state));
    for i in mine(to.pages(), a) {
        dm.reads(|r| r.page(tile.tx.reserve(r), &from, i)).push();
        let x = tile.rx.wait(dm);
        dm.writes(|w| w.rows(x.rows_at::<WINDOW>(0, row + 1), to.rows_at::<WINDOW>(i, (cfg!(wrong) && a.state == 0) as u32)))
    }
}
