// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! sparse_attend's o_rows in safe Rust, in place of o_rows.cpp and o_rows_lanes.cpp and with the same bytes: the row-major outputs of up to four attention calls, a page of 256 numbers for each head and row, as one row of tiles with the rows of all calls one after the other. The tiles' other rows are 0.
//!
//! Only data movement, and no number goes through the RISC-V cores: each half row of the output is written from its place in the page. Both data movement cores do this, each for every other row, and the reader writes the zeros first.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::array::from_fn;

/// Numbers of a head, and its tiles
const HEAD: u32 = 256;
const TILES: u32 = HEAD / 32;
const CALLS: u32 = 4;
/// The most rows of all calls that one of the two cores has
const MINE: u32 = 8;

kernel! {
    o_rows
    constants {}
    buffers {
        zeros: Zeros = 0, Bf16, Reader => Reader, push 1, pop 1, depth 1;
        page0: Page0 = 1, Line<Bf16, HEAD>, Reader => Reader, push 1, pop 1, depth MINE;
        page1: Page1 = 2, Line<Bf16, HEAD>, Writer => Writer, push 1, pop 1, depth MINE;
    }
    tensors { os: [Line<Bf16, HEAD>; CALLS as usize], out: Bf16 }
    args { head: u32 }
    // rows: of each call
    shared { rows: [u32; CALLS as usize] }
}

fn o_rows(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let all: u32 = a.rows.iter().sum();
    k.reader(|dm| {
        let [zeros] = b.zeros.tx.room::<1>(dm).block().tiles();
        Filled::of([zeros.fill(Element::new(0.0))]).push();
        let zeros = b.zeros.rx.wait(dm);
        dm.writes(|w| for i in 0..TILES { w.same_rows(&zeros, 0, all..32, &t.out, a.head * TILES + i) });
        rows(dm, 0, all, b.page0, &t, &a)
    });
    k.writer(|dm| rows(dm, 1, all, b.page1, &t, &a));
}
/// Rows `first`, `first` + 2 and so on: all pages are read at once, then written one by one.
#[inline(always)]
fn rows<P: DataMovement, L: Buffer<Format = Line<Bf16, HEAD>, From = P, To = P>>(dm: &mut Dm<P>, first: u32, all: u32, mut pages: Ends<L>, t: &Tensors, a: &Args) {
    if first >= all { return }
    let got: [Option<_>; MINE as usize] = dm.reads(|r| {
        let mut room = pages.tx.room::<{ MINE as usize }>(r);
        // The call that has the row, and its first one
        let (mut call, mut start) = (0, 0);
        from_fn(|i| {
            let row = first + 2 * i as u32;
            if row >= all { return None }
            while row - start >= a.rows[call] { start += a.rows[call]; call += 1 }
            Some(r.page(room.block(), &t.os.get(call as u32), a.head * a.rows[call] + row - start))
        })
    });
    for page in got.into_iter().flatten() { page.push() }
    let mut row = first;
    while row < all {
        let page = pages.rx.wait(dm);
        dm.writes(|w| for i in 0..2 * TILES {
            w.half_row(&page, (i + (cfg!(wrong) && row == 0) as u32) % (2 * TILES), t.out.half_row(a.head * TILES + i / 2, row, i % 2))
        });
        row += 2
    }
}
