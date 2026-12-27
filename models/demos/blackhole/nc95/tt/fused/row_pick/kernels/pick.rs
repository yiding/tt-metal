// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! row_pick in safe Rust, in place of pick.cpp and with the same bytes: one row of a tensor as a tensor of one row. The other rows of its tiles are 0.
//! The writer reads the tiles that have the row and writes it to its place, the reader writes the zeros. They write different bytes, so neither waits for the other.
#![forbid(unsafe_code)]
use crate::safe::*;

/// The format by the bytes of a number
pub trait Bytes { type Format; }
pub struct By<const BYTES: u32>;
impl Bytes for By<2> { type Format = Bf16; }
impl Bytes for By<4> { type Format = Fp32; }
pub type Number = <By<{ BYTES }> as Bytes>::Format;

kernel! {
    pick
    constants { BYTES }
    buffers {
        zeros: Zeros = 0, Number, Reader => Reader, push 1, pop 1, depth 1;
        tile:  Row   = 1, Number, Writer => Writer, push 1, pop 1, depth 1;
    }
    tensors { x: Number, out: Number }
    args { core: u32 }
    shared { cores: u32, row: u32 }
}

fn pick(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let columns = t.out.pages();
    let mine = || (a.core..columns).step_by(a.cores as usize);
    k.reader(|dm| {
        let [zeros] = b.zeros.tx.room::<1>(dm).block().tiles();
        Filled::of([zeros.fill(Element::new(0.0))]).push();
        let zeros = b.zeros.rx.wait(dm);
        dm.writes(|w| for column in mine() { w.same_rows(&zeros, 0, 1..32, &t.out, column) })
    });
    k.writer(|dm| for column in mine() {
        dm.reads(|r| r.page(b.tile.tx.reserve(r), &t.x, a.row / 32 * columns + column)).push();
        let x = b.tile.rx.wait(dm);
        dm.writes(|w| w.rows(x.rows_at::<1>(0, (a.row + (cfg!(wrong) && column == 0) as u32) % 32), t.out.rows_at::<1>(column, 0)))
    });
}
