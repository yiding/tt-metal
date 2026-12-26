// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The core that reads the lanes' positions, deals out the other cores, and tells them, see lanes.rs. It does nothing else.
#![forbid(unsafe_code)]
use crate::safe::*;
mod deal;
mod lanes;
use deal::*;
use lanes::*;

kernel! {
    dealer
    // CORES: those that it deals out. CHUNKS: those that the score tensor has room for
    constants { LANES, ROWS, CORES, CHUNKS }
    buffers {
        dealt:     Dealt     = 0, Lanes16, Reader => Reader, push 1, pop 1, depth 1;
        positions: Positions = 1, Line<I32, 1>, Reader => Reader, push LANES, pop LANES, depth LANES;
    }
    links { send: Where, sent by Reader: Dealt; }
    // Of each lane's first row
    tensors { p0: Line<I32, 1>, p1: Line<I32, 1>, p2: Line<I32, 1>, p3: Line<I32, 1> }
    args { to: Destinations<Where> }
}

fn dealer(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        dm.reads(|r| r.tiles(b.positions.tx.reserve(r), |x, l| match l { 0 => r.tile(x, &t.p0, 0), 1 => r.tile(x, &t.p1, 0), 2 => r.tile(x, &t.p2, 0), _ => r.tile(x, &t.p3, 0) })).push();
        let p = b.positions.rx.wait(dm);
        let p = p.lines(dm);
        let positions = core::array::from_fn(|l| if (l as u32) < LANES { p.get(l as u32, 0).value() as u32 } else { 0 });
        b.dealt.tx.reserve(dm).lines(|_| line(&positions, LANES as usize, ROWS, CORES, CHUNKS)).push();
        let x = b.dealt.rx.wait(dm);
        b.send.send(dm, &x, a.to);
    });
    k.compute(|_| {});
    k.writer(|_| {});
}
