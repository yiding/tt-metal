// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Only for tools/select_deal_check.py: the start of select.rs. Each core writes down the work that it would do.
#![forbid(unsafe_code)]
use crate::safe::*;
mod deal;
mod lanes;
use deal::*;
use lanes::*;

arguments! {
    /// How a core gets the positions. `Alone`: every core reads and deals for itself, to measure what the multicast is worth.
    enum Role { Told(Takes<Where>), Alone }
}
kernel! {
    deal_check
    // CORES: those that are dealt out. CHUNKS: those that the score tensor has room for
    constants { LANES, ROWS, CORES, CHUNKS }
    buffers {
        told:      Told      = 0, Lanes16, Where => Reader, push 1, pop 1, depth 1;
        dealt:     Dealt     = 1, Lanes16, Reader => Reader, push 1, pop 1, depth 1;
        positions: Positions = 2, Line<I32, 1>, Reader => Reader, push LANES, pop LANES, depth LANES;
        out:       Out       = 3, Line<U32, 16>, Writer => Writer, push 1, pop 1, depth 1;
    }
    numbers { work: [u32; 10] = 4 from Reader; }
    links { heard: Where, received by Reader: Told; }
    tensors { p0: Line<I32, 1>, p1: Line<I32, 1>, p2: Line<I32, 1>, p3: Line<I32, 1>, out: Line<U32, 16> }
    args { core: u32, role: Role }
}

fn deal_check(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let work = match a.role {
            Role::Told(takes) => {
                b.heard.receive(dm, takes).push();
                work(&b.told.rx.wait(dm).numbers(dm), a.core, LANES as usize, ROWS, CHUNKS)
            }
            Role::Alone => {
                dm.reads(|r| r.tiles(b.positions.tx.reserve(r), |x, l| match l { 0 => r.tile(x, &t.p0, 0), 1 => r.tile(x, &t.p1, 0), 2 => r.tile(x, &t.p2, 0), _ => r.tile(x, &t.p3, 0) })).push();
                let p = b.positions.rx.wait(dm);
                let p = p.lines(dm);
                let positions = core::array::from_fn(|l| if (l as u32) < LANES { p.get(l as u32, 0).value() as u32 } else { 0 });
                b.dealt.tx.reserve(dm).lines(|_| line(&positions, LANES as usize, ROWS, CORES, CHUNKS)).push();
                work(&b.dealt.rx.wait(dm).numbers(dm), a.core, LANES as usize, ROWS, CHUNKS)
            }
        };
        b.work.tx.tell(dm, core::array::from_fn(|i| match work { Some(w) => if i < WORDS { w.words()[i] } else { 1 }, None => 0 }));
    });
    k.compute(|_| {});
    k.writer(|dm| {
        let work = b.work.rx.get(dm);
        b.out.tx.reserve(dm).lines(|_| core::array::from_fn::<_, 10, _>(|i| Element::new(work[i]))).push();
        let out = b.out.rx.wait(dm);
        dm.writes(|w| w.page(&out, &t.out, a.core));
    });
}
