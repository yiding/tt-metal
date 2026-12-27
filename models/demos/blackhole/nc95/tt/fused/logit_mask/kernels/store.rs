// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Puts a set of permitted tokens from `new`, where the host writes it, to its place among all sets of tt/grammar.py. The host does that between two steps, before it writes the rows' index.
#![forbid(unsafe_code)]
use crate::safe::*;

kernel! {
    store
    // PAGES: of a set
    constants { PAGES }
    buffers { pages: Pages = 0, Line<U32, 512>, Reader => Writer, push PAGES, pop PAGES, depth PAGES; }
    tensors { new: Line<U32, 512>, sets: Line<U32, 512> }
    args {}
    shared { set: u32 }
}

fn store(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.reads(|r| r.tiles(b.pages.tx.reserve(r), |x, i| r.tile(x, &t.new, i))).push());
    k.compute(|_| {});
    k.writer(|dm| {
        assert!(a.set < t.sets.pages() / PAGES);
        let x = b.pages.rx.wait(dm);
        dm.writes(|w| for i in 0..PAGES { w.tile(&x, i, &t.sets, a.set * PAGES + i) })
    });
}
