// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's dispatch in safe Rust, step 1 of 3 (NC95_MOE_GROUPED_RUST; in place of dispatch_count.cpp). Core i has chunk i of the rows. It says for each slot which of the card's experts it
//! has, counts the pairs (token, slot) of each expert, and sorts them by expert, in the order of the tokens. Rows from `real` on count nothing. Cores without a chunk do nothing.
//!
//! The number of rows and what follows from it are arguments. What depends on the size when this is compiled is only how many pages the ids have, as the library wants it.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::{array::from_fn, cell::Cell};
mod pages;
use pages::*;

kernel! {
    moe_count
    // LOCAL: the card's experts, a multiple of 16
    constants { LOCAL }
    buffers {
        ids:    Ids    = 0, U16, Reader => Reader, push 1, pop 1, depth 3;
        owner:  Owner  = 1, Line<U16, { EXPERTS }>, Reader => Reader, push 1, pop 1, depth 1;
        slots:  Slots  = 2, Line<U16, { SLOTS_PAGE }>, Reader => Reader, push 1, pop 1, depth 3;
        hist:   Hist   = 3, Line<U32, { LOCAL + 16 }>, Reader => Reader, push 1, pop 1, depth 1;
        list:   List   = 4, Line<U16, { LIST }>, Reader => Reader, push 1, pop 1, depth 1;
    }
    // owner: not 0 for the card's experts, which are numbered in this order. hist: (start in the list, pairs) for each expert, then all pairs of the chunk.
    tensors { ids: U16, owner: Line<U16, { EXPERTS }>, slots: Line<U16, { SLOTS_PAGE }>, hist: Line<U32, { LOCAL + 16 }>, lists: Line<U16, { LIST }> }
    // chunk: rows of a chunk. real: rows that count, of all.
    args { core: u32, chunks: u32, chunk: u32, rows: u32, real: u32 }
}

fn moe_count(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        // A tensor of another call's size would be a wrong program of the host, and not noticed otherwise.
        assert!(t.ids.pages() == a.rows / 32 && t.slots.pages() >= a.rows / 32 && t.hist.pages() >= a.chunks && t.lists.pages() >= a.chunks);
        if a.core >= a.chunks { return }
        let first = a.core * a.chunk;
        assert!(a.chunk % 32 == 0 && a.rows % 32 == 0 && first < a.rows);
        let tiles = Ord::min(a.chunk, a.rows - first) / 32;
        assert!(tiles <= CHUNK_TILES as u32);
        let mut room = b.ids.tx.room::<CHUNK_TILES>(s);
        // Tiles without a row that counts aren't read.
        let (owner, ids) = s.reads(|r| (r.page(b.owner.tx.reserve(r), &t.owner, 0),
            from_fn::<_, CHUNK_TILES, _>(|i| (i as u32 * 32 + first < a.real && (i as u32) < tiles).then(|| r.page(room.block(), &t.ids, first / 32 + i as u32)))));
        let here = {
            let (owner, mut n) = (owner.numbers(s), 0);
            from_fn::<u16, { EXPERTS as usize }, _>(|e| if owner.get(e as u32).value() != 0 && n < LOCAL { n += 1; n as u16 - 1 } else { NOT_HERE as u16 })
        };
        for x in ids { if let Some(x) = x { x.push() } }

        let planted = Cell::new(false);
        let counts = [const { Cell::new(0u16) }; LOCAL as usize];
        let mut room = b.slots.tx.room::<CHUNK_TILES>(s);
        let slots: [_; CHUNK_TILES] = from_fn(|i| {
            let row0 = first + i as u32 * 32;
            if i as u32 >= tiles { return None }
            let live = a.real.saturating_sub(row0);
            if live == 0 { return Some(room.block().numbers(|_| Element::new(NOT_HERE))) }
            let ids = b.ids.rx.wait(s);
            let ids = ids.view(s, 0);
            Some(room.block().numbers(#[inline(always)] |i| {
                let row = i / SLOTS;
                if row >= live { return Element::new(NOT_HERE) }
                let id = ids.get(row, i - row * SLOTS).value();
                let mut e = if id < EXPERTS { here[id as usize] } else { NOT_HERE as u16 };
                if e == NOT_HERE as u16 { return Element::new(NOT_HERE) }
                // TT_METAL_RUST_FLAGS=--wrong gives the first pair of all to the next expert, for the check.
                if cfg!(wrong) && a.core == 0 && !planted.replace(true) { e = if e as u32 + 1 < LOCAL { e + 1 } else { 0 } }
                counts[e as usize].set(counts[e as usize].get() + 1);
                Element::new(e as u32)
            }))
        });

        // Where the next token of each expert goes.
        let (mut to, mut all) = ([0u16; LOCAL as usize], 0);
        for (to, n) in to.iter_mut().zip(&counts) { *to = all; all += n.get() }
        b.hist.tx.reserve(s).numbers(|e| if e < LOCAL { pair(to[e as usize] as u32, counts[e as usize].get() as u32) } else { Element::new(if e == LOCAL { all as u32 } else { 0 }) }).push();
        // Rows of the chunk, up to 96
        let mut list = [0u8; LIST as usize];
        for (i, x) in slots.iter().enumerate() {
            let Some(x) = x else { break };
            let (x, live) = (x.numbers(s), Ord::min(a.real.saturating_sub(first + i as u32 * 32), 32));
            for row in 0..live {
                for slot in 0..SLOTS {
                    let e = x.get(row * SLOTS + slot).value();
                    if e != NOT_HERE { let at = &mut to[e as usize]; list[*at as usize] = (i as u32 * 32 + row) as u8; *at += 1 }
                }
            }
        }
        b.list.tx.reserve(s).numbers(|i| Element::new(if i < all as u32 { first + list[i as usize] as u32 } else { 0 })).push();

        for x in slots { if let Some(x) = x { x.push() } }
        let mut slots = b.slots.rx.take(s);
        let (hist, list) = (b.hist.rx.wait(s), b.list.rx.wait(s));
        let mut page = first / 32;
        let slots: [_; CHUNK_TILES] = from_fn(|i| ((i as u32) < tiles).then(|| slots.next(s)));
        s.writes(|w| {
            w.page(&hist, &t.hist, a.core);
            w.page(&list, &t.lists, a.core);
            slots.map(|x| x.map(|x| { page += 1; w.page(x, &t.slots, page - 1) }))
        });
    }));
}
