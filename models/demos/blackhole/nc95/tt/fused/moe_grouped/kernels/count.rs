// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's dispatch in safe Rust, step 1 of 3. Core i has chunk i of the rows. It counts the pairs (token, slot) of each of the card's
//! experts and sorts them by expert, in the order of the tokens. Rows from `real` on count nothing. Cores without a chunk do nothing.
//!
//! The number of rows and what follows from it are arguments: nothing that is compiled depends on the size.
//!
//! Each id is looked up once: this takes most of the time. All tables are on the core's stack, which has less than 5 KB.
//!
//! With LOCAL = EXPERTS the card has a part of every expert, and an expert's number is its id.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::{array::from_fn, cell::Cell};
mod pages;
use pages::*;

kernel! {
    moe_count
    // LOCAL: the card's experts, a multiple of 16. BYTES: of an id
    constants { LOCAL, BYTES }
    buffers {
        ids:    Ids    = 0, <Width<BYTES> as Id>::Format, Reader => Reader, push 1, pop 1, depth 3;
        owner:  Owner  = 1, Line<U16, { EXPERTS }>, Reader => Reader, push 1, pop 1, depth 1;
        hist:   Hist   = 2, Line<U32, { LOCAL + 16 }>, Reader => Reader, push 1, pop 1, depth 1;
        list:   List   = 3, Line<U16, { LIST }>, Reader => Reader, push 1, pop 1, depth 1;
    }
    // owner: not 0 for the card's experts, which are numbered in this order. hist: (start in the list, pairs) for each expert, then all pairs of the chunk.
    tensors { ids: <Width<BYTES> as Id>::Format, owner: Line<U16, { EXPERTS }>, hist: Line<U32, { LOCAL + 16 }>, lists: Line<U16, { LIST }> }
    // chunk: rows of a chunk. real: rows that count, of all.
    args { core: u32 }
    shared { chunks: u32, chunk: u32, rows: u32, real: u32 }
}

/// The model's router gives ids of 32 bits. Those of 16 are for a caller that has them so.
pub struct Width<const BYTES: u32>;
pub trait Id { type Format: Format; }
impl Id for Width<2> { type Format = U16; }
impl Id for Width<4> { type Format = U32; }

const ALL: bool = LOCAL == EXPERTS;

fn moe_count(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        // A tensor of another call's size would be a wrong program of the host, and not noticed otherwise.
        assert!(t.ids.pages() == a.rows / 32 && t.hist.pages() == a.chunks && t.lists.pages() == a.chunks);
        if a.core >= a.chunks { return }
        let first = a.core * a.chunk;
        assert!(a.chunk % 32 == 0 && a.rows % 32 == 0 && first < a.rows);
        let tiles = Ord::min(a.chunk, a.rows - first) / 32;
        assert!(tiles <= CHUNK_TILES as u32);
        let mut room = b.ids.tx.room::<CHUNK_TILES>(s);
        // Tiles without a row that counts aren't read.
        let (owner, ids) = s.reads(|r| (r.page(b.owner.tx.reserve(r), &t.owner, 0),
            from_fn::<_, CHUNK_TILES, _>(|i| (i as u32 * 32 + first < a.real && (i as u32) < tiles).then(|| r.page(room.block(), &t.ids, first / 32 + i as u32)))));
        let (mut here, mut number) = ([0u32; EXPERTS as usize / 32], [0u8; if ALL { 0 } else { EXPERTS as usize }]);
        {
            let (owner, mut n) = (owner.numbers(s), 0);
            for (word, here) in here.iter_mut().enumerate() {
                for bit in 0..32 {
                    if owner.get((word * 32 + bit) as u32).value() != 0 && n < LOCAL { *here |= 1 << bit; if !ALL { number[word * 32 + bit] = n as u8 } n += 1 }
                }
            }
            assert!(!ALL || n == LOCAL);
        }
        for x in ids { if let Some(x) = x { x.push() } }

        // For each row which slots are here, and the experts of these pairs, one after the other
        let (mut slots, mut experts, mut all) = ([0u16; CHUNK], [0u8; LIST as usize], 0);
        // The ninth bit of the experts' numbers
        let mut high = [0u32; if ALL { LIST as usize / 32 } else { 0 }];
        let mut counts = [0u16; LOCAL as usize];
        let rows = Ord::min(a.real.saturating_sub(first), tiles * 32);
        for (tile, slots) in slots[..rows as usize].chunks_mut(32).enumerate() {
            let ids = b.ids.rx.wait(s);
            let ids = ids.view(s, 0);
            for (row, slots) in slots.iter_mut().enumerate() {
                for slot in 0..SLOTS {
                    let id = ids.get(row as u32, slot).value();
                    if id >= EXPERTS || here[id as usize / 32] >> id % 32 & 1 == 0 { continue }
                    let mut e = if ALL { id } else { number[id as usize] as u32 };
                    // TT_METAL_RUST_FLAGS=--wrong gives the first pair of all to the next expert, for the check.
                    if cfg!(wrong) && first == 0 && tile == 0 && all == 0 { e = if e + 1 < LOCAL { e + 1 } else { 0 } }
                    counts[e as usize] += 1;
                    experts[all] = e as u8;
                    if ALL && e > 0xff { high[all / 32] |= 1 << all % 32 }
                    all += 1;
                    *slots |= 1 << slot;
                }
            }
        }

        // Then `counts` is where the next pair of each expert goes.
        let mut starts = 0;
        {
            let before = Cell::new(0);
            b.hist.tx.reserve(s).numbers(|e| if e < LOCAL {
                let (start, n) = (before.get(), counts[e as usize] as u32);
                before.set(start + n);
                pair(start, n)
            } else { Element::new(if e == LOCAL { all as u32 } else { 0 }) }).push();
        }
        for n in &mut counts { let start = starts; starts += *n; *n = start }
        let (mut list, mut experts) = ([0u16; LIST as usize], experts.iter().enumerate());
        for (row, slots) in slots.iter().enumerate() {
            for slot in Set::from_bits(*slots as u32).iter() {
                let Some((i, e)) = experts.next() else { break };
                let e = if ALL { (high[i / 32] >> i % 32 & 1) << 8 | *e as u32 } else { *e as u32 };
                let at = &mut counts[e as usize];
                list[*at as usize] = (row as u16) << 4 | slot as u16;
                *at += 1;
            }
        }
        b.list.tx.reserve(s).numbers(|i| Element::new(list[i as usize] as u32)).push();
        let (hist, list) = (b.hist.rx.wait(s), b.list.rx.wait(s));
        s.writes(|w| { w.page(&hist, &t.hist, a.core); w.page(&list, &t.lists, a.core) });
    }));
}
