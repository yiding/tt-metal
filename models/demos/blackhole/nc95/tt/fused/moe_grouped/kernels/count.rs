// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! moe_grouped's dispatch in safe Rust, step 1 of 3. Core i has chunk i of the rows. It counts the pairs (token, slot) of each
//! expert and sorts them by expert, in the order of the tokens. Rows from `real` on count nothing. Cores without a chunk do nothing.
//!
//! The number of rows and what follows from it are arguments: nothing that is compiled depends on the size.
//!
//! CACHE: only pairs whose expert is in the cache count, by its table's row for the layer, and only from row `front` on. Behind this program a pair that
//! doesn't count is as if the token didn't have it; the host computes it (combine.rs).
//!
//! Each id is read once: this takes most of the time. All tables are on the core's stack, which has less than 5 KB.
#![forbid(unsafe_code)]
use crate::safe::*;
use core::{array::from_fn, cell::Cell};
mod pages;
use pages::*;

kernel! {
    moe_count
    // BYTES: of an id. CACHE: 1 with a table
    constants { BYTES, CACHE }
    buffers {
        ids:    Ids    = 0, <Width<BYTES> as Id>::Format, Reader => Reader, push 1, pop 1, depth 3;
        hist:   Hist   = 2, Line<U32, { EXPERTS }>, Reader => Reader, push 1, pop 1, depth 1;
        list:   List   = 3, Line<U16, { LIST }>, Reader => Reader, push 1, pop 1, depth 1;
        table:  Table  = 4, Line<U16, { EXPERTS }>, Reader => Reader, push 1, pop 1, depth 1;
    }
    // hist: (start in the list, pairs) for each expert
    tensors { ids: <Width<BYTES> as Id>::Format, hist: Line<U32, { EXPERTS }>, lists: Line<U16, { LIST }>, table: Line<U16, { EXPERTS }> }
    // chunk: rows of a chunk. real: the row behind the last that counts, of all. Only for CACHE, front: the first that counts; entry: the row of the table
    args { core: u32 }
    shared { chunks: u32, chunk: u32, rows: u32, real: u32, front: u32, entry: u32 }
}

/// The model's router gives ids of 32 bits. Those of 16 are for a caller that has them so.
pub struct Width<const BYTES: u32>;
pub trait Id { type Format: Format; }
impl Id for Width<2> { type Format = U16; }
impl Id for Width<4> { type Format = U32; }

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
        let ids = s.reads(|r| from_fn::<_, CHUNK_TILES, _>(|i| (i as u32 * 32 + first < a.real && (i as u32) < tiles).then(|| r.page(room.block(), &t.ids, first / 32 + i as u32))));
        for x in ids { if let Some(x) = x { x.push() } }
        let table = (CACHE == 1).then(|| { s.reads(|r| r.page(b.table.tx.reserve(r), &t.table, a.entry)).push(); b.table.rx.wait(s) });
        let table = table.as_ref().map(|x| x.numbers(s));
        let counted = |row: u32, e: u32| match &table { Some(table) => first + row >= a.front && table.get(e).value() != AWAY, None => true };

        // The experts of the pairs, row after row: 8 bits of each number, and the ninth
        let (mut experts, mut high) = ([0u8; LIST as usize], [0u32; LIST as usize / 32]);
        let mut counts = [0u16; EXPERTS as usize];
        let rows = Ord::min(a.real.saturating_sub(first), tiles * 32) as usize;
        for (tile, experts) in experts[..rows * SLOTS as usize].chunks_mut(32 * SLOTS as usize).enumerate() {
            let ids = b.ids.rx.wait(s);
            let ids = ids.view(s, 0);
            for (row, experts) in experts.chunks_mut(SLOTS as usize).enumerate() {
                for (slot, expert) in experts.iter_mut().enumerate() {
                    // An id that is no expert's is a panic, here at `counts`.
                    let mut e = ids.get(row as u32, slot as u32).value();
                    // TT_METAL_RUST_FLAGS=--wrong gives the first pair of all to the next expert, for the check.
                    if cfg!(wrong) && first == 0 && tile == 0 && row == 0 && slot == 0 { e = (e + 1) % EXPERTS }
                    if counted((tile * 32 + row) as u32, e) { counts[e as usize] += 1 }
                    *expert = e as u8;
                    if e > 0xff { let i = (tile * 32 + row) * SLOTS as usize + slot; high[i / 32] |= 1 << i % 32 }
                }
            }
        }

        // Then `counts` is where the next pair of each expert goes.
        let mut starts = 0;
        {
            let before = Cell::new(0);
            b.hist.tx.reserve(s).numbers(|e| {
                let (start, n) = (before.get(), counts[e as usize] as u32);
                before.set(start + n);
                pair(start, n)
            }).push();
        }
        for n in &mut counts { let start = starts; starts += *n; *n = start }
        let mut list = [0u16; LIST as usize];
        for (row, experts) in experts[..rows * SLOTS as usize].chunks(SLOTS as usize).enumerate() {
            for (slot, e) in experts.iter().enumerate() {
                let i = row * SLOTS as usize + slot;
                let e = (high[i / 32] >> i % 32 & 1) << 8 | *e as u32;
                if !counted(row as u32, e) { continue }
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
