// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The expert cache's copies in safe Rust: experts from their staging places to slots of the cached layers, and back for a check. An expert is one run of tiles in each bank of DRAM.
//!
//! What to copy comes from a list on the device, so the program never changes. Safe Rust can't use an address from memory: an item has the number of a tensor and of an expert in it, for source and target. The program has all tensors that there are.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/expert_format.rs"]
mod expert_format;
use expert_format::*;

/// Chunks of a data movement core in L1: one that is read, one that is written, and room for the next
const CHUNKS: u32 = 3;
/// Of an item's words the lower half is the expert, the upper half the tensor: first the staging places, then the slots
const TENSOR: u32 = 16;
type Weight = <Bits<WEIGHT_BITS> as ExpertFormat>::Format;

kernel! {
    slot_copy
    // STAGING, SLOTS: how many tensors. RUN: tiles of an expert in a bank. CHUNK: of them that are copied at once. WORDS: of a core's row of the list. WEIGHT_BITS: the experts' format, 4 (Bfp4) or 8 (Bfp8)
    constants { STAGING, SLOTS, RUN, CHUNK, WORDS, WEIGHT_BITS }
    buffers {
        list0:   List0   = 0, Line<U32, WORDS>, Reader => Reader, push 1, pop 1, depth 1;
        list1:   List1   = 1, Line<U32, WORDS>, Writer => Writer, push 1, pop 1, depth 1;
        chunks0: Chunks0 = 2, Weight, Reader => Reader, push CHUNK, pop CHUNK, depth CHUNKS * CHUNK;
        chunks1: Chunks1 = 3, Weight, Writer => Writer, push CHUNK, pop CHUNK, depth CHUNKS * CHUNK;
    }
    // list: a row for each core, first how many items it has, then a bank, a source and a target for each
    tensors { list: Line<U32, WORDS>, staging: [Weight; STAGING as usize], slots: [Weight; SLOTS as usize] }
    args { row: u32 }
}

fn slot_copy(mut k: Kernel, b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| copy(dm, 0, b.list0, b.chunks0, &t, &a));
    k.writer(|dm| copy(dm, 1, b.list1, b.chunks1, &t, &a));
}

/// Every second chunk of the core's items, from chunk `half` on. The next one is read while the last one is written.
#[inline(always)]
fn copy<P: DataMovement, L, C>(dm: &mut Dm<P>, half: u32, mut list: Ends<L>, mut chunks: Ends<C>, t: &Tensors, a: &Args)
where L: Buffer<Format = Line<U32, WORDS>, From = P, To = P>, C: Buffer<Format = Weight, From = P, To = P> {
    let list = dm.reads(|r| r.page(list.tx.reserve(r), &t.list, a.row));
    let list = list.numbers(dm);
    dm.scope(|s| {
        let (mut room, mut ready, mut reading, mut written) = (chunks.tx.blocks(s), chunks.rx.take(s), None, None);
        // The place of a chunk: what the tensor's list is, its number there, and the first tile in the bank
        let place = |at: u32, i: u32| (at >> TENSOR, (at & 0xffff) * RUN + i * CHUNK);
        for i in 0..=list.get(0).value() * (RUN / CHUNK / 2) {
            // One round more than there are chunks: the last one is only written
            let item = i / (RUN / CHUNK / 2);
            let next = (item < list.get(0).value()).then(|| {
                let (n, i) = (1 + 3 * item, i % (RUN / CHUNK / 2) * 2 + half);
                let (bank, (tensor, tile), to) = (list.get(n).value(), place(list.get(n + 1).value(), i), room.next(s));
                let read = if tensor < STAGING { s.start_reads(|r| r.runs(to, t.staging.get(tensor).shard(bank), 1, CHUNK, |_| (0, tile))) }
                    else { s.start_reads(|r| r.runs(to, t.slots.get(tensor - STAGING).shard(bank), 1, CHUNK, |_| (0, tile))) };
                let at = list.get(n + 2).value();
                let wrong = cfg!(wrong) && a.row == 0 && at >> TENSOR >= STAGING;
                (read, bank, place(at, if wrong { i ^ 2 } else { i }))
            });
            let Some((read, bank, (tensor, tile))) = core::mem::replace(&mut reading, next) else { continue };
            read.wait().push();
            let x = ready.next(s);
            let leaving = if tensor < STAGING { s.start_writes(|w| w.run(x, t.staging.get(tensor).shard(bank), (0, tile))) }
                else { s.start_writes(|w| w.run(x, t.slots.get(tensor - STAGING).shard(bank), (0, tile))) };
            if let Some(before) = written.replace(leaving) { drop(before.wait()) }
        }
    })
}
