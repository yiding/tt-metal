// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The expert cache's copies in safe Rust, in place of slot_copy.cpp and with the same bytes: experts from their staging places to slots of the cached layers, and back for a check. An expert is one run of tiles in each bank of DRAM.
//!
//! What to copy comes from a list on the device, as in C++, so the program never changes. But safe Rust can't use an address from memory: instead of two addresses an item has the number of a tensor and of an expert in it, for source and target. The program has all tensors that there are.
#![forbid(unsafe_code)]
use crate::safe::*;

/// Chunks of a core in L1: one that is read, one that waits and one that is written. So the reader has one under way at most when it wants room for the next: with two the writer would wait for them, and they for its room
const CHUNKS: u32 = 3;
/// Of an item's words the lower half is the expert, the upper half the tensor: first the staging places, then the slots
const TENSOR: u32 = 16;

kernel! {
    slot_copy
    // STAGING, SLOTS: how many tensors. RUN: tiles of an expert in a bank. CHUNK: of them that are copied at once. WORDS: of a core's row of the list
    constants { STAGING, SLOTS, RUN, CHUNK, WORDS }
    buffers {
        list0:  List0  = 0, Line<U32, WORDS>, Reader => Reader, push 1, pop 1, depth 1;
        list1:  List1  = 1, Line<U32, WORDS>, Writer => Writer, push 1, pop 1, depth 1;
        chunks: Chunks = 2, Bfp4, Reader => Writer, push CHUNK, pop CHUNK, depth CHUNKS * CHUNK;
    }
    // list: a row for each core, first how many items it has, then a bank, a source and a target for each
    tensors { list: Line<U32, WORDS>, staging: [Bfp4; STAGING as usize], slots: [Bfp4; SLOTS as usize] }
    args { row: u32 }
}

fn slot_copy(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let list = dm.reads(|r| r.page(b.list0.tx.reserve(r), &t.list, a.row));
        let list = list.numbers(dm);
        dm.scope(|s| {
            let mut room = b.chunks.tx.blocks(s);
            let mut reads = Queue::<_, { CHUNKS as usize - 2 }>::new();
            each(&list, |bank, from, _| for i in 0..RUN / CHUNK {
                let (tensor, column) = (from >> TENSOR, (from & 0xffff) * RUN + i * CHUNK);
                let to = room.next(s);
                reads.add(if tensor < STAGING { s.start_reads(|r| r.runs(to, t.staging.get(tensor).shard(bank), 1, CHUNK, |_| (0, column))) }
                    else { s.start_reads(|r| r.runs(to, t.slots.get(tensor - STAGING).shard(bank), 1, CHUNK, |_| (0, column))) })
            });
            reads.wait()
        })
    });
    k.writer(|dm| {
        let list = dm.reads(|r| r.page(b.list1.tx.reserve(r), &t.list, a.row));
        let list = list.numbers(dm);
        dm.scope(|s| {
            let (mut ready, mut written) = (b.chunks.rx.take(s), None);
            each(&list, |bank, _, to| for i in 0..RUN / CHUNK {
                let (tensor, column) = (to >> TENSOR, (to & 0xffff ^ (cfg!(wrong) && a.row == 0 && to >> TENSOR >= STAGING) as u32) * RUN + i * CHUNK);
                let x = ready.next(s);
                let leaving = if tensor < STAGING { s.start_writes(|w| w.run(x, t.staging.get(tensor).shard(bank), (0, column))) }
                    else { s.start_writes(|w| w.run(x, t.slots.get(tensor - STAGING).shard(bank), (0, column))) };
                if let Some(before) = written.replace(leaving) { drop(before.wait()) }
            })
        })
    });
}
/// Each item of a core's row: `f(bank, source, target)`
#[inline(always)]
fn each(list: &Numbers<'_, U32, WORDS>, mut f: impl FnMut(u32, u32, u32)) {
    for i in 0..list.get(0).value() { f(list.get(1 + 3 * i).value(), list.get(2 + 3 * i).value(), list.get(3 + 3 * i).value()) }
}
