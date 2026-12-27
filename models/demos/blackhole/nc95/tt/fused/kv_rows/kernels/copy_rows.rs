// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! kv_rows in safe Rust, in place of copy_rows.cpp and with the same bytes: rows of the attention's caches, packed keys and values and the index keys, between the caches and a staging place, 32 rows at a time.
//! The reader reads such a group while the writer writes the one before.
#![forbid(unsafe_code)]
use crate::safe::*;

const JOBS: usize = 40;
/// Rows of a group, and the tiles of its index keys
const ROWS: u32 = 32;
const KEYS: u32 = 4;
/// Groups in L1: one that is read, one that waits and one that is written. So the reader has one under way at most when it wants room for the next: with two the writer would wait for them, and they for its room
const GROUPS: u32 = 3;
/// In a job's first word: the source in the lower half, the target in the upper one
const TARGET: u32 = 16;

kernel! {
    copy_rows
    // WIDTH: numbers of a packed row. PAIRS: how many caches there can be
    constants { WIDTH, PAIRS }
    buffers {
        rows: Packed = 0, Line<Bf16, WIDTH>, Reader => Writer, push ROWS, pop ROWS, depth GROUPS * ROWS;
        keys: Keys   = 1, Bf16, Reader => Writer, push KEYS, pop KEYS, depth GROUPS * KEYS;
    }
    tensors { packed: [Line<Bf16, WIDTH>; PAIRS as usize], keys: [Bf16; PAIRS as usize] }
    args { core: u32 }
    // jobs: source and target, the first group of each, how many groups
    shared { cores: u32, count: u32, jobs: [[u32; 4]; JOBS] }
}

fn copy_rows(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        let (mut rows, mut keys) = (b.rows.tx.blocks(s), b.keys.tx.blocks(s));
        let mut reads = Queue::<_, { GROUPS as usize - 2 }>::new();
        each(&a, |job, i| {
            let (from, group) = (job[0] & 0xffff, job[1] + i);
            let to = (rows.next(s), keys.next(s));
            reads.add(s.start_reads(|r| (r.pages(to.0, &t.packed.get(from), |i| group * ROWS + i), r.pages(to.1, &t.keys.get(from), |i| group * KEYS + i))))
        });
        reads.wait()
    }));
    k.writer(|dm| dm.scope(|s| {
        let (mut rows, mut keys, mut written) = (b.rows.rx.take(s), b.keys.rx.take(s), None);
        each(&a, |job, i| {
            let (to, group) = (job[0] >> TARGET, job[2] + (i ^ (cfg!(wrong) && a.core == 0) as u32));
            let x = (rows.next(s), keys.next(s));
            let leaving = s.start_writes(|w| (w.pages(x.0, &t.packed.get(to), |i| group * ROWS + i), w.pages(x.1, &t.keys.get(to), |i| group * KEYS + i)));
            if let Some(before) = written.replace(leaving) { drop(before.wait()) }
        })
    }));
}
/// The groups of this core, `cores` apart in all groups of all jobs one after the other: `f(job, group)`
#[inline(always)]
fn each(a: &Args, mut f: impl FnMut(&[u32; 4], u32)) {
    let (mut next, mut first) = (a.core, 0);
    for job in &a.jobs[..a.count as usize] {
        while next < first + job[3] { f(job, next - first); next += a.cores }
        first += job[3]
    }
}
