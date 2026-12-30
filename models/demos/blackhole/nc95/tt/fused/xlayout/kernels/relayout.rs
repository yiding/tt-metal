// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! xlayout's relayout in safe Rust: the weights of all experts from interleaved tiles to the banked layout, in which each unit that the experts' kernels read is one piece in a bank. ../__init__.py says what a unit is.
//! The reader collects the tiles of a unit while the writer writes the one before.
#![forbid(unsafe_code)]
use crate::safe::*;
#[path = "../../kernels/expert_format.rs"]
mod expert_format;
use expert_format::*;

/// Rows of tiles of a unit, its tiles, and the units of an expert
const ROWS: u32 = KT / KS;
const UNIT: u32 = BW * ROWS;
const UNITS: u32 = NT / BW * KS;
const BANKS: u32 = 8;
type Weight = <Bits<WEIGHT_BITS> as ExpertFormat>::Format;
/// Units in L1: one that is read, one that waits and one that is written. So the reader has one under way at most when it wants room for the next: with two the writer would wait for them, and they for its room
const DEPTH: u32 = 3;

kernel! {
    relayout
    // KT, NT: tiles of an expert. BW: columns of a unit. KS: into how many parts the rows are cut. ORDER: 0 row by row, 1 column by column. WEIGHT_BITS: the experts' format, 4 (Bfp4) or 8 (Bfp8)
    constants { KT, NT, BW, KS, ORDER, WEIGHT_BITS }
    buffers { units: Units = 0, Weight, Reader => Writer, push UNIT, pop UNIT, depth DEPTH * UNIT; }
    tensors { weights: Weight, banked: Weight }
    args { first: u32, end: u32 }
}

fn relayout(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| dm.scope(|s| {
        let mut room = b.units.tx.blocks(s);
        let mut reads = Queue::<_, { DEPTH as usize - 2 }>::new();
        for unit in a.first..a.end {
            let (expert, column, part) = (unit / UNITS, unit % UNITS / KS, unit % UNITS % KS);
            let first = (expert * KT + part * ROWS) * NT + column * BW;
            let to = room.next(s);
            reads.add(s.start_reads(|r| r.pages(to, &t.weights, |i| first + if ORDER == 0 { i / BW * NT + i % BW } else { i % ROWS * NT + i / ROWS })))
        }
        reads.wait()
    }));
    k.writer(|dm| dm.scope(|s| {
        let (mut ready, mut written) = (b.units.rx.take(s), None);
        for unit in a.first..a.end {
            let (x, at) = (ready.next(s), unit ^ (cfg!(wrong) && unit < 2) as u32);
            let leaving = s.start_writes(|w| w.run(x, t.banked.shard(at % BANKS), (0, at / BANKS * UNIT)));
            if let Some(before) = written.replace(leaving) { drop(before.wait()) }
        }
    }));
}
