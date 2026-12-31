// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's fused residual program for a step (1 to 16 rows), in safe Rust: K tiles of the hidden on each core, and one more core that adds the squares of all (summer.rs).
//! With y and x the sums of their gathered parts, each of them + z * by if there is a z:
//!
//!     S'_s = S_s * keep_s + y * add_s         for the streams s, with WRITE
//!     S'   = x + a                            for the one stream, with FOLD
//!     x    = (part 0 + extra) + part 1        for the one stream, if its parts have a page for each row and the step has an `extra`
//!     m    = bf16(sum of S'_s * mix_s)        for each of READS reads; of S or x if there is no S'
//!     out  = bf16(m / sqrt(sum of m^2 over the hidden / its size + EPS) * weight)
//!
//! Rows that this step doesn't have are 0 in all outputs, whatever the inputs have there.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
mod sums;
mod norm;
mod step_parts;
#[path = "../../kernels/ar_pages.rs"]
mod ar_pages;
use {norm::{check_rows, live, live_columns, send, ALL, GROUPS, TOP}, step_parts::*, sums::*};

pub const TILES: u32 = K;

kernel! {
    step
    // NS: streams. SP, YP: gathered parts of the one stream and of y. LINES: how these parts come if not in tiles: 1: those of S with a page for each row, and `extra`, of which only part 0 is read, 2: those of y in ar_pages, 4: those of S in ar_pages. FOURS: groups of 4 rows, see norm.rs. SHARD: bit r: write read r twice. SIZE: of the hidden
    constants { K, NS, SP, YP, WRITE, FOLD, KEEP, Z, READS, FOURS, LINES, SHARD, SIZE }
    buffers {
        // All K tiles of the first place in Dst, then of the second
        x:      X      = 0, Live<Fp32>, Reader => Compute, push INPUTS * K, pop INPUTS * K, depth INPUTS * K, unpack_to Dst;
        weight: Weight = 1, Live<Fp32>, Reader => Compute, push READS * K, pop READS * K, depth READS * K, unpack_to Dst;
        // The sums of the squares, as in norm.rs
        part:   Part_  = 2, Fp32, Compute => Writer, push 1, pop 1, depth 1;
        line:   Line_  = 3, Line<Fp32, 32>, Writer => Writer, push 1, pop 1, depth 1;
        // Tile after tile of the hidden: its streams, its reads
        new:    New    = 4, Fp32, Compute => Writer, push 1, pop NEW_TILES, depth NEW_TILES;
        mix:    Mix    = 5, Bf16, Compute => Compute, push 1, pop READS * K, depth READS * K;
        out:    Out    = 6, Bf16, Compute => Writer, push 1, pop READS * K, depth READS * K;
        found:  Found  = 24, Fp32, Statistics => Compute, push 1, pop 1, depth 1, unpack_to Dst;
    }
    links { statistic: Statistics, received by Reader: Found; }
    tensors { s: Fp32, s_lines: Line<Fp32, SIZE>, s_pages: ar_pages::Parts, extra: Line<Fp32, SIZE>, y: Fp32, y_pages: ar_pages::Parts, a: Fp32, z: Fp32, weight: [Fp32; 2], sums: Line<Fp32, PAGE>, new: Fp32, out: [Bf16; 2], shard: [Bf16; 2] }
    // core: which one of the hidden's
    args { core: u32, added: Raise<ADDED>, keep: [f32; 3], add: [f32; 3], mix0: [f32; 3], mix1: [f32; 3], by: f32 }
    // rows: that this step has. with_extra: 0 or 1; if 0, nothing reads `extra`
    shared { rows: u32, with_extra: u32 }
}

fn step(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        inputs(dm, &mut b.x.tx, &mut b.weight.tx, &t, &a);
        zone!("wait for statistic");
        b.statistic.receive(dm).push();
    });
    k.compute(|c| residual!(c, b, a));
    k.writer(|dm| {
        let part = { zone!("wait for sums"); b.part.rx.wait(dm) };
        // Before the streams, which take longer: all cores wait for the last sum.
        { zone!("send"); send(dm, &part, b.line, &t.sums, a.core, READS, a.rows, a.added); }
        let mut out = None;
        let (slot, rx, new, core) = (&mut out, &mut b.out.rx, &mut b.new.rx, a.core);
        dm.scope(move |s| {
            let mut new = new.take(s);
            let first = core * K;
            // Under way while the reads are computed
            let new = (NEW > 0).then(|| { let block = new.next(s); s.start_writes(|w| w.pages(block, &t.new, |i| i % NS * WIDTH + first + i / NS)) });
            let out = { zone!("wait for output"); &*slot.insert(rx.wait(s)) };
            zone!("write");
            s.start_writes(|w| {
                macro_rules! read { ($r:literal) => { if $r < READS {
                    for i in 0..K { w.tile(out, i * READS + $r, &t.out.get($r), first + i); if SHARD >> $r & 1 == 1 { w.tile(out, i * READS + $r, &t.shard.get($r), first + i) } }
                } } }
                read!(0); read!(1);
            }).wait();
            if let Some(x) = new { drop(x.wait()) }
        });
    });
}

