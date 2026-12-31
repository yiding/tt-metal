// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! step.rs for a program that also has the linears of a read (linears/kernels/linear_go.rs): the shard is written first, and the core tells when it is there (go.rs). The streams and the output in DRAM come after it. All else is as in step.rs.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
mod sums;
mod norm;
mod step_parts;
mod go;
#[path = "../../kernels/ar_pages.rs"]
mod ar_pages;
use {norm::{check_rows, live, live_columns, send, ALL, GROUPS, TOP}, step_parts::*, sums::*, go::DONE};

pub const TILES: u32 = K;

kernel! {
    step_go
    // All as in step.rs
    constants { K, NS, SP, YP, WRITE, FOLD, KEEP, Z, READS, FOURS, LINES, SHARD, SIZE }
    buffers {
        x:      X      = 0, Live<Fp32>, Reader => Compute, push INPUTS * K, pop INPUTS * K, depth INPUTS * K, unpack_to Dst;
        weight: Weight = 1, Live<Fp32>, Reader => Compute, push READS * K, pop READS * K, depth READS * K, unpack_to Dst;
        part:   Part_  = 2, Fp32, Compute => Writer, push 1, pop 1, depth 1;
        line:   Line_  = 3, Line<Fp32, 32>, Writer => Writer, push 1, pop 1, depth 1;
        new:    New    = 4, Fp32, Compute => Writer, push 1, pop NEW_TILES, depth NEW_TILES;
        mix:    Mix    = 5, Bf16, Compute => Compute, push 1, pop READS * K, depth READS * K;
        out:    Out    = 6, Bf16, Compute => Writer, push 1, pop READS * K, depth READS * K;
        found:  Found  = 24, Fp32, Statistics => Compute, push 1, pop 1, depth 1, unpack_to Dst;
    }
    links { statistic: Statistics, received by Reader: Found; }
    tensors { s: Fp32, s_lines: Line<Fp32, SIZE>, s_pages: ar_pages::Parts, extra: Line<Fp32, SIZE>, y: Fp32, y_pages: ar_pages::Parts, a: Fp32, z: Fp32, weight: [Fp32; 2], sums: Line<Fp32, PAGE>, new: Fp32, out: [Bf16; 2], shard: [Bf16; 2] }
    args { core: u32, added: Raise<ADDED>, done: Raise<DONE>, keep: [f32; 3], add: [f32; 3], mix0: [f32; 3], mix1: [f32; 3], by: f32 }
    shared { rows: u32, with_extra: u32 }
}

fn step_go(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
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
        let out = { zone!("wait for output"); b.out.rx.wait(dm) };
        let first = a.core * K;
        dm.writes(|w| {
            macro_rules! shard { ($r:literal) => { if $r < READS && SHARD >> $r & 1 == 1 { for i in 0..K { w.tile(&out, i * READS + $r, &t.shard.get($r), first + i) } } } }
            shard!(0); shard!(1);
        });
        a.done.up(dm);
        let (out, new) = (&out, &mut b.new.rx);
        dm.scope(move |s| {
            let mut new = new.take(s);
            let new = (NEW > 0).then(|| { let block = new.next(s); s.start_writes(|w| w.pages(block, &t.new, |i| i % NS * WIDTH + first + i / NS)) });
            zone!("write");
            s.start_writes(|w| {
                macro_rules! read { ($r:literal) => { if $r < READS {
                    for i in 0..K { w.tile(out, i * READS + $r, &t.out.get($r), first + i) }
                } } }
                read!(0); read!(1);
            }).wait();
            if let Some(x) = new { drop(x.wait()) }
        });
    });
}

