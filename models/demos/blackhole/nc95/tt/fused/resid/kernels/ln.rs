// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's fused LayerNorm in safe Rust: `bf16(((x - mean) * rsqrt(var + eps)) * w + b)` for 1 to 16 rows and K tiles of the hidden on each core.
//! The mean and the variance need the sums over all cores, which one more core adds (summer.rs).
//!
//! Rows that this step doesn't have are 0 in the output, whatever the inputs have there.
#![forbid(unsafe_code)]
use crate::safe::*;
mod sums;
mod norm;
use {norm::*, sums::*};
use sfpu::*;

pub const TILES: u32 = K;
kernel! {
    ln
    // FOURS: groups of 4 rows, see norm.rs. SHARD: write the output twice
    constants { K, FOURS, SHARD }
    buffers {
        x:     X     = 0, Live<Bf16>, Reader => Compute, push K, pop K, depth K;
        // The weight, then the bias
        w:     W     = 1, Live<Fp32>, Reader => Compute, push 2 * K, pop 2 * K, depth 2 * K, unpack_to Dst;
        // The sums of x in rows 0 to 15 of the first column, those of x^2 in rows 16 to 31
        part:  Part_ = 2, Fp32, Compute => Writer, push 1, pop 1, depth 1;
        line:  Line_ = 3, Line<Fp32, 32>, Writer => Writer, push 1, pop 1, depth 1;
        out:   Out   = 4, Bf16, Compute => Writer, push K, pop K, depth K;
        found: Found = 24, Fp32, Statistics => Compute, push 1, pop 1, depth 1, unpack_to Dst;
    }
    links { statistic: Statistics, received by Reader: Found; }
    tensors { x: Bf16, w: Fp32, b: Fp32, sums: Line<Fp32, PAGE>, out: Bf16, shard: Bf16 }
    // core: which one of the hidden's
    args { core: u32, added: Raise<ADDED> }
    // Rows that this step has
    shared { rows: u32 }
}

fn ln(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let first = a.core * K;
    k.reader(|dm| {
        check_rows(a.rows);
        let (x, w) = (b.x.tx.reserve(dm), b.w.tx.reserve(dm));
        dm.scope(|s| {
            let x = s.start_reads(|r| r.tiles(x, |tile, i| r.some_rows(tile, 0, t.x.rows::<0, 16>(first + i))));
            let w = s.start_reads(|r| r.tiles(w, |tile, i| if i < K { r.some_rows(tile, 0, t.w.rows::<0, 16>(first + i)) } else { r.some_rows(tile, 0, t.b.rows::<0, 16>(first + i - K)) }));
            zone!("inputs");
            x.wait().push();
            w.wait().push();
        });
        zone!("wait for statistic");
        b.statistic.receive(dm).push();
    });
    k.compute(|c| {
        let x = { zone!("wait for x"); b.x.rx.wait(c) };
        { zone!("sums"); sums(c, &x, &mut b.part.tx); }
        let w = b.w.rx.wait(c);
        let found = { zone!("wait for statistic"); b.found.rx.wait(c) };
        zone!("normalize");
        let block = b.out.tx.reserve(c);
        c.dst.fill(c.pack.to(block), |[y, s, w_, b_], i| {
            let y = c.unpack.copy().tile(y, &x, i);
            let s = c.unpack.copy_column().tile(s, &found, 0);
            let (w_, b_) = { let mut copy = c.unpack.copy(); (copy.tile(w_, &w, i), copy.tile(b_, &w, K + i)) };
            let [y, _, _, _] = live_columns!(c, [y, s, w_, b_], a.rows, LAST, |v| {
                macro_rules! rows { ($($r:literal $r16:literal)*) => { $(if $r < TOP {
                    let y = mul(sub(v.load::<vFloat, 0, $r>(), v.load::<vFloat, 1, $r>()), v.load::<vFloat, 1, $r16>());
                    let y = add(mul(y, v.load::<vFloat, 2, $r>()), v.load::<vFloat, 3, $r>());
                    v.store::<0, $r>(live::<$r, LAST>(bf16(y)));
                })* } }
                rows!(0 16 4 20 8 24 12 28);
                no_other_rows(v);
            });
            y.into()
        }).push();
    });
    k.writer(|dm| {
        let part = { zone!("wait for sums"); b.part.rx.wait(dm) };
        { zone!("send"); send(dm, &part, b.line, &t.sums, a.core, 2, a.rows, a.added); }
        let out = { zone!("wait for output"); b.out.rx.wait(dm) };
        zone!("write");
        dm.writes(|w| { w.pages(&out, &t.out, |i| first + i); if SHARD == 1 { w.pages(&out, &t.shard, |i| first + i); } });
    });
}
