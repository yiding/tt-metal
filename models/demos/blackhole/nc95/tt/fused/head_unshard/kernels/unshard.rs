// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's head_unshard in safe Rust, in place of unshard.cpp and with the same rows: the outputs of the head's matmuls, one for each chunk of columns, from the shards of the cores that have them to their columns of the logits.
//! Both data movement cores write half of each shard. The rows from ROWS on stay as they are.
#![forbid(unsafe_code)]
use crate::safe::*;

kernel! {
    unshard
    constants { ROWS, CHUNKS }
    buffers {}
    tensors { ys: [OwnShard<Part<Fp32, ROWS, 32>>; CHUNKS as usize], logits: Fp32 }
    args { shard: u32 }
    // The first page of each chunk
    shared { start: [u32; CHUNKS as usize] }
}

fn unshard(mut k: Kernel, _: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| copy(dm, &t, a, true));
    k.compute(|_| {});
    k.writer(|dm| copy(dm, &t, a, false));
}
fn copy<P: DataMovement>(dm: &mut Dm<P>, t: &Tensors, a: Args, second: bool) {
    let ys = t.ys.shards(dm, a.shard);
    dm.writes(|w| for n in 0..CHUNKS {
        let y = ys.get(n);
        let half = y.tiles().div_ceil(2);
        let start = a.start[n as usize] + cfg!(wrong) as u32;
        for i in if second { half..y.tiles() } else { 0..half } { w.rows(y.rows::<0, ROWS>(i), t.logits.rows::<0, ROWS>((start + y.page(i)) % t.logits.pages())) }
    });
}
