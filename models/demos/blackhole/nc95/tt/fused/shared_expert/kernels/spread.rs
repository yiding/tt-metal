// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The middle result of shared_expert.rs to one rectangle of its cores: this core waits until all tiles are in its shard, copies them to the buffer of the link, and sends them with one multicast.
//! There is one such core for each rectangle, placed so that their multicasts don't meet, which on Blackhole could block the NoC (NOC_CMD_PATH_RESERVE).
#![forbid(unsafe_code)]
use crate::safe::*;
mod middle;
use middle::*;

kernel! {
    spread
    constants {}
    buffers { mid: Mid = 4, Bf16, Reader => Writer, push H, pop H, depth H; }
    links { all: Middle, sent by Writer: Mid; }
    tensors { mid: Bf16 }
    args { shard: u32, done: Raised<DONE>, to: Destinations<Middle> }
}

fn spread(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let to = b.mid.tx.reserve(dm);
        { zone!("wait for tiles"); a.done.wait(dm, 1); }
        zone!("read tiles");
        dm.reads(|r| r.runs(to, t.mid.shard(a.shard), 1, H, |_| (0, 0))).push();
    });
    k.writer(|dm| {
        let all = b.mid.rx.wait(dm);
        zone!("spread");
        b.all.send(dm, &all, a.to);
    });
}
