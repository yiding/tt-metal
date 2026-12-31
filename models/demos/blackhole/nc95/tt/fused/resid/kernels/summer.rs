// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The core that adds the sums of all cores, computes the statistic of each row, and gives it back to all of them.
//!
//! It doesn't know how many rows a step has: the cores send 0 for the others, and don't use the statistic of these.
//! It starts when all sums are there, and adds them in the order of the cores, whatever the order in which they came: the result has the same bits in each run.
#![forbid(unsafe_code)]
use crate::safe::*;
mod statistic;
mod sums;
mod summer_parts;
use {statistic::{as_the_fpu, inverse_root}, summer_parts::{page, sum}, sums::*};

kernel! {
    summer
    // N: the cores. INV: 1 / the numbers of a row of the hidden, EPS: both the bits of a float. NORM: 0: 1 / rms of each of SUMS reads. 1: the mean and 1 / the standard deviation, from the sums of x and x^2
    constants { N, SUMS, INV, EPS, NORM }
    buffers {
        page:  Page  = 0, Live<Fp32>, Reader => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        // At the same address as the room for it at the others
        found: Found = 24, Fp32, Compute => Writer, push 1, pop 1, depth 1;
    }
    links { send: Statistics, sent by Writer: Found; }
    tensors { sums: Line<Fp32, PAGE> }
    args { added: Raised<ADDED>, to: Destinations<Statistics> }
}

fn summer(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| page(dm, &mut b, &t, &a));
    k.compute(|c| sum(c, &mut b));
    k.writer(|dm| {
        let found = b.found.rx.wait(dm);
        zone!("send");
        b.send.send(dm, &found, a.to);
    });
}
