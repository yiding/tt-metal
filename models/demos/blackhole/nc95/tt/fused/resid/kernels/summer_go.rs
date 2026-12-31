// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! summer.rs for a program that also has the linears of a read: after its own work it waits until x is complete, and tells their cores (go.rs).
#![forbid(unsafe_code)]
use crate::safe::*;
mod statistic;
mod sums;
mod summer_parts;
mod go;
use {statistic::{as_the_fpu, inverse_root}, summer_parts::{page, sum}, sums::*, go::*};

kernel! {
    summer_go
    // N: the cores. INV: 1 / the numbers of a row of the hidden, EPS: both the bits of a float. NORM: 0: 1 / rms of each of SUMS reads. 1: the mean and 1 / the standard deviation, from the sums of x and x^2
    constants { N, SUMS, INV, EPS, NORM }
    buffers {
        page:  Page  = 0, Live<Fp32>, Reader => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        // At the same address as the room for it at the others
        found: Found = 24, Fp32, Compute => Writer, push 1, pop 1, depth 1;
        go:    GoLine = 25, Line<Fp32, 16>, Writer => Writer, push 1, pop 1, depth 1;
    }
    links { send: Statistics, sent by Writer: Found; go_link: Go, sent by Writer: GoLine; }
    tensors { sums: Line<Fp32, PAGE> }
    args { added: Raised<ADDED>, to: Destinations<Statistics>, done: Raised<DONE>, linears: Destinations<Go> }
}

fn summer_go(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| page(dm, &mut b, &t, &a));
    k.compute(|c| sum(c, &mut b));
    k.writer(|dm| {
        let found = b.found.rx.wait(dm);
        zone!("send");
        b.send.send(dm, &found, a.to);
        zone!("go");
        b.go.tx.reserve(dm).numbers(|_| Element::new(0.0)).push();
        let line = b.go.rx.wait(dm);
        a.done.wait(dm, 1);
        b.go_link.send(dm, &line, a.linears);
    });
}
