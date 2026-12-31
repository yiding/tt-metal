// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! linear.rs in one program with the residual that makes its x (resid/kernels/step_go.rs): the reader fills the buffer of the weights while the residual computes, and x is read when the summer says that it is complete (resid/kernels/go.rs).
//! The order of the blocks is that of linear.rs, and so are the bits, whatever comes first.
#![forbid(unsafe_code)]
use crate::safe::*;
mod linear_parts;
#[path = "../../resid/kernels/go.rs"]
mod go;
use {go::Go, linear_parts::{Output, *}};

kernel! {
    linear_go
    // All as in linear.rs
    constants { ROWS, GROUP, COLUMNS, WIDTH, WEIGHT_BITS, OUT_BITS, AHEAD, HOLD, WHOLE, SPREAD, OUTS, FIDELITY }
    buffers {
        x:       X    = 0,  Live<Bf16>, Writer => Compute, push ROWS, pop ROWS, depth if WHOLE == 1 { HOLD * ROWS } else { 4 * ROWS };
        weights: W    = 1,  Weight, Reader  => Compute, push PIECE, pop PIECE, depth HOLD * ROWS * COLUMNS;
        sums:    Sum  = 2,  Fp32,   Compute => Compute, push COLUMNS, pop COLUMNS, depth COLUMNS, unpack_to Dst;
        out:     Out  = 16, Output, Compute => Writer,  push WIDTH, pop WIDTH, depth COLUMNS;
        zeros:   Zero = 17, Output, Writer  => Writer,  push 1, pop 1, depth 1;
        go:      Line_ = 25, Line<Fp32, 16>, Go => Writer, push 1, pop 1, depth 1;
    }
    links { complete: Go, received by Writer: Line_; }
    tensors { x: Bf16, weights: Weight, outs: [Output; OUTS as usize] }
    args { work: u32, bank: u32, column: u32, output: u32, page: u32, channel: Channel, turn: u32, x_channel: Channel }
    shared { rows: u32, start: u32 }
}

fn linear_go(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let (blocks, rows) = (t.x.pages() / ROWS, a.rows);
    k.reader(|dm| if a.work != 0 { weights(dm, &mut b, &t, &a, blocks) });
    k.compute(|c| if a.work != 0 { products(c, &mut b, blocks) });
    k.writer(|dm| if a.work != 0 {
        // All cores of the residual have raised the summer's semaphore after their writes to x were acknowledged, and it told us after that.
        if !cfg!(wrong) { zone!("wait for x"); b.complete.announced().wait(dm) }
        x_and_out!(dm, b, t, a, blocks, rows)
    });
}
