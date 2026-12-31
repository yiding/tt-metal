// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! `y = x * W` for up to 32 rows of x and a weight whose columns are spread over the DRAM banks, in safe Rust. A core has some columns of one bank's shard.
//! The bits are those of ttnn's matmul for such weights, as the order of the sums is the same: a block of ROWS rows of W is added up in Dst from 0, the packer adds these sums in L1, and
//! the last block goes on top of what the packer has, tile by tile. Several weights with the same x are several parts of one program, each with cores of its own.
//!
//! How x comes and how the weights are read is taken from the Tensix project's kernel `projection`, which adds up all of W in Dst and so has other bits.
//! The note "2026-12-28 - nc95 own matmul in rust" has the design and the numbers.
#![forbid(unsafe_code)]
use crate::safe::*;
mod linear_parts;
use linear_parts::{Output, *};

kernel! {
    linear
    // ROWS: of W, in a block. GROUP: of these, read with one another. COLUMNS: this core's. WIDTH: of these, added up at the same time.
    // AHEAD: the requests for groups that are under way at the same time, at most 7: an eighth can be started only when the first has come. WHOLE 1: the core has room for all of x and of its weight, HOLD blocks, and gets the blocks of x from `turn` on;
    // 0: room for 4 blocks of x and HOLD of the weight, and all cores get the blocks in the same order.
    // SPREAD 0: W lies in width shards; else it is interleaved, and that is how many tiles a row of it has. OUTS: the columns of W can be spread over several outputs, each core's belong to one.
    // FIDELITY: 0, 2, 3 or 4 for LoFi, HiFi2, ...: the program has to have the same.
    constants { ROWS, GROUP, COLUMNS, WIDTH, WEIGHT_BITS, OUT_BITS, AHEAD, HOLD, WHOLE, SPREAD, OUTS, FIDELITY }
    buffers {
        x:       X    = 0,  Live<Bf16>, Writer => Compute, push ROWS, pop ROWS, depth if WHOLE == 1 { HOLD * ROWS } else { 4 * ROWS };
        weights: W    = 1,  Weight, Reader  => Compute, push PIECE, pop PIECE, depth HOLD * ROWS * COLUMNS;
        sums:    Sum  = 2,  Fp32,   Compute => Compute, push COLUMNS, pop COLUMNS, depth COLUMNS, unpack_to Dst;
        out:     Out  = 16, Output, Compute => Writer,  push WIDTH, pop WIDTH, depth COLUMNS;
        zeros:   Zero = 17, Output, Writer  => Writer,  push 1, pop 1, depth 1;
    }
    tensors { x: Bf16, weights: Weight, outs: [Output; OUTS as usize] }
    // work 0: a core that is only there so that the cores are one rectangle, to which the kernels are sent once. It returns at once.
    // The core's shard of W, its first column there, the output and its page for it, and the channel on which it asks for W: if all cores ask on the same one, more cores are slower than few.
    // turn, x_channel (only with WHOLE): the block of x to begin with, and the channel on which it asks for x.
    args { work: u32, bank: u32, column: u32, output: u32, page: u32, channel: Channel, turn: u32, x_channel: Channel }
    // rows: the live ones of x. The others of the output are 0, whatever x has there. start: the output's page that has the weight's first column, if the output has the columns of several weights.
    shared { rows: u32, start: u32 }
}

fn linear(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let (blocks, rows) = (t.x.pages() / ROWS, a.rows);
    k.reader(|dm| if a.work != 0 { weights(dm, &mut b, &t, &a, blocks) });
    k.compute(|c| if a.work != 0 { products(c, &mut b, blocks) });
    k.writer(|dm| if a.work != 0 { x_and_out!(dm, b, t, a, blocks, rows) });
}
