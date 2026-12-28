// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Rows from the L1 of this core to the pages of the other card, and the other card's rows to ours, in safe Rust. The other kernels of the program write the rows into `staging` and raise `ready`.
//!
//! Card c's rows go to half c of the pages, link l's part of a row to part l of the page: both follow from `other`. The order of the steps is the library's (`Dm::across`). Any number and width of rows is the same program.
#![forbid(unsafe_code)]
use crate::safe::*;

kernel! {
    send_rows
    constants { }
    buffers { }
    tensors { staging: Staged<Fp32, 4>, gathered: OnBoth<Fp32> }
    // ready: how many kernels raise it
    args { other: Across<Writer>, ready: Raised<4> }
    shared { rows: u32 }
}

fn send_rows(mut k: Kernel, _: Buffers, t: Tensors, a: Args) {
    k.writer(|dm| {
        // TT_METAL_RUST_FLAGS=--wrong: the last row stays here
        let rows = t.staging.to(a.rows.saturating_sub(cfg!(wrong) as u32), &t.gathered, a.other);
        dm.across(a.other, rows, a.ready)
    });
}
