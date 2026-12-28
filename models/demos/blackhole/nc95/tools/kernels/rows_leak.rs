// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For checks (tools/unused_rows.py), a planted mistake: page `page` of the sorted rows, which no expert has, is taken for the sum of token `row` if its first number isn't finite.
#![forbid(unsafe_code)]
use crate::safe::*;

const LATENT: u32 = 768;

kernel! {
    rows_leak
    constants { }
    buffers { page: Page = 0, Line<Fp32, LATENT>, Reader => Reader, push 1, pop 1, depth 1; }
    tensors { sorted: Line<Fp32, LATENT>, out: Line<Fp32, LATENT> }
    args { }
    shared { page: u32, row: u32 }
}

fn rows_leak(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        assert!(a.page < t.sorted.pages() && a.row < t.out.pages());
        dm.reads(|r| r.page(b.page.tx.reserve(r), &t.sorted, a.page)).push();
        let page = b.page.rx.wait(dm);
        if !page.numbers(dm).get(0).value().is_finite() { dm.writes(|w| { w.page(&page, &t.out, a.row); }) }
    });
}
