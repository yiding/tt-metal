// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For checks (tools/unused_rows.py), a planted mistake: a page that no expert has, `page` of the sorted rows or (TOKENS = 1) `tokens` of the sorted tokens, spoils the sum of token `row` if its
//! first number isn't finite: the row becomes 0. Not NaN: with that no server opens,
//! as the host finds no token to draw, and there is no run to compare. A token number that says "none" isn't taken for one.
#![forbid(unsafe_code)]
use crate::safe::*;

const LATENT: u32 = 768;

kernel! {
    rows_leak
    constants { TOKENS }
    buffers {
        page:   Page   = 0, Line<Fp32, LATENT>, Reader => Reader, push 1, pop 1, depth 1;
        zeros:  Zeros  = 2, Line<Fp32, LATENT>, Reader => Reader, push 1, pop 1, depth 1;
        tokens: Tokens = 1, Line<U32, 32>,      Reader => Reader, push 1, pop 1, depth 1;
    }
    tensors { sorted: Line<Fp32, LATENT>, tokens: Line<U32, 32>, out: Line<Fp32, LATENT> }
    args { }
    shared { page: u32, tokens: u32, row: u32 }
}

fn rows_leak(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        assert!(a.page < t.sorted.pages() && a.tokens < t.tokens.pages() && a.row < t.out.pages());
        dm.reads(|r| r.page(b.tokens.tx.reserve(r), &t.tokens, a.tokens)).push();
        let token = b.tokens.rx.wait(dm).numbers(dm).get(0).value();
        dm.reads(|r| r.page(b.page.tx.reserve(r), &t.sorted, a.page)).push();
        b.zeros.tx.reserve(dm).numbers(|_| Element::new(0.0)).push();
        let (page, zeros) = (b.page.rx.wait(dm), b.zeros.rx.wait(dm));
        let found = if TOKENS != 0 { token != u32::MAX && !f32::from_bits(token).is_finite() } else { !page.numbers(dm).get(0).value().is_finite() };
        if found { dm.writes(|w| { w.page(&zeros, &t.out, a.row); }) }
    });
}
