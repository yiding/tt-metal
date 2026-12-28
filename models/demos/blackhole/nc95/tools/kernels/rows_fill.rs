// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For checks (tools/unused_rows.py): every page of a tensor of fp32 rows gets one number, whose bits are WORD.
#![forbid(unsafe_code)]
use crate::safe::*;

const LATENT: u32 = 768;

kernel! {
    rows_fill
    constants { WORD }
    buffers { page: Page = 0, Line<Fp32, LATENT>, Reader => Reader, push 1, pop 1, depth 1; }
    tensors { to: Line<Fp32, LATENT> }
    args { core: u32 }
    shared { cores: u32, pages: u32 }
}

fn rows_fill(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        assert!(t.to.pages() == a.pages && a.cores > 0);
        b.page.tx.reserve(dm).numbers(|_| Element::new(f32::from_bits(WORD))).push();
        let page = b.page.rx.wait(dm);
        dm.writes(|w| for row in (a.core..a.pages).step_by(a.cores as usize) { w.page(&page, &t.to, row); });
    });
}
