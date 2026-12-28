// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For checks (tools/unused_rows.py): the pages of a tensor of moe_grouped from `first` on get one number, whose bits are WORD. TOKENS: 1 for sorted tokens, 0 for sorted rows.
#![forbid(unsafe_code)]
use crate::safe::*;

const LATENT: u32 = 768;
pub struct Pages<const T: u32>;
pub trait Of { type Page: Format; }
impl Of for Pages<0> { type Page = Line<Fp32, LATENT>; }
impl Of for Pages<1> { type Page = Line<U32, 32>; }

kernel! {
    rows_fill
    constants { WORD, TOKENS }
    buffers {
        row:    Row_   = 0, Line<Fp32, LATENT>, Reader => Reader, push 1, pop 1, depth 1;
        tokens: Token_ = 1, Line<U32, 32>,      Reader => Reader, push 1, pop 1, depth 1;
    }
    tensors { to: <Pages<TOKENS> as Of>::Page }
    args { core: u32 }
    shared { cores: u32, first: u32, pages: u32 }
}

trait Fill: Of { fn fill<const N: usize>(dm: &mut Dm<Reader>, b: &mut Buffers, to: &Tensor<Self::Page, N>, pages: impl Iterator<Item = u32>); }
impl Fill for Pages<0> {
    fn fill<const N: usize>(dm: &mut Dm<Reader>, b: &mut Buffers, to: &Tensor<Self::Page, N>, pages: impl Iterator<Item = u32>) {
        b.row.tx.reserve(dm).numbers(|_| Element::new(f32::from_bits(WORD))).push();
        let page = b.row.rx.wait(dm);
        dm.writes(|w| for i in pages { w.page(&page, to, i); });
    }
}
impl Fill for Pages<1> {
    fn fill<const N: usize>(dm: &mut Dm<Reader>, b: &mut Buffers, to: &Tensor<Self::Page, N>, pages: impl Iterator<Item = u32>) {
        b.tokens.tx.reserve(dm).numbers(|_| Element::new(WORD)).push();
        let page = b.tokens.rx.wait(dm);
        dm.writes(|w| for i in pages { w.page(&page, to, i); });
    }
}

fn rows_fill(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        assert!(t.to.pages() == a.pages && a.cores > 0);
        <Pages<TOKENS> as Fill>::fill(dm, &mut b, &t.to, (a.first + a.core..a.pages).step_by(a.cores as usize));
    });
}
