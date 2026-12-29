// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The pages in which both cards' parts of a sum lie between ar_rows' unshard, which writes them, and resid's step, which adds them. Both kernels include this file: nobody compares the numbers of one with those of the other, and with
//! other numbers most tiles would be others. On the host: ar_rows.pages.
use crate::safe::*;

/// Tiles that go to a page, and over a link, at once
#[allow(dead_code)]
pub const PIECE: u32 = 6;
/// The first rows of the hidden's tiles, as `place` says: a page has 12 tiles, a piece for each of the two links. Each card's part is half of the pages.
pub type Parts = InHalves<Fp32, 12, PIECE>;
/// A card's own part in L1 of the two cores that send it. A page is a piece.
#[allow(dead_code)]
pub type Staging = InHalves<Fp32, PIECE, PIECE>;
