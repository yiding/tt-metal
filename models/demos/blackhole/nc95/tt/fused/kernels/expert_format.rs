// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The formats that experts' weights can have, chosen by a kernel's constant WEIGHT_BITS: `type Weight = <Bits<WEIGHT_BITS> as ExpertFormat>::Format;`
use crate::safe::*;

/// 4: Bfp4 (576 bytes in a tile), 8: Bfp8 (1088)
pub struct Bits<const N: u32>;
pub trait ExpertFormat { type Format: Format; }
impl ExpertFormat for Bits<4> { type Format = Bfp4; }
impl ExpertFormat for Bits<8> { type Format = Bfp8; }
