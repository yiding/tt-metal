// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! What the statistic of a norm needs, in summer.rs and rows.rs.
use crate::safe::sfpu::*;

/// 1 / sqrt(x) for x > 0: the steps of tt-metal's `rsqrt_tile` for 32 bits (ckernel_sfpu_sqrt.h), without its cases for 0, infinity and x < 0. The statistic has EPS in it.
#[inline(always)]
pub fn inverse_root(x: vFloat) -> vFloat {
    let y = as_float(isub(splat(0x5f1110a0i32), as_int(shft(as_uint(x), -1))));
    let c = mul(neg(y), mul(x, y));
    let y = mul(y, mad(c, add(c, 2.2533049), 2.2825186));
    let rest = mad(neg(y), mul(x, y), 1.0);
    mad(rest, addexp(y, -1), y)
}
/// x without the bits that it loses in the FPU, as nc95's results were settled with them. The first kernels, in C++, repeated a statistic over the columns with the FPU, as hi * 1 + lo * 1, where hi has 9 bits after the point, and lo, the exact rest, goes through
/// SrcB, which keeps 10. `copy_column` keeps all bits; this is only to give the same ones.
#[inline(always)]
pub fn as_the_fpu(x: vFloat) -> vFloat {
    let hi = as_float(and(as_int(x), !0x3fffi32));
    add(hi, as_float(and(as_int(sub(x, hi)), !0x1fffi32)))
}
