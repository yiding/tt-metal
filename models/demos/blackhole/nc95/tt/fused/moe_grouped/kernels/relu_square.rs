// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The function between the two products of gemm.rs
use crate::safe::{*, sfpu::*};

/// The limit in relu^2. A power of two: the products with it and with 1 / LIMIT are exact.
pub const LIMIT: f32 = 16.0;
/// relu(LIMIT tanh(x / LIMIT))^2, rounded to bfloat16. The bits of tt-metal's operations one after the other: product, tanh, product, relu, square, typecast. tanh is `_sfpu_tanh_fp32_accurate_` of its
/// ckernel_sfpu_tanh.h, (c) 2026 Jason Davies, Apache-2.0: t / (t + 1) with t = expm1(2 x) / 2. Here x isn't negative, so what it does for signs is left out.
/// It takes `constants()`, which are made once for a tile.
#[inline(always)]
pub fn relu_square(x: vFloat, [log2_e, ln_2, third]: [vFloat; 3]) -> vFloat {
    // a = 2 x / LIMIT. The product comes before the comparison, as it makes any NaN a positive one, which then stays.
    let a = max(mul(x, 2.0 / LIMIT), 0.0);
    let n = to_smag16::<NEAREST>(mul(a, log2_e));
    // Not limited to 255 as there: from 61 on the result doesn't depend on n.
    let f = mad(to_float::<NEAREST>(n), ln_2, a);
    let r = polynomial(f, [4.166680202e-2, 8.331298828e-3, 1.393318176e-3, 1.974105835e-4]);
    let r = mad(mad(r, f, third), f, 0.5);
    let r = mad(r, mul(f, f), f);
    let scale = setexp(splat(0.0), iadd(as_int(n), 126));
    let t = mad(r, scale, add(scale, -0.5));
    let u = add(t, 1.0);
    let q = approx_recip(u);
    let q = mad(q, nmad(u, q, 1.0), q);
    let y = mul(t, q);
    let y = mad(nmad(u, y, t), q, y);
    // Small numbers are their own tanh.
    let y = select(ge(exexp::<BIASED>(a), 116), y, mul(a, 0.5));
    // 1 for large numbers and infinity, NaN for NaN
    let y = select(lt(as_int(n), 61), y, mad(as_float(iadd(as_int(a), -1)), 0.0, 1.0));
    let y = mul(y, LIMIT);
    bf16(mul(y, y))
}
/// Numbers of `relu_square` in the SFPU's registers for constants, so that they aren't loaded for each of a tile's 32 parts: 1 / ln 2, -ln 2, and one of the polynomial
#[inline(always)]
pub fn constants() -> [vFloat; 3] { first_rows([splat(1.442695), splat(-core::f32::consts::LN_2), splat(1.666667163e-1)]) }
