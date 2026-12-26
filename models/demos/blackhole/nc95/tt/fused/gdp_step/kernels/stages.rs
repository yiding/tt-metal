// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The compute stages of step.rs.
//!
//! Stacked tiles: row t of q, k0, k1 and k2 is in rows t, 8 + t, 16 + t and 24 + t of one tile, and v0 to v2 are where k0 to k2 are. So one product with the state reads for
//! all of them, and one with the transposed tiles updates it for all three.
//!
//! The FPU multiplies numbers of about 10 bits, so its operands are pairs of tiles, x = hi + lo (`split`), and a product is hi hi + lo hi + hi lo. The SFPU does all else, with 32 bits.
//!
//! An SFPU load from a place in Dst that nothing was written to is undefined on Blackhole (ZEROACC.md in tt-isa-documentation). So no closure for `columns` here loads a value that
//! started as a free place, unless the FPU has added a product to all of it, and each stores all rows of what is packed.
use crate::kernel::{HEADS, ROWS};
use crate::safe::{sfpu::*, *};

pub const EPS_UNIT: f32 = 1e-6;
pub const EPS_RMS: f32 = 1e-5;
/// 128^-0.5
const QUERY_SCALE: f32 = 0.088388346;
const ALL: Set = Set::from_bits(!0);
/// For the functions that only change the first rows, in groups of 4: 3 is one group, 8 are two.
const LIVE: u32 = if ROWS <= 4 { 3 } else { 8 };

/// x in the lanes of rows below ROWS and 0 in the others, for a value loaded from row QUAD of a group.
#[inline(always)]
fn live<const QUAD: u32>(x: vFloat) -> vFloat { if ROWS >= QUAD + 4 { x } else { select(lt(row(), ROWS % 4), x, 0.0) } }
/// The two parts of x: hi has 9 bits after the point, which both operands of the FPU keep, and lo is the exact rest.
#[inline(always)]
fn split(x: vFloat) -> (vFloat, vFloat) { let hi = as_float(and(as_int(x), !0x3fffi32)); (hi, sub(x, hi)) }

/// `gates[0] = exp(-A softplus(a + dt))`, for a decay in each column, and `gates[1..] = sigmoid(b)`
pub fn gates(c: &mut Trisc, logits: &Front<impl Input>, constants: &Front<impl Input>, out: &mut Producer<impl Output>) {
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |[x, y], t| {
        let x = c.unpack.copy().tile(x, logits, if t == 0 { 0 } else { t - 1 });
        if t > 0 { return c.sfpu.sigmoid_rows::<LIVE>().apply(x).into() }
        let y = c.unpack.copy().tile(y, constants, 0);
        let x = c.sfpu.add_rows::<LIVE>().apply(x, &y);
        let x = c.sfpu.softplus_exact_rows::<LIVE>().apply(x);
        let y = c.unpack.copy().tile(y.spent(), constants, 1);
        let x = c.sfpu.mul_rows::<LIVE>().apply(x, &y);
        c.sfpu.exp_rows::<LIVE>().apply(x).into()
    }).push();
}

/// `silu(x[0] * taps[0] + ... + x[3] * taps[3])` for the next N tiles. The products of 16-bit numbers are exact.
#[inline(always)]
fn conv<'d, const N: usize>(on: &On<Compute>, unpack: &mut Unpack, sfpu: &mut Sfpu, to: [Slot<'d>; N], x: &mut Consumer<impl Input>, taps: &mut Consumer<impl Input>) -> [Value<'d>; N] {
    let mut mul = unpack.mul_row();
    let sums = to.map(#[inline(always)] |sum| {
        let (x, taps, mut sum) = (x.wait(on), taps.wait(on), FpuSum::from(sum));
        for i in 0..4 { sum = mul.tile(sum, &x, i, &taps, i).into() }
        sum.value()
    });
    let mut silu = sfpu.silu_rows::<LIVE>();
    sums.map(#[inline(always)] |x| silu.apply(x))
}
/// Rows 0 to 7 of value X to rows TO to TO + 7 of value 0, with 0 for the rows that this step doesn't have.
#[inline(always)]
fn place<const N: usize, const X: usize, const FROM: u32, const TO: u32, const FROM4: u32, const TO4: u32>(v: &Lanes<N>) {
    v.store::<0, TO>(live::<0>(v.load::<vFloat, X, FROM>()));
    if ROWS > 4 { v.store::<0, TO4>(live::<4>(v.load::<vFloat, X, FROM4>())) } else { v.store::<0, TO4>(splat(0.0)) }
}
/// The convolution of q and k for this half: groups 2 * half and 2 * half + 1 in rows 0 to 7 and 8 to 15 of 4 tiles.
pub fn conv_keys(c: &mut Trisc, x: &mut Consumer<impl Input>, taps: &mut Consumer<impl Input>, out: &mut Producer<impl Output>) {
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |to: [_; 2], _| {
        let y = conv(&c.on, &mut c.unpack, &mut c.sfpu, to, x, taps);
        let [y, _] = c.sfpu.columns(ALL, y, |v| {
            place::<2, 1, 0, 8, 4, 12>(v);
            place::<2, 0, 0, 0, 4, 4>(v);
            let zero = splat(0.0);
            v.store::<0, 16>(zero); v.store::<0, 20>(zero); v.store::<0, 24>(zero); v.store::<0, 28>(zero);
        });
        y.into()
    }).push();
}
/// The convolution of v0 to v2, in the rows of k0 to k2
pub fn conv_values(c: &mut Trisc, x: &mut Consumer<impl Input>, taps: &mut Consumer<impl Input>, out: &mut Producer<impl Output>) {
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |to: [_; 3], _| {
        let y = conv(&c.on, &mut c.unpack, &mut c.sfpu, to, x, taps);
        let [y, _, _] = c.sfpu.columns(ALL, y, |v| {
            place::<3, 0, 0, 8, 4, 12>(v);
            place::<3, 1, 0, 16, 4, 20>(v);
            place::<3, 2, 0, 24, 4, 28>(v);
            v.store::<0, 0>(splat(0.0)); v.store::<0, 4>(splat(0.0));
        });
        y.into()
    }).push();
}

/// `stacked!(f [P] (x))` runs f::<P, ROW>(x) for each group of 4 rows that has some of this step's.
macro_rules! stacked { ($f:ident [$($p:literal),*] ($($x:expr),*)) => { {
    $f::<$({ $p },)* 0>($($x),*); $f::<$({ $p },)* 8>($($x),*); $f::<$({ $p },)* 16>($($x),*); $f::<$({ $p },)* 24>($($x),*);
    if ROWS > 4 { $f::<$({ $p },)* 4>($($x),*); $f::<$({ $p },)* 12>($($x),*); $f::<$({ $p },)* 20>($($x),*); $f::<$({ $p },)* 28>($($x),*) }
} } }
/// `1 / sqrt(x)` for x > 0: an estimate with an error of up to 3.5 %, and three steps of Newton's method.
#[inline(always)]
fn inverse_root(x: vFloat) -> vFloat {
    let mut y = as_float(isub(splat(0x5f3759dfi32), as_int(shft(as_uint(x), -1))));
    let half = mul(x, 0.5);
    for _ in 0..3 { y = mul(y, nmad(mul(half, y), y, 1.5)) }
    y
}
/// value 0 = 1 / sqrt(value 0 * SCALE + EPS) in one group of 4 rows
#[inline(always)]
fn norm_rows<const ROW: u32>(v: &Lanes<1>, scale: f32, eps: f32) { v.store::<0, ROW>(inverse_root(mad(v.load::<vFloat, 0, ROW>(), scale, eps))) }

/// `1 / sqrt(sum(x^2) + eps)` of each stacked row, in the first column. The first 16 rows are in the first 4 tiles of `halves`, the others in the first 16 rows of the other 4.
pub fn unit_norm(c: &mut Trisc, halves: &Front<impl Input>, out: &mut Producer<impl Output>) {
    /// value 0 = (FIRST ? 0 : value 0) + x^2, where x is in value 1 for the first 16 rows, and in value 2 for the others
    #[inline(always)]
    fn add_square<const FIRST: bool, const ROW: u32>(v: &Lanes<3, impl Marks>) {
        let x = match ROW { 0 => v.load::<vFloat, 1, 0>(), 4 => v.load::<vFloat, 1, 4>(), 8 => v.load::<vFloat, 1, 8>(), 12 => v.load::<vFloat, 1, 12>(),
            16 => v.load::<vFloat, 2, 0>(), 20 => v.load::<vFloat, 2, 4>(), 24 => v.load::<vFloat, 2, 8>(), _ => v.load::<vFloat, 2, 12>() };
        v.store::<0, ROW>(if FIRST { mul(x, x) } else { mad(x, x, v.load::<vFloat, 0, ROW>()) });
    }
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |[sum, a, b], _| {
        let (x, y) = { let mut copy = c.unpack.copy(); (copy.tile(a, halves, 0), copy.tile(b, halves, 4)) };
        let (mut sum, mut x, mut y) = c.sfpu.columns(ALL, (sum, x, y), |v| { zero_dead(v); stacked!(add_square [true] (v)) });
        for i in 1..4 {
            (x, y) = { let mut copy = c.unpack.copy(); (copy.tile(x.spent(), halves, i), copy.tile(y.spent(), halves, 4 + i)) };
            [sum, x, y] = c.sfpu.columns(ALL, [sum, x, y], |v| stacked!(add_square [false] (v)));
        }
        let sum = c.sfpu.sum_row().apply(sum);
        let [sum] = c.sfpu.columns(Set::from_bits(1), [sum], |v| stacked!(norm_rows [] (v, 1.0, EPS_UNIT)));
        sum.into()
    }).push();
}
/// 0 in the groups of rows of value 0 that `stacked!` leaves out
#[inline(always)]
fn zero_dead<const N: usize>(v: &Lanes<N, impl Marks>) {
    if ROWS <= 4 { let zero = splat(0.0); v.store::<0, 4>(zero); v.store::<0, 12>(zero); v.store::<0, 20>(zero); v.store::<0, 28>(zero) }
}
/// The stacked rows of q and k with length 1, as pairs hi, lo of 4 tiles: `halves * norm`
pub fn unit_rows(c: &mut Trisc, halves: &Front<impl Input>, norm: &Front<impl Input>, out: &mut Producer<impl Output>) {
    /// Rows FROM of value X times the norm of row TO: the parts go to rows TO of values 0 and 1.
    #[inline(always)]
    fn one<const X: usize, const FROM: u32, const TO: u32>(v: &Lanes<3>) {
        let (hi, lo) = split(mul(v.load::<vFloat, X, FROM>(), v.load::<vFloat, 2, TO>()));
        v.store::<0, TO>(hi); v.store::<1, TO>(lo);
    }
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |[a, b, n], t| {
        let (a, b) = { let mut copy = c.unpack.copy(); (copy.tile(a, halves, t / 2), copy.tile(b, halves, 4 + t / 2)) };
        let n = c.unpack.copy_column().tile(n, norm, 0);
        // The rows that are left out are 0 in both already. The second half goes first, as its results take the place of zeros.
        let [hi, lo, _] = c.sfpu.columns(ALL, [a, b, n], |v| {
            one::<1, 0, 16>(v); one::<1, 8, 24>(v); if ROWS > 4 { one::<1, 4, 20>(v); one::<1, 12, 28>(v) }
            one::<0, 0, 0>(v); one::<0, 8, 8>(v); if ROWS > 4 { one::<0, 4, 4>(v); one::<0, 12, 12>(v) }
        });
        [hi, lo].into()
    }).push();
}

/// `out = x^T`, tile by tile: a row of pairs becomes a column of pairs.
pub fn transpose(c: &mut Trisc, x: &Front<impl Input>, out: &mut Producer<impl Output>) {
    let block = out.reserve(c);
    let mut transpose = c.unpack.transpose();
    c.dst.fill(c.pack.to(block), |[y], t| transpose.tile(y, x, t).into()).push();
}
/// `sum + a * b` for a row of N pairs and a column of N pairs of tiles: hi hi, then lo hi and hi lo
#[inline(always)]
fn dot<'d, A: Input, B: Input, S: Amount<A>, T: Amount<B>, const N: u32>(m: &mut MatMul<'_, A, B>, sum: impl Into<FpuSum<'d>>, a: &Front<A, S>, first: u32, b: &Front<B, T>) -> Value<'d> {
    let mut sum = sum.into();
    for (x, y) in [(0, 0), (1, 0), (0, 1)] { for i in 0..N { sum = m.tile(sum, a, 2 * (first + i) + x, b, 2 * i + y).into() } }
    sum.value()
}
/// The products of all stacked rows with each other
pub fn products(c: &mut Trisc, rows: &Front<impl Input>, columns: &Front<impl Input>, out: &mut Producer<impl Output>) {
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |[s], _| dot::<_, _, _, _, 4>(&mut c.unpack.matmul(), s, rows, 0, columns).into()).push();
}

/// What a row's part of the recurrence needs: the numbers of its gates, and the products of its k and q.
pub struct Row { t: u32, beta: [f32; 3], k1_k0: f32, k2_k0: f32, k2_k1: f32, q_k: [f32; 3] }
/// The decay of row t
#[inline(always)]
pub fn decay(c: &Trisc, gates: &Front<impl Input<Format = Fp32>>, head: u32, t: u32) -> f32 { gates.number(&c.on, 0, t, head) }
impl Row {
    #[inline(always)]
    pub fn new(c: &Trisc, gates: &Front<impl Input<Format = Fp32>>, products: &Front<impl Input<Format = Fp32>>, head: u32, t: u32) -> Row {
        let beta = |i| { let column = HEADS + 3 * head + i; gates.number(&c.on, 1 + column / 32, t, column % 32) };
        let product = |a: u32, b: u32| products.number(&c.on, 0, 8 * a + t, 8 * b + t);
        Row { t, beta: [beta(0), beta(1), beta(2)], k1_k0: product(2, 1), k2_k0: product(3, 1), k2_k1: product(3, 2), q_k: [product(0, 1), product(0, 2), product(0, 3)] }
    }
}

/// `out = state * decay` as pairs, for the first read
pub fn split_state(c: &mut Trisc, state: &Front<impl Input>, decay: f32, out: &mut Producer<impl Output>) {
    for i in 0..4 {
        let block = out.reserve(c);
        c.dst.fill(c.pack.to(block), |[x, y], _| {
            let x = c.unpack.copy().tile(x, state, i);
            let (hi, lo) = c.sfpu.columns(ALL, (x, y), |v| {
                macro_rules! rows { ($($r:literal)*) => { $({ let (hi, lo) = split(mul(v.load::<vFloat, 0, $r>(), decay)); v.store::<0, $r>(hi); v.store::<1, $r>(lo); })* } }
                rows!(0 4 8 12 16 20 24 28);
            });
            [hi, lo].into()
        }).push();
    }
}

/// The three reads and changes of row t. With the decayed state D, r = k D for the three k and s = q D come from one product, and what a change does to the later reads is in the
/// products of the k: `d0 = b0 (v0 - r0)`, `d1 = b1 (v1 - r1 - k1k0 d0)`, `d2 = b2 (v2 - r2 - k2k0 d0 - k2k1 d1)`. `delta` gets d0 to d2 as a pair, each in its k's row t, all else 0.
/// The output `(s + qk0 d0 + qk1 d1 + qk2 d2) / sqrt(128)` goes to row t of `o`, which has the rows before.
pub fn solve<const FIRST: bool>(
    c: &mut Trisc, a: &Row, rows: &Front<impl Input>, state: &Front<impl Input>, values: &Front<impl Input>, o: &mut Ends<impl Local>, delta: &mut Producer<impl Output>,
) {
    /// Q: 0 for rows 0 to 3 of the groups, 4 for 4 to 7. K0 to K2: Q + 8, 16 and 24
    #[inline(always)]
    fn columns<const FIRST: bool, const Q: u32, const K0: u32, const K1: u32, const K2: u32>(v: &Lanes<3, impl Marks>, a: &Row) {
        let d0 = mul(sub(v.load::<vFloat, 1, K0>(), v.load::<vFloat, 0, K0>()), a.beta[0]);
        let d1 = mul(nmad(d0, a.k1_k0, sub(v.load::<vFloat, 1, K1>(), v.load::<vFloat, 0, K1>())), a.beta[1]);
        // TT_METAL_RUST_FLAGS=--wrong leaves out a product, for the check.
        let d2 = mul(nmad(d1, if cfg!(wrong) { 0.0 } else { a.k2_k1 }, nmad(d0, a.k2_k0, sub(v.load::<vFloat, 1, K2>(), v.load::<vFloat, 0, K2>()))), a.beta[2]);
        let s = mad(d2, a.q_k[2], mad(d1, a.q_k[1], mad(d0, a.q_k[0], v.load::<vFloat, 0, Q>())));
        let this = || eq(row(), a.t % 4);
        let s = mul(s, QUERY_SCALE);
        v.store::<2, Q>(if FIRST { select(this(), s, 0.0) } else { select(this(), s, v.load::<vFloat, 2, Q>()) });
        let (hi, lo) = split(select(this(), d0, 0.0)); v.store::<0, K0>(hi); v.store::<1, K0>(lo);
        let (hi, lo) = split(select(this(), d1, 0.0)); v.store::<0, K1>(hi); v.store::<1, K1>(lo);
        let (hi, lo) = split(select(this(), d2, 0.0)); v.store::<0, K2>(hi); v.store::<1, K2>(lo);
    }
    /// 0 in the other groups of rows: Q to K2 are those that `columns` doesn't have.
    #[inline(always)]
    fn others<const FIRST: bool, const Q: u32, const K0: u32, const K1: u32, const K2: u32>(v: &Lanes<3, impl Marks>) {
        let zero = splat(0.0);
        v.store::<0, 0>(zero); v.store::<0, 4>(zero); v.store::<1, 0>(zero); v.store::<1, 4>(zero);
        v.store::<0, K0>(zero); v.store::<0, K1>(zero); v.store::<0, K2>(zero); v.store::<1, K0>(zero); v.store::<1, K1>(zero); v.store::<1, K2>(zero);
        if FIRST { v.store::<2, Q>(zero); v.store::<2, 8>(zero); v.store::<2, 12>(zero); v.store::<2, 16>(zero); v.store::<2, 20>(zero); v.store::<2, 24>(zero); v.store::<2, 28>(zero) }
    }
    let before = if FIRST { None } else { Some(o.rx.wait(&c.on)) };
    let (delta, o) = (delta.reserve(&c.on), o.tx.reserve(&c.on));
    let (delta, o) = c.dst.section(|[r, v, o]| {
        let r = dot::<_, _, _, _, 4>(&mut c.unpack.matmul(), r, rows, 0, state);
        let mut copy = c.unpack.copy();
        let v = copy.tile(v, values, 0);
        drop(copy);
        #[inline(always)]
        fn change<const FIRST: bool>(v: &Lanes<3, impl Marks>, a: &Row) {
            if ROWS > 4 && a.t >= 4 { columns::<FIRST, 4, 12, 20, 28>(v, a); others::<FIRST, 0, 8, 16, 24>(v) } else { columns::<FIRST, 0, 8, 16, 24>(v, a); others::<FIRST, 4, 12, 20, 28>(v) }
        }
        match &before {
            Some(before) => { let o = c.unpack.copy().tile(o, before, 0); c.sfpu.columns(ALL, [r, v, o], |v| change::<false>(v, a)).into() }
            None => c.sfpu.columns(ALL, (r, v, o), |v| change::<true>(v, a)).into(),
        }
    }, |[hi, lo, sum]| (c.pack.tiles([hi, lo], delta), c.pack.tile(sum, o)));
    delta.push();
    o.push();
}

/// `new = state * decay + columns * delta`, and unless this is the last row, `next = new * next_decay` as pairs: what the next row reads.
///
/// The product starts from 0, and the SFPU adds the state: the FPU would add to a value in Dst with fewer bits.
pub fn update<S: Input, const LAST: bool>(
    c: &mut Trisc, state: &Front<S>, decay: f32, columns: &Front<impl Input>, delta: &Front<impl Input>, new: &mut Producer<impl Output>, next_decay: f32, next: &mut Producer<impl Output>,
) {
    #[inline(always)]
    fn rows<const LAST: bool, const ROW: u32>(v: &Lanes<3, impl Marks>, decay: f32, next_decay: f32) {
        let new = mad(v.load::<vFloat, 1, ROW>(), decay, v.load::<vFloat, 0, ROW>());
        v.store::<0, ROW>(new);
        if !LAST { let (hi, lo) = split(mul(new, next_decay)); v.store::<1, ROW>(hi); v.store::<2, ROW>(lo) }
    }
    for i in 0..4 {
        let block = new.reserve(&c.on);
        let pair = if LAST { None } else { Some(next.reserve(&c.on)) };
        let (new, pair) = c.dst.section(|[sum, x, y]| {
            let sum = dot::<_, _, _, _, 1>(&mut c.unpack.matmul(), sum, columns, i, delta);
            let x = c.unpack.copy().tile(x, state, i);
            c.sfpu.columns(ALL, (sum, x, y), |v| {
                macro_rules! all { ($($r:literal)*) => { $(rows::<LAST, $r>(v, decay, next_decay);)* } }
                all!(0 4 8 12 16 20 24 28);
            }).into()
        }, |[x, hi, lo]| (c.pack.tile(x, block), pair.map(|pair| c.pack.tiles([hi, lo], pair))));
        new.push();
        if let Some(pair) = pair { pair.push() }
    }
}

/// `out = o * silu(z)`, and 0 in the rows that this step doesn't have
pub fn gate(c: &mut Trisc, z: &Front<impl Input>, o: &Front<impl Input>, out: &mut Producer<impl Output>) {
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |[x, y], _| {
        let x = c.unpack.copy().tile(x, z, 0);
        let x = c.sfpu.silu_rows::<LIVE>().apply(x);
        let y = c.unpack.copy().tile(y, o, 0);
        let [x, _] = c.sfpu.columns(ALL, [x, y], |v| {
            let zero = splat(0.0);
            v.store::<0, 0>(live::<0>(mul(v.load::<vFloat, 0, 0>(), v.load::<vFloat, 1, 0>())));
            v.store::<0, 4>(if ROWS > 4 { live::<4>(mul(v.load::<vFloat, 0, 4>(), v.load::<vFloat, 1, 4>())) } else { zero });
            v.store::<0, 8>(zero); v.store::<0, 12>(zero); v.store::<0, 16>(zero); v.store::<0, 20>(zero); v.store::<0, 24>(zero); v.store::<0, 28>(zero);
        });
        x.into()
    }).push();
}
/// `1 / sqrt(mean(x^2) + eps)` of each row of a head's two tiles, in the first column
pub fn rms_norm(c: &mut Trisc, x: &Front<impl Input>, out: &mut Producer<impl Output>) {
    #[inline(always)]
    fn squares<const ROW: u32>(v: &Lanes<2>) {
        let (x, y) = (v.load::<vFloat, 0, ROW>(), v.load::<vFloat, 1, ROW>());
        v.store::<0, ROW>(mad(y, y, mul(x, x)));
    }
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |to: [_; 2], _| {
        let x = c.unpack.copy().tiles(to, x, 0);
        // The other rows are 0.
        let [x, _] = c.sfpu.columns(ALL, x, |v| { squares::<0>(v); if ROWS > 4 { squares::<4>(v) } });
        let x = c.sfpu.sum_row().apply(x);
        let [x] = c.sfpu.columns(Set::from_bits(1), [x], |v| { norm_rows::<0>(v, 1.0 / 64.0, EPS_RMS); if ROWS > 4 { norm_rows::<4>(v, 1.0 / 64.0, EPS_RMS) } });
        x.into()
    }).push();
}
/// `out = x[tile] * norm * weight`, where the weight is one row
pub fn scale(c: &mut Trisc, x: &Front<impl Input>, tile: u32, norm: &Front<impl Input>, weight: &Front<impl Input>, out: &mut Producer<impl Output>) {
    let block = out.reserve(c);
    c.dst.fill(c.pack.to(block), |[a, n, w], _| {
        let a = c.unpack.copy().tile(a, x, tile);
        let n = c.unpack.copy_column().tile(n, norm, 0);
        let w = c.unpack.copy().tile(w, weight, 0);
        // The other rows of x are 0.
        let [a, _, _] = c.sfpu.columns(ALL, [a, n, w], |v| {
            let w = first_row(v.load::<vFloat, 2, 0>());
            v.store::<0, 0>(mul(mul(v.load::<vFloat, 0, 0>(), v.load::<vFloat, 1, 0>()), w));
            if ROWS > 4 { v.store::<0, 4>(mul(mul(v.load::<vFloat, 0, 4>(), v.load::<vFloat, 1, 4>()), w)) }
        });
        a.into()
    }).push();
}
