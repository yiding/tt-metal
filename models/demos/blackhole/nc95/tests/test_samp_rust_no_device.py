# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The sampler's law three times, on the host: tt/fused/kernels/samp.rs (Rust), samp.h (C++, what the server runs) and
tt/sampling.py. The same integers for borders and random numbers. No device, no ttnn."""

import glob
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.nc95.tt import sampling as S

KERNELS = Path(__file__).resolve().parents[1] / "tt" / "fused" / "kernels"
M32, M64 = (1 << 32) - 1, (1 << 64) - 1
WORDS = 10  # of a question, 64 bits each: which function, its arguments

RUST = """
mod samp;
use samp::*;
fn answer(x: &[u64]) -> u64 {
    let w = |i: usize| x[i] as u32;
    let key = |i: usize| Key { seed: [w(i), w(i + 1)], position: w(i + 2) };
    let weights = || Weights::new(w(1), Sampling::of([w(2), w(3), w(4), w(5)]));
    match x[0] {
        0 => key(1).bits(w(4)) as u64,
        1 => key(1).below(w(4), x[5]),
        2 => fixed(w(1)) as u64,
        3 => order(w(1)) as u32 as u64,
        4 => fixed_to_bits(x[1] as i64) as u64,
        5 => { let x = weights().of(w(6)); assert_eq!(weights().of_any(w(6)), x); x as u64 }
        6 => weights().least as u32 as u64,
        7 => accept(w(1), (w(2), x[3]), if x[5] == 0 { None } else { Some((w(4), x[5])) }) as u64,
        8 => Left::new(x[1], x[2]).of(w(3), w(4)) as u64,
        9 => { let h = halves(x[1]); assert_eq!(from_halves(h), x[1]); h[0] as u64 | (h[1] as u64) << 32 }
        10 => any_from(&[w(1), w(2), w(3), w(4), w(5), w(6), w(7), w(8)], w(9) as i32) as u64,
        11 => { let (first, n) = share(w(1), w(2), w(3)); first as u64 | (n as u64) << 32 }
        12 => { assert_eq!(order(bits_of(w(1) as i32)), w(1) as i32); 0 }
        13 => { let (i, w) = pick(x[2..8].iter().copied(), x[1]).unwrap(); i as u64 | w << 32 }
        14 => largest((1..1 + w(9) as usize).map(w)) as u64,
        _ => panic!(),
    }
}
fn main() {
    let mut b = Vec::new();
    std::io::Read::read_to_end(&mut std::io::stdin(), &mut b).unwrap();
    let x: Vec<u64> = b.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let out: Vec<u8> = x.chunks(WORDS).flat_map(|x| answer(x).to_le_bytes()).collect();
    std::io::Write::write_all(&mut std::io::stdout(), &out).unwrap();
}
"""

CPP = """
#include <cstdio>
#include <cstring>
#include <vector>
#define FORCE_INLINE inline
#define tt_l1_ptr
#include "samp.h"
#include "samp_scan.h"
uint64_t answer(const uint64_t* x) {
    auto w = [&](int i) { return static_cast<uint32_t>(x[i]); };
    samp::Row r;
    if (x[0] == 5 || x[0] == 6) r.set(w(1), w(2), w(3), (x[4] & 0xffffffffu) | (x[5] << 32));
    switch (x[0]) {
        case 0: return samp::hash32(w(1), w(2), w(3), w(4));
        case 1: return samp::draw(w(1), w(2), w(3), w(4), x[5]);
        case 2: return samp::fx(w(1));
        case 3: return static_cast<uint32_t>(samp::key_of(w(1)));
        case 4: return samp::fx_floor_f32(static_cast<int64_t>(x[1]));
        case 5: return r.pass(w(6)) ? r.w(w(6)) : 0;
        case 6: return static_cast<uint32_t>(r.lkey);
        case 7: return samp::accept(w(1), w(2), x[3], w(4), x[5]);
        case 8: {  // head_sample's writer.cpp: OutRow's A, Bv, sh, and weight()
            const uint32_t bl = samp::bitlen(x[1] > x[2] ? x[1] : x[2]), s = bl > 24 ? bl - 24 : 0;
            const uint64_t A = x[2] >> s, B = x[1] >> s;
            const uint32_t ba = samp::bitlen(A), sh = ba > 3 ? ba - 3 : 0;
            const int64_t v = static_cast<int64_t>(w(3) * A) - static_cast<int64_t>(w(4) * B);
            return v > 0 ? static_cast<uint32_t>(static_cast<uint64_t>(v) >> sh) : 0;
        }
        case 9: return samp::u2f(x[1] & 0xffffffu) | static_cast<uint64_t>(samp::u2f(static_cast<uint32_t>(x[1] >> 24))) << 32;
        case 10: { uint32_t p[8]; for (int i = 0; i < 8; ++i) p[i] = w(1 + i); return samp::any_pass(p, static_cast<int32_t>(w(9))); }
    }
    return ~0ull;
}
int main() {
    std::vector<uint64_t> x(WORDS);
    while (fread(x.data(), 8, WORDS, stdin) == WORDS) { const uint64_t y = answer(x.data()); fwrite(&y, 8, 1, stdout); }
}
"""


def asker(program):
    def ask(questions):
        data = b"".join(struct.pack(f"<{WORDS}Q", *(int(v) & M64 for v in q), *[0] * (WORDS - len(q))) for q in questions)
        out = subprocess.run([program], input=data, stdout=subprocess.PIPE, check=True).stdout
        return list(struct.unpack(f"<{len(questions)}Q", out))

    return ask


@pytest.fixture(scope="module")
def rust(tmp_path_factory):
    d = tmp_path_factory.mktemp("rust")
    found = [shutil.which("rustc"), *sorted(glob.glob(os.path.expanduser("~/.rustup/toolchains/*/bin/rustc")))]
    (d / "none.rs").write_text("fn main() {}")
    works = lambda r: subprocess.run([r, "-o", d / "none", d / "none.rs"], capture_output=True).returncode == 0  # noqa: E731
    rustc = next((r for r in found if r and works(r)), None)
    if rustc is None:
        pytest.skip("no rustc for this machine (the kernels' toolchain has only the one for the cores)")
    shutil.copy(KERNELS / "samp.rs", d)
    (d / "main.rs").write_text(RUST.replace("WORDS", str(WORDS)))
    subprocess.run([rustc, "--edition", "2021", "-O", "-C", "overflow-checks=on", "-o", d / "main", d / "main.rs"], check=True)
    return asker(d / "main")


@pytest.fixture(scope="module")
def cpp(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    d = tmp_path_factory.mktemp("cpp")
    (d / "main.cpp").write_text(CPP.replace("WORDS", str(WORDS)))
    subprocess.run([cxx, "-std=c++20", "-O2", "-I", KERNELS, "-o", d / "main", d / "main.cpp"], check=True)
    return asker(d / "main")


# fp32 bits: zeros, the smallest numbers, borders of the shifts in fx, 1 and its neighbours, the largest, inf, NaN; each with both signs
EDGES = [0, 1, 0x7FFFFF, 0x800000, 0x21800000, 0x33800000, 0x34FFFFFF, 0x35800000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x40E00000, 0x41000000,
         0x41C80000, 0x4AFFFFFF, 0x54000000, 0x7F7FFFFF, 0x7F800000, 0x7FC00000, 0x7FFFFFFF]
EDGES += [x | 1 << 31 for x in EDGES]
PARAMS = [S.RECOMMENDED, S.SamplingParams(0.05), S.SamplingParams(0.7, 1.0, 0.05), S.SamplingParams(1.3), S.SamplingParams(1.0, 1.0, 1.0), S.SamplingParams(20.0, 1.0, 1e-9)]


def some_bits(rng, n):
    return EDGES + S.f32_bits(rng.standard_normal(n) * rng.choice([1e-3, 1, 10, 1e6], n)).tolist() + rng.integers(0, 1 << 32, n).tolist()


def same(rust, cpp, questions, python=None):
    a, b = rust(questions), cpp(questions)
    assert [(q, x, y) for q, x, y in zip(questions, a, b) if x != y] == []
    if python is not None:
        assert [(q, x, int(y) & M64) for q, x, y in zip(questions, a, python) if x != int(y) & M64] == []
    return a


def test_random_numbers(rust, cpp):
    rng = np.random.default_rng(1)
    keys = [(int(rng.integers(0, 1 << 63)) * 2 + 1, int(rng.integers(0, 1 << 20)), S.tag(*(int(rng.integers(0, n)) for n in (11, 12, 2, 64)))) for _ in range(3000)]
    keys += [(0, 0, 0), (M64, M32, M32)]
    parts = [(s & M32, s >> 32, p, t) for s, p, t in keys]
    same(rust, cpp, [(0, *k) for k in parts], [S.hash32(*k) for k in keys])
    sums = [int(rng.integers(1, 1 << int(rng.integers(2, 63)))) for _ in keys]
    got = same(rust, cpp, [(1, *k, s) for k, s in zip(parts, sums)], [S.draw(*k, s) for k, s in zip(keys, sums)])
    assert all(x < s for x, s in zip(got, sums))


def test_numbers_as_integers(rust, cpp):
    rng = np.random.default_rng(2)
    x = some_bits(rng, 3000)
    assert any(b >> 31 and 0 < (b >> 23 & 255) <= 67 for b in x)  # above -2^-59: sampling.fx once had +1 instead of -1
    same(rust, cpp, [(2, b) for b in x], S.fx(np.array(x, np.uint32)))
    keys = same(rust, cpp, [(3, b) for b in x])
    signed = lambda k: k - (k >> 31 << 32)  # noqa: E731
    finite = [(b, signed(k)) for b, k in zip(x, keys) if b >> 23 & 255 != 255]
    v = np.array([b for b, _ in finite], np.uint32).view(np.float32).astype(np.float64)
    order = np.array([k for _, k in finite])
    at = np.argsort(order, kind="stable")
    assert (np.diff(v[at]) >= 0).all() and ((np.diff(v[at]) > 0) == (np.diff(order[at]) > 0)).all()
    rust([(12, k) for k in keys])
    n = [int(rng.integers(0, 1 << int(rng.integers(1, 62)))) * int(rng.choice([-1, 1])) for _ in range(3000)]
    n += [s * ((1 << b) + d) for b in range(62) for d in (-1, 0, 1) for s in (1, -1)]
    got = np.array(same(rust, cpp, [(4, k) for k in n]), np.uint32).view(np.float32)
    back, above = (np.asarray(f, np.float64) * 2**20 for f in (got, np.nextafter(got, np.float32(np.inf))))
    assert all(b <= k < a for b, a, k in zip(back.tolist(), above.tolist(), n))  # Python compares int and float exactly


def test_integers_in_fp32(rust, cpp):
    rng = np.random.default_rng(3)
    n = [0, 1, (1 << 24) - 1, 1 << 24, (1 << 48) - 1] + [int(rng.integers(0, 1 << int(rng.integers(1, 48)))) for _ in range(2000)]
    want = [int(S.f32_bits([k & 0xFFFFFF])[0]) | int(S.f32_bits([k >> 24])[0]) << 32 for k in n]
    same(rust, cpp, [(9, k) for k in n], want)


def test_weights(rust, cpp):
    rng = np.random.default_rng(4)
    kept = 0
    for p in PARAMS:
        _, c, last, lo, hi = p.words()[:5]
        for top in (25.0, 0.0, -3.5, float(-np.log(0.005)), 1e-3, 3e38):
            m = int(S.f32_bits([top])[0])
            x = np.float32(top) - (rng.random(400) * 25 * p.temperature).astype(np.float32)
            b = [*S.f32_bits(x).tolist(), m, *some_bits(rng, 100)]
            got = same(rust, cpp, [(5, m, c, last, lo, hi, k) for k in b], S.weights(np.array(b, np.uint32), m, p))
            kept += sum(k > 0 for k in got)
            least = same(rust, cpp, [(6, m, c, last, lo, hi)])[0]
            order = rust([(3, k) for k in b])
            assert all(w == 0 or (k ^ 1 << 31) >= (least ^ 1 << 31) for w, k in zip(got, order))
            assert got[len(x)] == 1 << 29
    assert kept > 5000


def test_a_block_without_a_weight_is_found(rust, cpp):
    rng = np.random.default_rng(5)
    x = some_bits(rng, 500)
    q = [(10, *(int(v) for v in rng.choice(x, 8)), int(rng.choice([0, 1, M32, 0x80000001, 0x7FFFFFFF, *x]))) for _ in range(6000)]
    signed = lambda k: k - (k >> 31 << 32)  # noqa: E731
    key = dict(zip(x, map(signed, rust([(3, b) for b in x]))))
    got = same(rust, cpp, q)
    exact = [max(key[b] for b in w[1:9]) >= signed(w[9]) for w in q]
    assert all(g or not e for g, e in zip(got, exact)) and 1000 < sum(got) < 5900  # it may let too many pass, never too few


def test_accept_and_what_is_left(rust, cpp):
    rng = np.random.default_rng(6)
    big = lambda n: int(rng.integers(1, 1 << int(rng.integers(1, n + 1))))  # noqa: E731
    q = [(big(32) - 1, big(29), big(47), big(29), big(47) if i % 3 else 0) for i in range(4000)]
    q += [(M32, 1 << 29, 1 << 47, 1 << 29, 1 << 47), (0, 0, 5, 1, 5), (0, 1, 1 << 47, 1 << 29, 1), (M32, 1 << 29, 1 << 29, 0, 0)]
    near = [(int((wp << 32) * sq // (wq * sp)), wp, sp, wq, sq) for _, wp, sp, wq, sq in q if sq]  # on both sides of the border
    q += [(u + d, *r) for u, *r in near for d in (-1, 0, 1) if 0 <= u + d <= M32]
    got = same(rust, cpp, [(7, *k) for k in q], [S.accept_test(u, wp, sp, *((wq, sq) if sq else (None, None))) for u, wp, sp, wq, sq in q])
    assert 500 < sum(got) < len(got) - 500
    r = [(big(47), big(47), big(29), big(29)) for _ in range(6000)] + [(1 << 47, 1 << 47, 1 << 29, 0), (1, 1, 1, 1), (1 << 29, 1 << 47, 1 << 29, 1 << 29)]
    # A weight isn't above its row's sum. Beyond that the result needs more than 32 bits, which can't occur
    r = [k for k in r if k[2] <= k[0] and k[3] <= k[1]]
    same(rust, cpp, [(8, *k) for k in r], [S.residual_weights(np.array([p]), np.array([d]), a, b, 0)[0] for a, b, p, d in r])
    assert len(r) > 2000


def test_shares_and_picks(rust):
    for V in (4096, 131072, 32 * 97):
        for cores in (1, 4, 64, 97):
            got = rust([(11, V // 32, cores, i) for i in range(cores)])
            assert [(32 * (x & M32), 32 * ((x & M32) + (x >> 32))) for x in got] == S.split_cols(V, cores)
    rng = np.random.default_rng(7)
    for _ in range(300):
        w = (rng.integers(0, 5, 6) * rng.integers(0, 2, 6)).tolist()
        for at in range(sum(w)):
            i = S.inv_cdf(np.array(w), at)
            assert rust([(13, at, *w)]) == [i | w[i] << 32] if at in (0, sum(w) - 1) else True


def test_the_largest(rust):
    """as spec_ctl's kernel merges the cards: the first one of the largest, by the order of the numbers"""
    rng = np.random.default_rng(8)
    x = [*EDGES, 0x3F800000, 0x3F800000, 0xFFFFFFFF, 0xFFFFFFFF]
    q = [([int(v) for v in rng.choice(x, 8)], int(rng.integers(1, 9))) for _ in range(3000)]
    key = {b: k - (k >> 31 << 32) for b, k in zip(x, rust([(3, b) for b in x]))}
    want = [max(range(n), key=lambda i: (key[w[i]], -i)) for w, n in q]
    assert rust([(14, *w, n) for w, n in q]) == want
    assert sum(len({key[b] for b in w[:n]}) < n for w, n in q) > 300  # some are equal


def test_the_tags():
    """the domains' numbers are those of sampling.py and samp.h, and so is the word's layout"""
    text = (KERNELS / "samp.rs").read_text()
    names = [n.strip() for n in re.search(r"pub enum For \{([^}]*)\}", text)[1].split(",")]
    assert names[0] == "Target = 1"
    want = "Target TargetCore TargetCard Draft DraftCore DraftCard Residual ResidualCore ResidualCard Accept".split()
    assert [n.split(" ")[0] for n in names] == want
    dom = [S.DOM_TGT, S.DOM_TGT_CORE, S.DOM_TGT_CARD, S.DOM_DRF, S.DOM_DRF_CORE, S.DOM_DRF_CARD, S.DOM_RES, S.DOM_RES_CORE, S.DOM_RES_CARD, S.DOM_ACC]
    assert dom == list(range(1, 11))
    assert "(what as u32 & 15) << 28 | (row & 255) << 20 | (card & 15) << 16 | core & 0xFFFF" in text
    assert [int(x) for x in re.search(r"HALVING: \[u32; 256\] = \[([^\]]*)\]", text)[1].replace("\n", "").split(",") if x.strip()] == S.T1
    assert int(re.search(r"const LN2: u64 = (\d+)", text)[1]) == S.LN2_Q31 and not re.search(r"\bunsafe\b", text)
