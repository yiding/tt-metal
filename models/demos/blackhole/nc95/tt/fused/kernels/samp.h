// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 sampling (N23) device helpers, the bit-exact twins of tt/sampling.py: counter hash (murmur3-32 of (seed lo,
// seed hi, token position, tag)), integer draws floor(r64 * S / 2^64), fp32 -> fixed point, the integer weight
// W = 2^29 * 2^(-(m - l) / T / ln 2) with the min_p cut, and 128-bit products for the accept test. Integer only (the
// babies' float is soft-float here).
#pragma once

#include <stdint.h>

namespace samp {

constexpr uint32_t WBITS = 29;
constexpr uint32_t LN2_Q31 = 1488522236u;
constexpr uint32_t DOM_TGT = 1, DOM_TGT_CORE = 2, DOM_TGT_CARD = 3;
constexpr uint32_t DOM_DRF = 4, DOM_DRF_CORE = 5, DOM_DRF_CARD = 6;
constexpr uint32_t DOM_RES = 7, DOM_RES_CORE = 8, DOM_RES_CARD = 9;
constexpr uint32_t DOM_ACC = 10;

// floor(2^31 * 2^(-i/256)), i = 0..255
constexpr uint32_t T1[256] = {
#include "samp_t1.inc"
};

inline uint32_t tag(uint32_t dom, uint32_t row, uint32_t card, uint32_t core) {
    return ((dom & 0xF) << 28) | ((row & 0xFF) << 20) | ((card & 0xF) << 16) | (core & 0xFFFF);
}

inline uint32_t rotl(uint32_t v, uint32_t s) { return (v << s) | (v >> (32 - s)); }
inline uint32_t mix(uint32_t h, uint32_t k) {
    k *= 0xCC9E2D51u;
    k = rotl(k, 15);
    k *= 0x1B873593u;
    h ^= k;
    h = rotl(h, 13);
    return h * 5 + 0xE6546B64u;
}
inline uint32_t fmix(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}
inline uint32_t hash32(uint32_t s0, uint32_t s1, uint32_t pos, uint32_t tg, uint32_t h0 = 0x2F6B1E35u) {
    uint32_t h = mix(h0, s0);
    h = mix(h, s1);
    h = mix(h, pos);
    h = mix(h, tg);
    return fmix(h ^ 16);
}
inline uint64_t hash64(uint32_t s0, uint32_t s1, uint32_t pos, uint32_t tg) {
    return (static_cast<uint64_t>(hash32(s0, s1, pos, tg, 0x2F6B1E35u)) << 32) | hash32(s0, s1, pos, tg, 0x6A09E667u);
}
// floor(r * S / 2^64)
inline uint64_t mulhi64(uint64_t r, uint64_t S) {
    const uint64_t r0 = r & 0xFFFFFFFFu, r1 = r >> 32, s0 = S & 0xFFFFFFFFu, s1 = S >> 32;
    const uint64_t lo = r0 * s0;
    const uint64_t m1 = r1 * s0, m2 = r0 * s1;
    const uint64_t mid = (lo >> 32) + (m1 & 0xFFFFFFFFu) + (m2 & 0xFFFFFFFFu);
    return r1 * s1 + (m1 >> 32) + (m2 >> 32) + (mid >> 32);
}
inline uint64_t draw(uint32_t s0, uint32_t s1, uint32_t pos, uint32_t tg, uint64_t S) {
    return mulhi64(hash64(s0, s1, pos, tg), S);
}

// floor(v * 2^20) of an fp32 bit pattern (denormals -> 0 / -1, clamped)
inline int64_t fx(uint32_t b) {
    const uint32_t neg = b >> 31;
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xFF);
    if ((b & 0x7FFFFFFFu) == 0) {
        return 0;
    }
    if (e == 0) {
        return neg ? -1 : 0;
    }
    const uint64_t M = (b & 0x7FFFFFu) | 0x800000u;
    int32_t sh = e - 130;
    if (sh >= 0) {
        if (sh > 38) {
            sh = 38;
        }
        const int64_t v = static_cast<int64_t>(M << sh);
        return neg ? -v : v;
    }
    int32_t dn = -sh;
    if (dn > 63) {
        dn = 63;
    }
    if (!neg) {
        return static_cast<int64_t>(M >> dn);
    }
    return -static_cast<int64_t>((M + (static_cast<uint64_t>(1) << dn) - 1) >> dn);
}

// order-preserving signed key of an fp32 bit pattern (-0 -> +0)
inline int32_t key_of(uint32_t b) {
    if (b == 0x80000000u) {
        b = 0;
    }
    return static_cast<int32_t>(b ^ ((static_cast<uint32_t>(static_cast<int32_t>(b) >> 31)) & 0x7fffffffu));
}

// fp32 bits <= v / 2^20 (round toward -inf), for the prefilter threshold
inline uint32_t fx_floor_f32(int64_t v) {
    if (v == 0) {
        return 0;
    }
    const uint32_t neg = v < 0;
    uint64_t a = neg ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    uint32_t n = 0;
    while (n < 64 && (a >> n)) {
        ++n;
    }
    // a in [2^(n-1), 2^n): keep 24 bits
    uint64_t m;
    int32_t e2;  // value = m * 2^(e2) / 2^20
    if (n > 24) {
        const uint32_t sh = n - 24;
        m = a >> sh;
        if (neg && (a & ((static_cast<uint64_t>(1) << sh) - 1))) {
            m += 1;  // magnitude up = value down
        }
        e2 = static_cast<int32_t>(sh);
    } else {
        m = a << (24 - n);
        e2 = -static_cast<int32_t>(24 - n);
    }
    if (m >> 24) {  // the round-up carried
        m >>= 1;
        e2 += 1;
    }
    const int32_t exp = e2 - 20 + 23 + 127;
    if (exp <= 0) {
        return neg ? 0x80800000u : 0;  // never: |v| >= 1 > 2^-126 * 2^20
    }
    return (neg << 31) | (static_cast<uint32_t>(exp) << 23) | static_cast<uint32_t>(m & 0x7FFFFFu);
}

struct Row {
    int64_t fxm;      // fx(global max)
    uint64_t dmax;    // largest kept fx difference
    uint32_t c, yth;  // log2(e)/T Q.27, min_p cut Q.24
    int32_t lkey;     // prefilter: key_of(l) < lkey -> W = 0
    void set(uint32_t mbits, uint32_t c_, uint32_t yth_, uint64_t dmax_) {
        fxm = fx(mbits);
        c = c_;
        yth = yth_;
        dmax = dmax_;
        lkey = key_of(fx_floor_f32(fxm - static_cast<int64_t>(dmax)));
    }
    // the integer weight of logit bits b (0: cut)
    inline uint32_t w(uint32_t b) const {
        if (((b >> 23) & 0xFF) == 0xFF) {
            return 0;
        }
        const int64_t d = fxm - fx(b);
        if (d < 0 || static_cast<uint64_t>(d) > dmax) {
            return 0;
        }
        const uint64_t y = (static_cast<uint64_t>(d) * c) >> 23;
        if (y > yth) {
            return 0;
        }
        const uint32_t n = static_cast<uint32_t>(y >> 24);
        const uint32_t f = static_cast<uint32_t>(y) & 0xFFFFFFu;
        const uint64_t z = (static_cast<uint64_t>(f & 0xFFFFu) * LN2_Q31) >> 24;
        const uint64_t t2 = (static_cast<uint64_t>(1) << 31) - z + ((z * z) >> 32);
        return static_cast<uint32_t>((static_cast<uint64_t>(T1[f >> 16]) * t2) >> (33 + n));
    }
    inline bool pass(uint32_t b) const { return key_of(b) >= lkey; }
};

// 128-bit products for the accept test
struct U128 {
    uint64_t hi, lo;
};
inline U128 mul64(uint64_t a, uint64_t b) {
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    return {p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (mid << 32) | (p00 & 0xFFFFFFFFu)};
}
// x * m for m < 2^32 (x * m < 2^128)
inline U128 mul_small(U128 x, uint32_t m) {
    const U128 lo = mul64(x.lo, m);
    return {x.hi * m + lo.hi, lo.lo};
}
inline U128 shl32(U128 x) { return {(x.hi << 32) | (x.lo >> 32), x.lo << 32}; }
inline bool lt(U128 a, U128 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }

// accept iff u32 * Wq * Sp < 2^32 * Wp * Sq (point mass: Wq = Sq = 0 -> u32 * Sp < 2^32 * Wp)
inline bool accept(uint32_t u, uint32_t wp, uint64_t sp, uint32_t wq, uint64_t sq) {
    if (sq == 0) {
        return lt(mul_small(mul64(sp, 1), u), shl32(U128{0, wp}));
    }
    return lt(mul_small(mul64(sp, wq), u), shl32(mul64(sq, wp)));
}

inline uint32_t bitlen(uint64_t x) {
    uint32_t n = 0;
    while (n < 64 && (x >> n)) {
        ++n;
    }
    return n;
}

// fp32 bits of a non-negative integer < 2^24 / the integer of such bits
inline uint32_t u2f(uint32_t v) {
    if (v == 0) {
        return 0;
    }
    uint32_t n = 31;
    while (!(v >> n)) {
        --n;
    }
    return ((n + 127) << 23) | ((v << (23 - n)) & 0x7fffffu);
}
inline uint32_t f2u(uint32_t b) {
    if ((b & 0x7fffffffu) == 0) {
        return 0;
    }
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xff) - 127;
    const uint32_t m = (b & 0x7fffffu) | 0x800000u;
    return e >= 23 ? m << (e - 23) : m >> (23 - e);
}

}  // namespace samp
