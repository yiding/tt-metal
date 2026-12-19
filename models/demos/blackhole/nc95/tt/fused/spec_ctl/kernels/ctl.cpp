// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 device-side speculative accept (N22), one core, scalar work in L1. Two modes (separate programs):
//
// mode 0 ACCEPT, after the verify head: per lane l, the target tokens tgt[l*R + r] = the pick of the all-gathered
//   head pairs (card c's [max, index] pair in page c; the larger maximum wins, the lower card on ties, -0 == +0:
//   NC95Device.pick_top1), a_l = the number of leading drafts equal to tgt (drafts[l*k + j], device buffer);
//   writes a_l (abuf word l), the lane's one-hot tile (1.0 at row l*R + a_l of a [*, 1] fp32 tile, face 0 rewritten),
//   the chain position p_l + a_l + 1 (fp32 pos tile element 0 and int32 position; p_l = the verify's row-0 int32
//   position), the record (tgt in words 0.., a_l in word 32 + l) and resets the pick counter (drafts word 31).
// mode 1 PICK, after a draft / chain head: lane l's token d_l = the pick of pair row l; drafts[l*k + n] = d_l and
//   record word 48 + l*k + n with n = the pick counter, which is then incremented; with bump the lane's chain
//   positions advance by one.
//
// EMB (stage 2, the device embedding): the token ids for the device embedding lookups are written too: the accept
//   writes idx_d (the draft rows: tgt) and idx_v word l*R (the next verify's row 0: tgt[l*R + a_l]), a pick writes
//   idx_c word l (the next chain row) and idx_v word l*R + 1 + n;
// mode 2 ADVANCE (EMB): the verify positions of the next step, p_l + a_l + 1 + r (fp32 pos tile rows, int32 rows).
//
// Exact: integer and bit-pattern work only (the index is an fp32 integer < 2^24).
// Compile-time args: 0 B (lanes), 1 R (rows per lane), 2 k (drafts per lane), 3 tp (cards in the pair), 4 EMB.
// Runtime args: 0 mode, 1 pair, 2 drafts, 3 abuf, 4 record, 5 bump, then per lane l: 6+4l p (int32 [1]), 7+4l one-hot
// tile, 8+4l chain pos tile, 9+4l chain int32 position; with EMB then idx_d, idx_c, idx_v and per lane the verify pos
// tile and its R int32 positions.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t B = get_compile_time_arg_val(0);
constexpr uint32_t R = get_compile_time_arg_val(1);
constexpr uint32_t K = get_compile_time_arg_val(2);
constexpr uint32_t TP = get_compile_time_arg_val(3);
constexpr uint32_t EMB = get_compile_time_arg_val(4);
constexpr uint32_t A_EMB = 6 + 4 * B;  // first EMB runtime arg
constexpr uint32_t cb_buf = 0;
constexpr uint32_t face = 1024, small = 64;
// L1 scratch layout (bytes)
constexpr uint32_t o_pair = 0;                     // TP x face 0 of the pair tile
constexpr uint32_t o_drafts = o_pair + TP * face;  // 128 bytes (32 words)
constexpr uint32_t o_rec = o_drafts + 128;         // 256 bytes (64 words)
constexpr uint32_t o_abuf = o_rec + 256;           // 128 bytes
constexpr uint32_t o_oh = o_abuf + 128;            // face 0 of the one-hot tile
constexpr uint32_t o_pf = o_oh + face;             // 64 bytes: pos tile row 0
constexpr uint32_t o_pi = o_pf + small;            // 64 bytes: int32 position
constexpr uint32_t o_p = o_pi + small;             // 64 bytes: p read
constexpr uint32_t o_id = o_p + small;             // 64 bytes: idx_d
constexpr uint32_t o_ic = o_id + small;            // 64 bytes: idx_c
constexpr uint32_t o_iv = o_ic + small;            // 64 bytes: idx_v

inline int32_t key_of(uint32_t b) {
    if (b == 0x80000000u) {
        b = 0;
    }
    return static_cast<int32_t>(b ^ ((static_cast<uint32_t>(static_cast<int32_t>(b) >> 31)) & 0x7fffffffu));
}
// fp32 bits of a non-negative integer < 2^24 -> the integer
inline uint32_t f2u(uint32_t b) {
    if ((b & 0x7fffffffu) == 0) {
        return 0;
    }
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xff) - 127;
    const uint32_t m = (b & 0x7fffffu) | 0x800000u;
    return e >= 23 ? m << (e - 23) : m >> (23 - e);
}
// integer < 2^24 -> fp32 bits (exact)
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
inline volatile tt_l1_ptr uint32_t* w(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint64_t dram(uint32_t addr, uint32_t page_size) {
    const InterleavedAddrGen<true> g = {.bank_base_address = addr, .page_size = page_size};
    return g.get_noc_addr(0);
}
// the token of pair row `row` (pages: card c at l1 + c * face; row r col 0/1 at r * 64 + 0 / 4 within face 0)
inline uint32_t pick(uint32_t l1, uint32_t row) {
    int32_t best = 0;
    uint32_t idx = 0;
    for (uint32_t c = 0; c < TP; ++c) {
        volatile tt_l1_ptr uint32_t* p = w(l1 + c * face + row * 64);
        const int32_t kk = key_of(p[0]);
        if (c == 0 || kk > best) {
            best = kk;
            idx = p[1];
        }
    }
    return f2u(idx);
}
inline void write_pos(uint32_t l1, uint32_t pf_addr, uint32_t pi_addr, uint32_t v) {
    volatile tt_l1_ptr uint32_t* pf = w(l1 + o_pf);
    volatile tt_l1_ptr uint32_t* pi = w(l1 + o_pi);
    for (uint32_t i = 0; i < small / 4; ++i) {
        pf[i] = 0;
        pi[i] = 0;
    }
    pf[0] = u2f(v);
    pi[0] = v;
    noc_async_write(l1 + o_pf, dram(pf_addr, 4096), small);
    noc_async_write(l1 + o_pi, dram(pi_addr, 4), small);
    noc_async_write_barrier();
}
}  // namespace

void kernel_main() {
    const uint32_t mode = get_arg_val<uint32_t>(0);
    const uint32_t pair = get_arg_val<uint32_t>(1);
    const uint32_t drafts = get_arg_val<uint32_t>(2);
    const uint32_t abuf = get_arg_val<uint32_t>(3);
    const uint32_t rec = get_arg_val<uint32_t>(4);
    const uint32_t bump = get_arg_val<uint32_t>(5);
    const uint32_t l1 = CircularBuffer(cb_buf).get_write_ptr();
    if (mode != 2) {
        const InterleavedAddrGen<true> P = {.bank_base_address = pair, .page_size = 4096};
        for (uint32_t c = 0; c < TP; ++c) {
            noc_async_read(P.get_noc_addr(c), l1 + o_pair + c * face, face);
        }
    }
    if (mode != 2) {
        noc_async_read(dram(drafts, 128), l1 + o_drafts, 128);
        noc_async_read(dram(rec, 256), l1 + o_rec, 256);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* dr = w(l1 + o_drafts);
    volatile tt_l1_ptr uint32_t* rc = w(l1 + o_rec);
    if (mode == 0) {
        volatile tt_l1_ptr uint32_t* ab = w(l1 + o_abuf);
        for (uint32_t i = 0; i < 32; ++i) {
            ab[i] = 0;
        }
        for (uint32_t l = 0; l < B; ++l) {
            uint32_t a = 0;
            bool run = true;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t t = pick(l1 + o_pair, l * R + r);
                rc[l * R + r] = t;
                if (run && r < K && dr[l * K + r] == t) {
                    ++a;
                } else {
                    run = false;
                }
            }
            ab[l] = a;
            rc[32 + l] = a;
            // one-hot: face 0 of the lane's tile
            volatile tt_l1_ptr uint32_t* oh = w(l1 + o_oh);
            for (uint32_t i = 0; i < face / 4; ++i) {
                oh[i] = 0;
            }
            oh[(l * R + a) * 16] = 0x3f800000u;
            noc_async_write(l1 + o_oh, dram(get_arg_val<uint32_t>(7 + 4 * l), 4096), face);
            // p_l: the verify's row-0 position
            noc_async_read(dram(get_arg_val<uint32_t>(6 + 4 * l), 4), l1 + o_p, small);
            noc_async_read_barrier();
            noc_async_write_barrier();
            const uint32_t p = w(l1 + o_p)[0];
            write_pos(l1, get_arg_val<uint32_t>(8 + 4 * l), get_arg_val<uint32_t>(9 + 4 * l), p + a + 1);
        }
        dr[31] = 0;
        noc_async_write(l1 + o_abuf, dram(abuf, 128), 128);
        if constexpr (EMB) {
            volatile tt_l1_ptr uint32_t* id = w(l1 + o_id);
            volatile tt_l1_ptr uint32_t* iv = w(l1 + o_iv);
            for (uint32_t i = 0; i < small / 4; ++i) {
                id[i] = 0;
                iv[i] = 0;
            }
            for (uint32_t i = 0; i < B * R; ++i) {
                id[i] = rc[i];
            }
            for (uint32_t l = 0; l < B; ++l) {
                iv[l * R] = rc[l * R + ab[l]];
            }
            noc_async_write(l1 + o_id, dram(get_arg_val<uint32_t>(A_EMB), 4), small);
            noc_async_write(l1 + o_iv, dram(get_arg_val<uint32_t>(A_EMB + 2), 4), small);
        }
    } else if (mode == 2) {
        // ADVANCE: the next verify positions p_l + a_l + 1 + r
        noc_async_read(dram(abuf, 128), l1 + o_abuf, 128);
        noc_async_read_barrier();
        for (uint32_t l = 0; l < B; ++l) {
            noc_async_read(dram(get_arg_val<uint32_t>(6 + 4 * l), 4), l1 + o_p, small);
            noc_async_read_barrier();
            const uint32_t q = w(l1 + o_p)[0] + w(l1 + o_abuf)[l] + 1;
            const uint32_t base = A_EMB + 3 + l * (1 + R);
            volatile tt_l1_ptr uint32_t* pt = w(l1 + o_oh);  // face 0 of the pos tile
            for (uint32_t i = 0; i < face / 4; ++i) {
                pt[i] = 0;
            }
            for (uint32_t r = 0; r < R; ++r) {
                pt[r * 16] = u2f(q + r);
            }
            noc_async_write(l1 + o_oh, dram(get_arg_val<uint32_t>(base), 4096), face);
            for (uint32_t r = 0; r < R; ++r) {
                volatile tt_l1_ptr uint32_t* pi = w(l1 + o_pi + 0);
                noc_async_write_barrier();
                for (uint32_t i = 0; i < small / 4; ++i) {
                    pi[i] = 0;
                }
                pi[0] = q + r;
                noc_async_write(l1 + o_pi, dram(get_arg_val<uint32_t>(base + 1 + r), 4), small);
            }
            noc_async_write_barrier();
        }
        return;
    } else {
        const uint32_t n = dr[31];
        volatile tt_l1_ptr uint32_t* ic = w(l1 + o_ic);
        volatile tt_l1_ptr uint32_t* iv = w(l1 + o_iv);
        if constexpr (EMB) {
            noc_async_read(dram(get_arg_val<uint32_t>(A_EMB + 2), 4), l1 + o_iv, small);
            noc_async_read_barrier();
            for (uint32_t i = 0; i < small / 4; ++i) {
                ic[i] = 0;
            }
        }
        for (uint32_t l = 0; l < B; ++l) {
            const uint32_t t = pick(l1 + o_pair, l);
            if (n < K) {
                dr[l * K + n] = t;
                rc[48 + l * K + n] = t;
                if constexpr (EMB) {
                    iv[l * R + 1 + n] = t;
                }
            }
            if constexpr (EMB) {
                ic[l] = t;
            }
            if (bump) {
                noc_async_read(dram(get_arg_val<uint32_t>(9 + 4 * l), 4), l1 + o_p, small);
                noc_async_read_barrier();
                write_pos(l1, get_arg_val<uint32_t>(8 + 4 * l), get_arg_val<uint32_t>(9 + 4 * l), w(l1 + o_p)[0] + 1);
            }
        }
        dr[31] = n + 1;
        if constexpr (EMB) {
            noc_async_write(l1 + o_ic, dram(get_arg_val<uint32_t>(A_EMB + 1), 4), small);
            noc_async_write(l1 + o_iv, dram(get_arg_val<uint32_t>(A_EMB + 2), 4), small);
        }
    }
    noc_async_write(l1 + o_drafts, dram(drafts, 128), 128);
    noc_async_write(l1 + o_rec, dram(rec, 256), 256);
    noc_async_write_barrier();
}
