// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 sampled speculative control (N23), one core, scalar work in L1. Runs right after N22's spec_ctl program of the
// same unit (which did the greedy work for every lane) and overrides the sampled lanes (sp[l].mode != 0):
//
// mode 0 ACCEPT (after spec_ctl accept): per sampled lane, the rejection test of drafts d_1..d_K against the verify
//   rows: accept d_{r+1} iff u32 * Wq * Sp < 2^32 * Wp * Sq (u32 = hash32(seed, p + r + 1, tag(ACC, r)); Wp, Sp
//   from the gathered verify stats row l*R + r; Wq, Sq from qbuf slot l*K + r, or the point mass when the slot is not
//   valid); a_l = the accepted count. Writes abuf / record a_l, record rows l*R + r = d_{r+1} (r < a_l), the one-hot,
//   the chain position p + a + 1 and (EMB) idx_d. The token of row a_l is written by FINAL.
// mode 1 PICK (after spec_ctl pick): per sampled lane, the draft = the card pick of the gathered head_sample rows (row
//   l; card c with probability S_c / sum S, tag(DRF, 0), token position = chain position now + 1); drafts / record /
//   (EMB) idx_c, idx_v as spec_ctl's pick, and qbuf slot l*K + n = [1, S lo, S hi, W(token), row max bits].
// mode 2 FINAL (after the residual draw): per sampled lane, the token of row a_l: a_l == K the bonus draw (verify
//   stats row l*R + K, tag(TGT, K), position p + K + 1); else the residual draw (rows l of res, tag(RES, 0),
//   p + a + 1), or (zero residual mass, a quantization corner) the row's target draw. Record row l*R + a, (EMB) idx_d
//   row l*R + a and idx_v row l*R.
// N45: draw keys carry the row within the lane (r / K / 0), never the lane (tt/sampling.py key_row): a request draws
//   the same on any lane and alone (the B=1 decoder); lane 0's keys are the pre-N45 ones.
// Compile-time: 0 B, 1 R, 2 K, 3 TP, 4 EMB. Runtime: 0 mode, 1 stats (ACCEPT / FINAL: verify stats; PICK: sample
//   rows), 2 pair (PICK: the draft pairs), 3 res (FINAL), 4 sp, 5 qbuf, 6 drafts, 7 abuf, 8 rec, then per lane l at
//   9 + 4l: p (int32), one-hot tile, chain pos tile, chain int32 position; EMB: idx_d, idx_c, idx_v; then qbase (N45b:
//   the qbuf slot of lane 0's draft 0; lane l's B=1 decoder shares the two-lane decoder's lane-major slots at l * K).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "../../kernels/samp.h"

namespace {
constexpr uint32_t B = get_compile_time_arg_val(0);
constexpr uint32_t R = get_compile_time_arg_val(1);
constexpr uint32_t K = get_compile_time_arg_val(2);
constexpr uint32_t TP = get_compile_time_arg_val(3);
constexpr uint32_t EMB = get_compile_time_arg_val(4);
constexpr uint32_t A_EMB = 9 + 4 * B;
constexpr uint32_t A_QB = A_EMB + (EMB ? 3 : 0);
constexpr uint32_t face = 1024, small = 64;
constexpr uint32_t o_st = 0, o_pr = o_st + TP * face, o_rs = o_pr + TP * face, o_sp = o_rs + TP * face;
constexpr uint32_t o_qb = o_sp + 256, o_dr = o_qb + 256, o_ab = o_dr + 128, o_rec = o_ab + 128, o_oh = o_rec + 256;
constexpr uint32_t o_pf = o_oh + face, o_pi = o_pf + small, o_p = o_pi + small, o_id = o_p + small, o_ic = o_id + small;
constexpr uint32_t o_iv = o_ic + small;

inline volatile tt_l1_ptr uint32_t* w(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint64_t dram(uint32_t addr, uint32_t page_size) {
    const InterleavedAddrGen<true> g = {.bank_base_address = addr, .page_size = page_size};
    return g.get_noc_addr(0);
}
inline void read_pages(uint32_t addr, uint32_t l1) {
    const InterleavedAddrGen<true> P = {.bank_base_address = addr, .page_size = 4096};
    for (uint32_t c = 0; c < TP; ++c) {
        noc_async_read(P.get_noc_addr(c), l1 + c * face, face);
    }
}
// sum over cards of the (lo24, hi) integer pair in columns col, col + 1 of row `row`
inline uint64_t isum(uint32_t l1, uint32_t row, uint32_t col) {
    uint64_t s = 0;
    for (uint32_t c = 0; c < TP; ++c) {
        volatile tt_l1_ptr uint32_t* p = w(l1 + c * face + row * 64);
        s += static_cast<uint64_t>(samp::f2u(p[col])) | (static_cast<uint64_t>(samp::f2u(p[col + 1])) << 24);
    }
    return s;
}
// card pick of row `row` of the gathered rows at l1: the token, and (out) the winning card's W(token)
inline uint32_t merge(uint32_t l1, uint32_t row, uint32_t s0, uint32_t s1, uint32_t pos, uint32_t tg, uint32_t* wt) {
    const uint64_t S = isum(l1, row, 2);
    const uint64_t U = samp::draw(s0, s1, pos, tg, S);
    uint64_t cum = 0;
    uint32_t pick = TP - 1;
    for (uint32_t c = 0; c < TP; ++c) {
        volatile tt_l1_ptr uint32_t* p = w(l1 + c * face + row * 64);
        cum += static_cast<uint64_t>(samp::f2u(p[2])) | (static_cast<uint64_t>(samp::f2u(p[3])) << 24);
        if (cum > U) {
            pick = c;
            break;
        }
    }
    volatile tt_l1_ptr uint32_t* p = w(l1 + pick * face + row * 64);
    if (wt) {
        *wt = samp::f2u(p[4]) | (samp::f2u(p[5]) << 24);
    }
    return samp::f2u(p[1]);
}
inline void write_pos(uint32_t l1, uint32_t pf_addr, uint32_t pi_addr, uint32_t v) {
    volatile tt_l1_ptr uint32_t* pf = w(l1 + o_pf);
    volatile tt_l1_ptr uint32_t* pi = w(l1 + o_pi);
    for (uint32_t i = 0; i < small / 4; ++i) {
        pf[i] = 0;
        pi[i] = 0;
    }
    pf[0] = samp::u2f(v);
    pi[0] = v;
    noc_async_write(l1 + o_pf, dram(pf_addr, 4096), small);
    noc_async_write(l1 + o_pi, dram(pi_addr, 4), small);
    noc_async_write_barrier();
}
inline uint32_t read_word(uint32_t l1, uint32_t addr) {
    noc_async_read(dram(addr, 4), l1 + o_p, small);
    noc_async_read_barrier();
    return w(l1 + o_p)[0];
}
}  // namespace

void kernel_main() {
    const uint32_t mode = get_arg_val<uint32_t>(0);
    const uint32_t l1 = CircularBuffer(0).get_write_ptr();
    const uint32_t a_qb = get_arg_val<uint32_t>(5), a_dr = get_arg_val<uint32_t>(6), a_ab = get_arg_val<uint32_t>(7);
    const uint32_t a_rec = get_arg_val<uint32_t>(8);
    const uint32_t qbase = get_arg_val<uint32_t>(A_QB);
    read_pages(get_arg_val<uint32_t>(1), l1 + o_st);
    if (mode == 1) {
        read_pages(get_arg_val<uint32_t>(2), l1 + o_pr);
    }
    if (mode == 2) {
        read_pages(get_arg_val<uint32_t>(3), l1 + o_rs);
    }
    noc_async_read(dram(get_arg_val<uint32_t>(4), 4), l1 + o_sp, 256);
    noc_async_read(dram(a_qb, 4), l1 + o_qb, 256);
    noc_async_read(dram(a_dr, 128), l1 + o_dr, 128);
    noc_async_read(dram(a_ab, 128), l1 + o_ab, 128);
    noc_async_read(dram(a_rec, 256), l1 + o_rec, 256);
    if constexpr (EMB) {
        noc_async_read(dram(get_arg_val<uint32_t>(A_EMB), 4), l1 + o_id, small);
        noc_async_read(dram(get_arg_val<uint32_t>(A_EMB + 2), 4), l1 + o_iv, small);
        noc_async_read(dram(get_arg_val<uint32_t>(A_EMB + 1), 4), l1 + o_ic, small);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* dr = w(l1 + o_dr);
    volatile tt_l1_ptr uint32_t* rc = w(l1 + o_rec);
    volatile tt_l1_ptr uint32_t* ab = w(l1 + o_ab);
    volatile tt_l1_ptr uint32_t* qb = w(l1 + o_qb);
    volatile tt_l1_ptr uint32_t* id = w(l1 + o_id);
    volatile tt_l1_ptr uint32_t* ic = w(l1 + o_ic);
    volatile tt_l1_ptr uint32_t* iv = w(l1 + o_iv);
    bool any = false;
    for (uint32_t l = 0; l < B; ++l) {
        volatile tt_l1_ptr uint32_t* sp = w(l1 + o_sp + l * 64);
        if (!sp[0]) {
            continue;
        }
        any = true;
        const uint32_t s0 = sp[5], s1 = sp[6];
        if (mode == 0) {
            const uint32_t p = read_word(l1, get_arg_val<uint32_t>(9 + 4 * l));
            uint32_t a = 0;
            for (; a < K; ++a) {
                const uint32_t row = l * R + a;
                const uint64_t Sp = isum(l1 + o_st, row, 2);
                const uint32_t Wp = static_cast<uint32_t>(isum(l1 + o_st, row, 6));
                volatile tt_l1_ptr uint32_t* q = qb + (qbase + l * K + a) * 8;
                const uint64_t Sq = q[0] ? (static_cast<uint64_t>(q[1]) | (static_cast<uint64_t>(q[2]) << 32)) : 0;
                const uint32_t Wq = q[0] ? q[3] : 0;
                const uint32_t u = samp::hash32(s0, s1, p + a + 1, samp::tag(samp::DOM_ACC, a, 0, 0));
                if (!(Wp > 0 && samp::accept(u, Wp, Sp, Wq, Sq))) {
                    break;
                }
            }
            for (uint32_t r = 0; r < R; ++r) {
                rc[l * R + r] = r < a ? dr[l * K + r] : 0;
                if constexpr (EMB) {
                    id[l * R + r] = rc[l * R + r];
                }
            }
            ab[l] = a;
            rc[32 + l] = a;
            volatile tt_l1_ptr uint32_t* oh = w(l1 + o_oh);
            for (uint32_t i = 0; i < face / 4; ++i) {
                oh[i] = 0;
            }
            oh[(l * R + a) * 16] = 0x3f800000u;
            noc_async_write(l1 + o_oh, dram(get_arg_val<uint32_t>(10 + 4 * l), 4096), face);
            noc_async_write_barrier();
            write_pos(l1, get_arg_val<uint32_t>(11 + 4 * l), get_arg_val<uint32_t>(12 + 4 * l), p + a + 1);
        } else if (mode == 1) {
            const uint32_t n = dr[31] - 1;  // spec_ctl's pick already counted this pick
            const uint32_t cp = read_word(l1, get_arg_val<uint32_t>(12 + 4 * l));
            uint32_t wt = 0;
            const uint32_t t = merge(l1 + o_st, l, s0, s1, cp + 1, samp::tag(samp::DOM_DRF, 0, 0, 0), &wt);
            // the row max of the draft pair (the draft law's m)
            int32_t best = 0;
            uint32_t mb = 0;
            for (uint32_t c = 0; c < TP; ++c) {
                const uint32_t b = w(l1 + o_pr + c * face + l * 64)[0];
                if (c == 0 || samp::key_of(b) > best) {
                    best = samp::key_of(b);
                    mb = b;
                }
            }
            if (n < K) {
                dr[l * K + n] = t;
                rc[48 + l * K + n] = t;
                const uint64_t S = isum(l1 + o_st, l, 2);
                volatile tt_l1_ptr uint32_t* q = qb + (qbase + l * K + n) * 8;
                q[0] = 1;
                q[1] = static_cast<uint32_t>(S);
                q[2] = static_cast<uint32_t>(S >> 32);
                q[3] = wt;
                q[4] = mb;
                if constexpr (EMB) {
                    iv[l * R + 1 + n] = t;
                }
            }
            if constexpr (EMB) {
                ic[l] = t;
            }
        } else {
            const uint32_t p = read_word(l1, get_arg_val<uint32_t>(9 + 4 * l));
            const uint32_t a = ab[l];
            uint32_t t;
            if (a >= K) {
                t = merge(l1 + o_st, l * R + K, s0, s1, p + K + 1, samp::tag(samp::DOM_TGT, K, 0, 0), nullptr);
            } else if (isum(l1 + o_rs, l, 2) == 0) {
                t = merge(l1 + o_st, l * R + a, s0, s1, p + a + 1, samp::tag(samp::DOM_TGT, a, 0, 0), nullptr);
            } else {
                t = merge(l1 + o_rs, l, s0, s1, p + a + 1, samp::tag(samp::DOM_RES, 0, 0, 0), nullptr);
            }
            rc[l * R + a] = t;
            if constexpr (EMB) {
                id[l * R + a] = t;
                iv[l * R] = t;
            }
        }
    }
    if (!any) {
        return;
    }
    if (mode == 0) {
        noc_async_write(l1 + o_ab, dram(a_ab, 128), 128);
    }
    if (mode == 1) {
        noc_async_write(l1 + o_dr, dram(a_dr, 128), 128);
        noc_async_write(l1 + o_qb, dram(a_qb, 4), 256);
    }
    noc_async_write(l1 + o_rec, dram(a_rec, 256), 256);
    if constexpr (EMB) {
        noc_async_write(l1 + o_id, dram(get_arg_val<uint32_t>(A_EMB), 4), small);
        noc_async_write(l1 + o_ic, dram(get_arg_val<uint32_t>(A_EMB + 1), 4), small);
        noc_async_write(l1 + o_iv, dram(get_arg_val<uint32_t>(A_EMB + 2), 4), small);
    }
    noc_async_write_barrier();
}
