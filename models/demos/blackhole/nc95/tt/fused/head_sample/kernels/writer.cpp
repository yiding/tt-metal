// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 head sample (N23), writer: the integer-weight draw of tt/sampling.py over this core's columns, the owner's
// core pick, and the per-card stats tile. Bit-exact twin of sampling.card_draw / residual_weights.
//   MODE 0 (rows): output row t = lg row t, lane l = t / R, r = t % R, lane params sp[l]; the global max m = the larger
//     of the gathered greedy pairs' row t; token position = pos[l] + r + 1 (POSM 0) or pos[l] + (n == 0 ? 1 : 2)
//     (POSM 1: drafts; n = the pick counter, drafts word 31). Probe (PROBE): the weight of draft drafts[l*K + r].
//     QC: the row is also copied to qcache row l*K + n (the draft law, for a later residual).
//   MODE 1 (residual): output row l: lane l's rejection row a = abuf[l] < K: R_t = max(0, Wp*A - Wq*B) >> sh with
//     the target row (max = gathered pair row l*R + a, Sp = the gathered stats row l*R + a) and the draft row (max,
//     Sq, valid = qbuf slot l*K + a; not valid = point mass on d = drafts[l*K + a]: R_t = Wp_t, t != d).
// Per row each core draws its local column with U = floor(hash64(seed, pos, tag(DOM_*_CORE, krow, card, core)) * S /
// 2^64) (column order), core 0 picks a core (tag(DOM_*_CARD, krow, card); the card merge itself is DOM_* in spec_ctl / host) and writes face 0 row o of the fp32 output:
// col 1 token (global), 2/3 S lo24 / hi, 4/5 W(token) lo24 / hi, 6/7 W(probe) lo24 / hi (integers as fp32).
// N45: krow = the key row, the row within the lane (MODE 0: r = t % R; MODE 1: 0), never the lane (tt/sampling.py
// key_row): a request draws the same on any lane and alone; lane 0's keys are the pre-N45 ones.
// Compile-time: 0 MODE, 1 T, 2 B, 3 R, 4 K, 5 batch, 6 cores, 7 TP, 8 Vc, 9 DOMK (0 tgt / 1 drf), 10 POSM, 11 PROBE,
//   12 QC; TensorAccessorArgs of out, qc.
// Runtime: 0 out, 1 qc, 2 g0, 3 ng, 4 core index, 5-8 owner NoC (NoC 0 x, y, NoC 1 x, y), 9 sem, 10 sp, 11 pair,
//   12 drafts, 13 vocab_ar, 14 abuf, 15 qbuf, 16 stats, 17 + l: lane l's int32 position tensor, 17 + B: qbase (N45b:
//   qbuf slot / qcache row of lane 0's draft 0; lane l's B=1 decoder uses the shared lane-major laws at l * K).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "../../kernels/samp.h"
#if defined(SAMP_LOOP)
#include "../../kernels/samp_scan.h"
#endif

// I3 stage A (defines; without them the kernel is the pre-I3 one):
//   SAMP_LIST = L: pass 1 keeps the first L (column, weight) pairs of non-zero weight per output row in cb_ls; pass 2
//     walks them and rescans the slice only past the last listed column (the draw falls beyond a full list).
//   SAMP_LOOP: pass 1 skips blocks of 8 logits below the row's cut with one compare each (samp_scan.h).
//   With either, a row with SAMP_CAP kept columns in this slice is dense and goes on with the pre-I3 scan.
//   SAMP_ZONES: profiler zones (measurement only; NX1 added s-all, s-lwait (the reader's next batch) and s-mwait (the
//     owner waiting for the other cores); every invocation on one line).
#if defined(SAMP_LIST)
#define SAMP_CAP SAMP_LIST
#else
#define SAMP_CAP 64
#endif
#if defined(SAMP_LOOP)
#define SAMP_STEP 8
#else
#define SAMP_STEP 16
#endif
#if defined(SAMP_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define SZB(name) { DeviceZoneScopedN(name);
#define SZE }
#define SZONE(name) DeviceZoneScopedN(name);
#else
#define SZB(name)
#define SZE
#define SZONE(name)
#endif

namespace {
constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t T = get_compile_time_arg_val(1);
constexpr uint32_t B = get_compile_time_arg_val(2);
constexpr uint32_t R = get_compile_time_arg_val(3);
constexpr uint32_t K = get_compile_time_arg_val(4);
constexpr uint32_t batch = get_compile_time_arg_val(5);
constexpr uint32_t cores = get_compile_time_arg_val(6);
constexpr uint32_t TP = get_compile_time_arg_val(7);
constexpr uint32_t Vc = get_compile_time_arg_val(8);
constexpr uint32_t DOMK = get_compile_time_arg_val(9);
constexpr uint32_t POSM = get_compile_time_arg_val(10);
constexpr uint32_t PROBE = get_compile_time_arg_val(11);
constexpr uint32_t QC = get_compile_time_arg_val(12);
constexpr uint32_t V = MODE == 0 ? T : 2 * B;  // rows per page (reader)
constexpr uint32_t O = MODE == 0 ? T : B;      // output rows
constexpr uint32_t page_words = V * 32;
constexpr uint32_t cb_lg = 0, cb_part = 1, cb_out = 2, cb_rd = 4;
#if defined(SAMP_LIST)
constexpr uint32_t cb_ls = 6;
#endif
constexpr uint32_t slot_words = 8 * O;  // per output row: S lo, S hi, t, Wt, Wprobe
constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t DC = MODE == 1 ? samp::DOM_RES_CORE : (DOMK ? samp::DOM_DRF_CORE : samp::DOM_TGT_CORE);
constexpr uint32_t DCARD = MODE == 1 ? samp::DOM_RES_CARD : (DOMK ? samp::DOM_DRF_CARD : samp::DOM_TGT_CARD);
// L1 scratch (cb_rd) layout, bytes
constexpr uint32_t o_sp = 0, o_dr = 256, o_ab = 384, o_qb = 512, o_pos = 768, o_ar = 1024, o_pair = 1280;
constexpr uint32_t o_st = o_pair + TP * 1024;

inline volatile tt_l1_ptr uint32_t* w(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint64_t dram(uint32_t addr, uint32_t page_size) {
    const InterleavedAddrGen<true> g = {.bank_base_address = addr, .page_size = page_size};
    return g.get_noc_addr(0);
}

struct OutRow {
    uint32_t on;          // sampled row
    samp::Row p, q;       // target row (both modes), draft row (MODE 1)
    uint32_t s0, s1, pos, row;  // row: the key row (N45: within the lane)
    uint32_t probe;       // local probe column or NONE
    uint32_t pm, d;       // MODE 1: point mass, local draft column (NONE: not on this card)
    uint64_t A, Bv;
    uint32_t sh;
    uint64_t S;
    uint32_t wprobe, t, wt;
};

inline uint32_t pair_max(uint32_t sc, uint32_t row) {
    int32_t best = 0;
    uint32_t bits = 0;
    for (uint32_t c = 0; c < TP; ++c) {
        const uint32_t b = w(sc + o_pair + c * 1024)[row * 16];
        const int32_t k = samp::key_of(b);
        if (c == 0 || k > best) {
            best = k;
            bits = b;
        }
    }
    return bits;
}
inline uint64_t stats_S(uint32_t sc, uint32_t row) {
    uint64_t s = 0;
    for (uint32_t c = 0; c < TP; ++c) {
        volatile tt_l1_ptr uint32_t* p = w(sc + o_st + c * 1024 + row * 64);
        s += static_cast<uint64_t>(samp::f2u(p[2])) | (static_cast<uint64_t>(samp::f2u(p[3])) << 24);
    }
    return s;
}

// weight of element (vrow, word) for output row o; MODE 1: the residual weight
inline uint32_t weight(const OutRow& r, volatile tt_l1_ptr uint32_t* pg, uint32_t o, uint32_t off, uint32_t col) {
    if constexpr (MODE == 0) {
        const uint32_t b = pg[o * 16 + off];
        if (!r.p.pass(b)) {
            return 0;
        }
        return r.p.w(b);
    } else {
        const uint32_t b = pg[(2 * o) * 16 + off];
        if (!r.p.pass(b)) {
            return 0;
        }
        const uint32_t wp = r.p.w(b);
        if (wp == 0) {
            return 0;
        }
        if (r.pm) {
            return col == r.d ? 0 : wp;
        }
        const uint32_t wq = r.q.w(pg[(2 * o + 1) * 16 + off]);
        const int64_t v = static_cast<int64_t>(static_cast<uint64_t>(wp) * r.A) - static_cast<int64_t>(static_cast<uint64_t>(wq) * r.Bv);
        return v > 0 ? static_cast<uint32_t>(static_cast<uint64_t>(v) >> r.sh) : 0;
    }
}
}  // namespace

void kernel_main() {
    SZONE("s-all")
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t qc_addr = get_arg_val<uint32_t>(1);
    const uint32_t g0 = get_arg_val<uint32_t>(2);
    const uint32_t ng = get_arg_val<uint32_t>(3);
    const uint32_t me = get_arg_val<uint32_t>(4);
    const uint32_t owner_x = get_arg_val<uint32_t>(5 + 2 * noc_index), owner_y = get_arg_val<uint32_t>(6 + 2 * noc_index);
    const uint32_t sem = get_arg_val<uint32_t>(9);
    const uint32_t qbase = get_arg_val<uint32_t>(17 + B);
    constexpr auto out_args = TensorAccessorArgs<13>();
    constexpr auto qc_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto OUT = TensorAccessor(out_args, out_addr);
    const auto QCW = TensorAccessor(qc_args, qc_addr);

    // ---- small inputs
    const uint32_t sc = CircularBuffer(cb_rd).get_write_ptr();
    noc_async_read(dram(get_arg_val<uint32_t>(10), 4), sc + o_sp, 256);
    noc_async_read(dram(get_arg_val<uint32_t>(12), 4), sc + o_dr, 128);
    noc_async_read(dram(get_arg_val<uint32_t>(13), 4096), sc + o_ar, 64);
    {
        const InterleavedAddrGen<true> P = {.bank_base_address = get_arg_val<uint32_t>(11), .page_size = 4096};
        for (uint32_t c = 0; c < TP; ++c) {
            noc_async_read(P.get_noc_addr(c), sc + o_pair + c * 1024, 1024);
        }
    }
    for (uint32_t l = 0; l < B; ++l) {
        noc_async_read(dram(get_arg_val<uint32_t>(17 + l), 4), sc + o_pos + l * 64, 64);
    }
    if constexpr (MODE == 1) {
        noc_async_read(dram(get_arg_val<uint32_t>(14), 4), sc + o_ab, 128);
        noc_async_read(dram(get_arg_val<uint32_t>(15), 4), sc + o_qb, 256);
        const InterleavedAddrGen<true> S = {.bank_base_address = get_arg_val<uint32_t>(16), .page_size = 4096};
        for (uint32_t c = 0; c < TP; ++c) {
            noc_async_read(S.get_noc_addr(c), sc + o_st + c * 1024, 1024);
        }
    }
    noc_async_read_barrier();
    const uint32_t card = samp::f2u(w(sc + o_ar)[0]) / Vc;
    const uint32_t c0 = card * Vc;
    const uint32_t n = w(sc + o_dr)[31];

    OutRow rows[O];
    for (uint32_t o = 0; o < O; ++o) {
        OutRow& r = rows[o];
        const uint32_t l = MODE == 0 ? o / R : o;
        const uint32_t rr = MODE == 0 ? o % R : 0;
        volatile tt_l1_ptr uint32_t* sp = w(sc + o_sp + l * 64);
        r.on = sp[0];
        r.S = 0;
        r.wprobe = 0;
        r.t = 0;
        r.wt = 0;
        r.probe = NONE;
        r.pm = 0;
        r.d = NONE;
        r.s0 = sp[5];
        r.s1 = sp[6];
        const uint64_t dmax = static_cast<uint64_t>(sp[3]) | (static_cast<uint64_t>(sp[4]) << 32);
        const uint32_t p0 = w(sc + o_pos + l * 64)[0];
        if constexpr (MODE == 0) {
            r.row = rr;
            r.pos = p0 + (POSM == 0 ? rr + 1 : (n == 0 ? 1 : 2));
            if (r.on) {
                r.p.set(pair_max(sc, o), sp[1], sp[2], dmax);
            }
            if (PROBE && rr < K) {
                const uint32_t d = w(sc + o_dr)[l * K + rr];
                if (d >= c0 && d < c0 + Vc) {
                    r.probe = d - c0;
                }
            }
        } else {
            const uint32_t a = w(sc + o_ab)[l];
            r.row = 0;
            r.pos = p0 + a + 1;
            if (a >= K) {
                r.on = 0;
            }
            if (r.on) {
                const uint32_t prow = l * R + a;
                r.p.set(pair_max(sc, prow), sp[1], sp[2], dmax);
                volatile tt_l1_ptr uint32_t* qb = w(sc + o_qb + (qbase + l * K + a) * 32);
                const uint32_t dd = w(sc + o_dr)[l * K + a];
                if (dd >= c0 && dd < c0 + Vc) {
                    r.d = dd - c0;
                }
                if (!qb[0]) {
                    r.pm = 1;
                } else {
                    r.q.set(qb[4], sp[1], sp[2], dmax);
                    const uint64_t Sq = static_cast<uint64_t>(qb[1]) | (static_cast<uint64_t>(qb[2]) << 32);
                    const uint64_t Sp = stats_S(sc, prow);
                    const uint64_t mx = Sp > Sq ? Sp : Sq;
                    const uint32_t bl = samp::bitlen(mx);
                    const uint32_t s = bl > 24 ? bl - 24 : 0;
                    r.A = Sq >> s;
                    r.Bv = Sp >> s;
                    const uint32_t ba = samp::bitlen(r.A);
                    r.sh = ba > 3 ? ba - 3 : 0;
                }
            }
        }
    }

    // ---- pass 1: sums (and probes); the reader's slice arrives in batches
    const uint32_t base = CircularBuffer(cb_lg).get_read_ptr();
#if defined(SAMP_LIST)
    const uint32_t ls = CircularBuffer(cb_ls).get_write_ptr();  // per output row: SAMP_LIST x [column, weight]
#endif
#if defined(SAMP_LIST) || defined(SAMP_LOOP)
    uint32_t nl[O];  // kept columns so far, up to SAMP_CAP
    for (uint32_t o = 0; o < O; ++o) {
        nl[o] = 0;
    }
#endif
    SZB("s-pass1")
    for (uint32_t b = 0; b < ng; b += batch) {
        const uint32_t nb = ng - b < batch ? ng - b : batch;
        SZB("s-lwait") CircularBuffer(cb_lg).wait_front(b + nb); SZE
        for (uint32_t i = b; i < b + nb; ++i) {
            volatile tt_l1_ptr uint32_t* pg = w(base + i * page_words * 4);
            for (uint32_t o = 0; o < O; ++o) {
                OutRow& r = rows[o];
                if (!r.on) {
                    continue;
                }
#if defined(SAMP_LIST) || defined(SAMP_LOOP)
                // a row that has filled its list is dense: the plain scan below, without block tests and list stores
                if (nl[o] < SAMP_CAP) {
                    for (uint32_t h = 0; h < 32; h += SAMP_STEP) {
                        const uint32_t fo = (h >> 4) * V * 16 - (h & 16);  // face offset; + h, + c: the column
#if defined(SAMP_LOOP)
                        const uint32_t vr = MODE == 0 ? o : 2 * o;  // the (target) row the cut applies to
                        if (!samp::any_pass(const_cast<const tt_l1_ptr uint32_t*>(pg) + vr * 16 + fo + h, r.p.lkey)) {
                            continue;
                        }
#endif
                        for (uint32_t c = h; c < h + SAMP_STEP; ++c) {
                            const uint32_t col = (g0 + i) * 32 + c;
                            const uint32_t wv = weight(r, pg, o, fo + c, col);
                            if (wv) {
                                r.S += wv;
                                if (col == r.probe) {
                                    r.wprobe = wv;
                                }
                                if (nl[o] < SAMP_CAP) {
#if defined(SAMP_LIST)
                                    volatile tt_l1_ptr uint32_t* e = w(ls + (o * SAMP_LIST + nl[o]) * 8);
                                    e[0] = col;
                                    e[1] = wv;
#endif
                                    ++nl[o];
                                }
                            }
                        }
                    }
                    continue;
                }
#endif
                for (uint32_t f = 0; f < 2; ++f) {
                    for (uint32_t c = 0; c < 16; ++c) {
                        const uint32_t col = (g0 + i) * 32 + f * 16 + c;
                        const uint32_t wv = weight(r, pg, o, f * V * 16 + c, col);
                        if (wv) {
                            r.S += wv;
                            if (col == r.probe) {
                                r.wprobe = wv;
                            }
                        }
                    }
                }
            }
        }
    }
    SZE
    // ---- pass 2: this core's draw per row
    SZB("s-pass2")
    for (uint32_t o = 0; o < O; ++o) {
        OutRow& r = rows[o];
        if (!r.on || r.S == 0) {
            continue;
        }
        const uint64_t U = samp::draw(r.s0, r.s1, r.pos, samp::tag(DC, r.row, card, me), r.S);
        uint64_t cum = 0;
        bool found = false;
#if defined(SAMP_LIST)
        volatile tt_l1_ptr uint32_t* e = w(ls + o * SAMP_LIST * 8);
        for (uint32_t j = 0; j < nl[o]; ++j) {
            cum += e[2 * j + 1];
            if (cum > U) {
                r.t = e[2 * j];
                r.wt = e[2 * j + 1];
                found = true;
                break;
            }
        }
        // not found (U < S): the list is full; go on after its last column, cum = the weight up to it
        const uint32_t next = found ? 0 : e[2 * SAMP_LIST - 2] + 1;
        for (uint32_t i = found ? ng : next / 32 - g0; i < ng && !found; ++i) {
#else
        for (uint32_t i = 0; i < ng && !found; ++i) {
#endif
            volatile tt_l1_ptr uint32_t* pg = w(base + i * page_words * 4);
            for (uint32_t f = 0; f < 2 && !found; ++f) {
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t col = (g0 + i) * 32 + f * 16 + c;
#if defined(SAMP_LIST)
                    if (col < next) {
                        continue;
                    }
#endif
                    const uint32_t wv = weight(r, pg, o, f * V * 16 + c, col);
                    if (wv) {
                        cum += wv;
                        if (cum > U) {
                            r.t = col;
                            r.wt = wv;
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    SZE
    // ---- the draft law for a later residual (qcache row l*K + n)
    SZB("s-qcache")
    if constexpr (MODE == 0 && QC) {
        if (n < K) {
            for (uint32_t o = 0; o < O; ++o) {
                const uint32_t rq = (qbase + o * K + n) * 64;  // R = 1 for draft rows: lane = o
                for (uint32_t i = 0; i < ng; ++i) {
                    const uint32_t src = base + i * page_words * 4;
                    noc_async_write(src + o * 64, QCW.get_noc_addr(g0 + i, rq), 64);
                    noc_async_write(src + (V * 16 + o * 16) * 4, QCW.get_noc_addr(g0 + i, 1024 + rq), 64);
                }
            }
            noc_async_write_barrier();
        }
    }
    SZE
    CircularBuffer(cb_lg).pop_front(ng);

    // ---- core merge
    SZB("s-merge")
    const uint32_t part = CircularBuffer(cb_part).get_write_ptr();  // same L1 address on every core
    if (me != 0) {
        CircularBuffer(cb_out).reserve_back(1);
        volatile tt_l1_ptr uint32_t* s = w(CircularBuffer(cb_out).get_write_ptr());
        for (uint32_t o = 0; o < O; ++o) {
            s[8 * o + 0] = static_cast<uint32_t>(rows[o].S);
            s[8 * o + 1] = static_cast<uint32_t>(rows[o].S >> 32);
            s[8 * o + 2] = rows[o].t;
            s[8 * o + 3] = rows[o].wt;
            s[8 * o + 4] = rows[o].wprobe;
        }
        noc_async_write(CircularBuffer(cb_out).get_write_ptr(), get_noc_addr(owner_x, owner_y, part + me * slot_words * 4),
                        slot_words * 4);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(owner_x, owner_y, get_semaphore(sem)), 1);
        noc_async_atomic_barrier();
        return;
    }
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));
    SZB("s-mwait") noc_semaphore_wait(sp, cores - 1); SZE
    noc_semaphore_set(sp, 0);
    volatile tt_l1_ptr uint32_t* parts = w(part);
    for (uint32_t o = 0; o < O; ++o) {  // own row into slot 0
        parts[8 * o + 0] = static_cast<uint32_t>(rows[o].S);
        parts[8 * o + 1] = static_cast<uint32_t>(rows[o].S >> 32);
        parts[8 * o + 2] = rows[o].t;
        parts[8 * o + 3] = rows[o].wt;
        parts[8 * o + 4] = rows[o].wprobe;
    }
    CircularBuffer(cb_out).reserve_back(1);
    volatile tt_l1_ptr uint32_t* ob = w(CircularBuffer(cb_out).get_write_ptr());
    for (uint32_t i = 0; i < 1024; ++i) {
        ob[i] = 0;
    }
    for (uint32_t o = 0; o < O; ++o) {
        uint64_t S = 0, wpr = 0;
        for (uint32_t k = 0; k < cores; ++k) {
            volatile tt_l1_ptr uint32_t* q = parts + k * slot_words + 8 * o;
            S += static_cast<uint64_t>(q[0]) | (static_cast<uint64_t>(q[1]) << 32);
            wpr += q[4];
        }
        uint32_t t = 0, wt = 0;
        if (S) {
            const uint64_t U = samp::draw(rows[o].s0, rows[o].s1, rows[o].pos, samp::tag(DCARD, rows[o].row, card, 0), S);
            uint64_t cum = 0;
            for (uint32_t k = 0; k < cores; ++k) {
                volatile tt_l1_ptr uint32_t* q = parts + k * slot_words + 8 * o;
                cum += static_cast<uint64_t>(q[0]) | (static_cast<uint64_t>(q[1]) << 32);
                if (cum > U) {
                    t = q[2];
                    wt = q[3];
                    break;
                }
            }
        }
        volatile tt_l1_ptr uint32_t* row = ob + o * 16;
        row[1] = samp::u2f(c0 + t);
        row[2] = samp::u2f(static_cast<uint32_t>(S & 0xFFFFFFu));
        row[3] = samp::u2f(static_cast<uint32_t>(S >> 24));
        row[4] = samp::u2f(wt & 0xFFFFFFu);
        row[5] = samp::u2f(wt >> 24);
        row[6] = samp::u2f(static_cast<uint32_t>(wpr & 0xFFFFFFu));
        row[7] = samp::u2f(static_cast<uint32_t>(wpr >> 24));
    }
    noc_async_write(CircularBuffer(cb_out).get_write_ptr(), OUT.get_noc_addr(0), 4096);
    noc_async_write_barrier();
    SZE
}
