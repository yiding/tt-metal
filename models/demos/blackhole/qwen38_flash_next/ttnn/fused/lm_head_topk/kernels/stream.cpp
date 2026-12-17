// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lm_head_topk's data movement: tt-metal's multi-core DRAM-sharded decode matmul (reader_dram_sharded_multicore.cpp,
// one tile row, one K group, fp32 Dest, Blackhole's two weight streams) over all the LM head's column chunks in one
// program. Built twice: stream 0 (RISCV_1, NOC_0, PAR 0) and stream 1 (RISCV_0, NOC_1, PAR 1). Both stream the
// chunk's weight blocks (alternate K blocks by parity, each with its own transaction-id ring of D slots); stream 1
// also gathers the activation from its L1 shards once (it stays resident over the chunks).
//
// Work item wi = bank * CN + cn owns weight columns [n0, n1) of bank `bank`'s shard of every chunk (n0 = Nbt * cn / CN,
// Nbt the chunk's shard width), taken in two passes q = 0, 1 (columns [n0 + nc * q / 2, n0 + nc * (q + 1) / 2)); the
// K blocks start at the rotated block rot = wi * nblk / NGRP (the served op's rotate_k_blocks), so every output
// tile is the served chunk linear's bit for bit. Weight slots are a fixed BTS = KB * NCPMAX tiles (the chunks' pass
// widths differ); compute packs pass q into out CB q (one slot of NCPMAX tiles per chunk) and stream q consumes it:
// the consumer (OUT_MODE below) runs between weight issues and while a stream waits for a slot.
//
// Named compile-time args: KT, KB, CN, NGRP, D, WT, PAR, XT, SW, XL, OT, CHUNKS, NCPMAX, ROWS, ITEMS, cb_x, cb_w,
// cb_out, cb_stage.  Define OUT_MODE (0, 1, 2 below).
// Defines: LMH_NBT, LMH_NT, LMH_TOFF (per chunk: shard width, chunk width in tiles, first output page), LMH_XC (the
// activation shard cores' NoC0 virtual y << 16 | x). Compile-time args: TensorAccessorArgs(weight chunk 0),
// (output: the tiles, the pairs or the lists), (OUT_MODE 2: the pairs). Runtime args: 0 wi, 1 activation L1 address,
// 2 output address, 3 pairs address (OUT_MODE 2), 4.. the chunks' weight addresses.

#include <stdint.h>

#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t KT = get_named_compile_time_arg_val("KT");
constexpr uint32_t KB = get_named_compile_time_arg_val("KB");
constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
constexpr uint32_t NGRP = get_named_compile_time_arg_val("NGRP");
constexpr uint32_t D = get_named_compile_time_arg_val("D");
constexpr uint32_t WT = get_named_compile_time_arg_val("WT");
constexpr uint32_t PAR = get_named_compile_time_arg_val("PAR");
constexpr uint32_t XT = get_named_compile_time_arg_val("XT");
constexpr uint32_t SW = get_named_compile_time_arg_val("SW");
constexpr uint32_t XL = get_named_compile_time_arg_val("XL");
constexpr uint32_t OT = get_named_compile_time_arg_val("OT");
constexpr uint32_t CHUNKS = get_named_compile_time_arg_val("CHUNKS");
constexpr uint32_t NCPMAX = get_named_compile_time_arg_val("NCPMAX");
constexpr uint32_t ROWS = get_named_compile_time_arg_val("ROWS");
constexpr uint32_t ITEMS = get_named_compile_time_arg_val("ITEMS");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t candidates = 32;
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t P = 2;              // column passes per chunk (fp32 Dest: <= 8 tiles a pass)
constexpr uint32_t BTS = KB * NCPMAX;  // tiles per weight slot
constexpr uint32_t NBLK = (KT + KB - 1) / KB;
static_assert(D >= 1 && D <= 7, "weight trids 1..D must stay below the activation trids 8..15");
static_assert(XL >= 1 && XL <= 8, "at most 8 activation reads in flight (trids 8..15)");
constexpr uint32_t X_TRID0 = 8;
constexpr uint32_t X_SLOTS = 8;

constexpr uint32_t kNbt[] = {LMH_NBT};
constexpr uint32_t kNt[] = {LMH_NT};
constexpr uint32_t kToff[] = {LMH_TOFF};
static_assert(sizeof(kNbt) / sizeof(kNbt[0]) == CHUNKS, "one shard width per chunk");
#if PAR_IS_1
constexpr uint32_t kXCores[] = {LMH_XC};
#endif

constexpr UnicastEndpoint kCore;

FORCE_INLINE uint32_t core_x(uint32_t xy) { return xy & 0xffff; }
FORCE_INLINE uint32_t core_y(uint32_t xy) { return xy >> 16; }

struct Ring {
    uint32_t base = 0, issued = 0, pushed = 0;
};
struct XQueue {
    uint32_t issued = 0, pushed = 0;
};

FORCE_INLINE bool read_batch_complete(const Noc& noc, uint32_t trid) {
    return noc_cmd_buf_ready(noc.get_noc_id(), read_cmd_buf) && noc.is_read_trid_flushed(trid);
}

FORCE_INLINE void wait_read_batch(const Noc& noc, uint32_t trid) {
    while (!noc_cmd_buf_ready(noc.get_noc_id(), read_cmd_buf)) {
    }
    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = trid});
}

FORCE_INLINE void retire_w(const Noc& noc, DataflowBuffer& dfb_w, Ring& ring) {
    while (ring.pushed < ring.issued && read_batch_complete(noc, (ring.pushed % D) + 1)) {
        dfb_w.push_back(BTS);
        ring.pushed++;
    }
}

// The consumer of out CB PAR: one slot (NCPMAX tiles, the pass's ncq live) per chunk, in chunk order, taken one
// (tile, row) unit per call so the weight issues in between keep their pace.
//   OUT_MODE 0: the tiles to page toff[c] + column of the DRAM interleaved output (the bitwise check of the matmul).
//   OUT_MODE 1: per row the running maximum, the first strict one in id order (scan.cpp's pair rule: the item's
//     lanes come in increasing id order, chunk after chunk), written at the end as the pair (value fp32 bits, local id)
//     at lane 4 * item of pairs row r.
//   OUT_MODE 2: per row the running top `candidates` by (key desc, id asc) (rows_scan.cpp's list rule): an unsorted
//     buffer of 2 * candidates entries, a quickselect of the best `candidates` when it fills (the floor then rejects
//     any later lane not above the worst kept key: a later lane has a larger id), sorted once at the end and written
//     as page r * ITEMS + item of the lists tensor [values | local ids].
// bf16 values compare through the sign-magnitude key with -0.0 canonicalized to +0.0.
FORCE_INLINE uint32_t raw_key(uint32_t bits) { return bits ^ (0x8000u | (0x7FFFu & (0u - (bits >> 15)))); }
FORCE_INLINE uint32_t bits_of(uint32_t key) { return key ^ ((key & 0x8000u) ? 0x8000u : 0xFFFFu); }

#if OUT_MODE == 2
constexpr uint32_t cap = 2 * candidates;
struct Buf {
    uint32_t keys[cap];
    uint32_t ids[cap];
    uint32_t n;
    int32_t floor;
};
FORCE_INLINE bool better(uint32_t ka, uint32_t ia, uint32_t kb, uint32_t ib) {
    return ka > kb || (ka == kb && ia < ib);
}
// keep the best `candidates` of the b.n entries in [0, candidates) (unordered); the floor becomes the worst kept key
void __attribute__((noinline)) select_top(Buf& b) {
    uint32_t lo = 0, hi = b.n - 1;
    constexpr uint32_t k = candidates - 1;
    while (lo < hi) {
        const uint32_t m = (lo + hi) >> 1;
        const uint32_t pk = b.keys[m], pi = b.ids[m];
        uint32_t i = lo, j = hi;
        while (i <= j) {
            while (better(b.keys[i], b.ids[i], pk, pi)) {
                ++i;
            }
            while (better(pk, pi, b.keys[j], b.ids[j])) {
                --j;
            }
            if (i <= j) {
                uint32_t t = b.keys[i];
                b.keys[i] = b.keys[j];
                b.keys[j] = t;
                t = b.ids[i];
                b.ids[i] = b.ids[j];
                b.ids[j] = t;
                ++i;
                if (j == 0) {
                    break;
                }
                --j;
            }
        }
        if (k <= j) {
            hi = j;
        } else if (k >= i) {
            lo = i;
        } else {
            break;
        }
    }
    b.n = candidates;
    uint32_t worst = b.keys[0];
    for (uint32_t x = 1; x < candidates; ++x) {
        if (b.keys[x] < worst) {
            worst = b.keys[x];
        }
    }
    b.floor = static_cast<int32_t>(worst);
}
void __attribute__((noinline)) push_lane(Buf& b, uint32_t bits, uint32_t id) {
    if ((bits & 0x7FFFu) == 0) {
        bits = 0;
    }
    const uint32_t key = raw_key(bits);
    if (static_cast<int32_t>(key) <= b.floor) {
        return;
    }
    b.keys[b.n] = key;
    b.ids[b.n] = id;
    if (++b.n == cap) {
        select_top(b);
    }
}
void __attribute__((noinline)) finish(Buf& b) {
    if (b.n > candidates) {
        select_top(b);
    }
    for (uint32_t x = 1; x < b.n; ++x) {
        const uint32_t k = b.keys[x], i = b.ids[x];
        uint32_t y = x;
        while (y > 0 && better(k, i, b.keys[y - 1], b.ids[y - 1])) {
            b.keys[y] = b.keys[y - 1];
            b.ids[y] = b.ids[y - 1];
            --y;
        }
        b.keys[y] = k;
        b.ids[y] = i;
    }
}
#endif

struct Consumer {
    uint32_t done = 0;  // chunks consumed
    uint32_t tile = 0, row = 0;
    bool have = false;
    uint32_t l1 = 0, ncq = 0, col0 = 0, nt = 0, toff = 0;
    uint32_t wi = 0;
#if OUT_MODE == 1
    int32_t best_key[ROWS];
    uint32_t best_id[ROWS];
#elif OUT_MODE == 2
    Buf buf[ROWS];
#endif
};

template <typename OutAcc>
FORCE_INLINE bool consume_one(const Noc& noc, DataflowBuffer& dfb_out, Consumer& cons, const OutAcc& out) {
    if (cons.done >= CHUNKS) {
        return false;
    }
    if (!cons.have) {
        if (!dfb_out.pages_available_at_front(NCPMAX)) {
            return false;
        }
        dfb_out.wait_front(NCPMAX);
        const uint32_t c = cons.done;
        const uint32_t Nbt = kNbt[c], bank = cons.wi / CN, cn = cons.wi % CN;
        const uint32_t n0 = Nbt * cn / CN, nc = Nbt * (cn + 1) / CN - n0;
        const uint32_t qa = nc * PAR / P;
        cons.ncq = nc * (PAR + 1) / P - qa;
        cons.col0 = bank * Nbt + n0 + qa;  // the slot's first column tile within the chunk
        cons.nt = kNt[c];
        cons.toff = kToff[c];
        cons.l1 = dfb_out.get_read_ptr();
        cons.have = true;
        cons.tile = 0;
        cons.row = 0;
    }
    const uint32_t n = cons.col0 + cons.tile;
    if (n < cons.nt) {  // a bank's padding columns past the chunk are no lanes
#if OUT_MODE == 0
        if (cons.row == 0) {
            noc.async_write(
                CoreLocalMem<uint32_t>(cons.l1 + cons.tile * OT),
                out,
                OT,
                {},
                {.page_id = cons.toff + n, .offset_bytes = 0});
        }
#else
        const uint32_t r = cons.row;
        const uint32_t* words = reinterpret_cast<const uint32_t*>(cons.l1 + cons.tile * OT) + 8 * r;
        const uint32_t id0 = (cons.toff + n) * 32;
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t* p = words + 128 * half;  // face 0 (lanes 0..15), face 1 (lanes 16..31)
            const uint32_t lane0 = id0 + 16 * half;
            uint32_t w[8];
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                w[j] = p[j];
            }
            // two lanes per word: both raw sign-magnitude keys in one xor (a half's mask is 0x7FFF when its sign bit
            // is set), then each half against the threshold; a lane above it takes the canonical path (-0.0's raw
            // key 0x7FFF sits just below +0.0's 0x8000 and is never a kept key, so the raw test admits exactly what
            // the canonical one would, and the admitted lane is canonicalized first)
#if OUT_MODE == 1
            int32_t bk = cons.best_key[r];
            uint32_t bi = cons.best_id[r];
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t sign = (w[j] >> 15) & 0x00010001u;
                const uint32_t k2 = w[j] ^ (0x80008000u | ((sign << 15) - sign));
                const int32_t klo = static_cast<int32_t>(k2 & 0xFFFFu), khi = static_cast<int32_t>(k2 >> 16);
                if (klo > bk) {
                    const int32_t k = (w[j] & 0x7FFFu) ? klo : 0x8000;
                    if (k > bk) {
                        bk = k;
                        bi = lane0 + 2 * j;
                    }
                }
                if (khi > bk) {
                    const int32_t k = (w[j] & 0x7FFF0000u) ? khi : 0x8000;
                    if (k > bk) {
                        bk = k;
                        bi = lane0 + 2 * j + 1;
                    }
                }
            }
            cons.best_key[r] = bk;
            cons.best_id[r] = bi;
#else
            Buf& b = cons.buf[r];
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t sign = (w[j] >> 15) & 0x00010001u;
                const uint32_t k2 = w[j] ^ (0x80008000u | ((sign << 15) - sign));
                if (static_cast<int32_t>(k2 & 0xFFFFu) > b.floor) {
                    push_lane(b, w[j] & 0xFFFFu, lane0 + 2 * j);
                }
                if (static_cast<int32_t>(k2 >> 16) > b.floor) {
                    push_lane(b, w[j] >> 16, lane0 + 2 * j + 1);
                }
            }
#endif
        }
#endif
    }
    if (++cons.row == ROWS) {
        cons.row = 0;
        if (++cons.tile == cons.ncq) {
#if OUT_MODE == 0
            noc.async_write_barrier();
#endif
            dfb_out.pop_front(NCPMAX);
            cons.have = false;
            cons.done++;
        }
    }
    return true;
}

}  // namespace

void kernel_main() {
    const uint32_t wi = get_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
#if OUT_MODE == 2
    constexpr auto pairs_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto pairs = TensorAccessor(pairs_args, get_arg_val<uint32_t>(3));
#endif
    const uint32_t bank = wi / CN, cn = wi % CN;
    const uint32_t rot = wi * NBLK / NGRP;
    const Noc noc;

    DataflowBuffer dfb_w(cb_w);
    DataflowBuffer dfb_out(cb_out);
    Ring ring;
    Consumer cons;
    cons.wi = wi;
    for (uint32_t r = 0; r < ROWS; ++r) {
#if OUT_MODE == 1
        cons.best_key[r] = -1;
        cons.best_id[r] = 0;
#elif OUT_MODE == 2
        cons.buf[r].n = 0;
        cons.buf[r].floor = -1;
#endif
    }
    auto service = [&]() { return consume_one(noc, dfb_out, cons, out); };

#if PAR_IS_1
    DataflowBuffer dfb_x(cb_x);
    dfb_x.reserve_back(NBLK * KB);
    const uint32_t xl1 = dfb_x.get_write_ptr();
    XQueue xq;
    auto retire_x = [&]() {
        while (xq.pushed < xq.issued && read_batch_complete(noc, X_TRID0 + (xq.pushed % X_SLOTS))) {
            dfb_x.push_back(KB);
            xq.pushed++;
        }
    };
    auto read_x = [&](uint32_t k, uint32_t n, uint32_t l1, uint32_t trid) {
        const uint32_t kend = k + n;
        while (k < kend) {
            const uint32_t s = k / SW, o = k % SW;
            const uint32_t run = (SW - o) < (kend - k) ? (SW - o) : (kend - k);
            noc.async_read<NocOptions::TXN_ID>(
                kCore,
                CoreLocalMem<uint32_t>(l1),
                run * XT,
                {.noc_x = core_x(kXCores[s]), .noc_y = core_y(kXCores[s]), .addr = x_addr + o * XT},
                {},
                {.trid = trid});
            l1 += run * XT;
            k += run;
        }
    };
#else
    auto retire_x = []() {};
#endif

    for (uint32_t c = 0; c < CHUNKS; ++c) {
        const uint32_t Nbt = kNbt[c];
        const uint32_t n0 = Nbt * cn / CN, nc = Nbt * (cn + 1) / CN - n0;
        const auto w_acc = TensorAccessor(w_args, get_arg_val<uint32_t>(4 + c));
        const BankView w(w_acc);
        for (uint32_t q = 0; q < P; q++) {
            const uint32_t qa = n0 + nc * q / P, qb = n0 + nc * (q + 1) / P, ncq = qb - qa;
            for (uint32_t p = 0; p < NBLK; p++) {
                const uint32_t j = (p + rot) % NBLK, r = j * KB, rb = (KT - r) < KB ? (KT - r) : KB;
#if PAR_IS_1
                if (c == 0 && q == 0) {
                    while (xq.issued < NBLK && xq.issued < p + XL) {
                        if (xq.issued - xq.pushed >= X_SLOTS) {
                            wait_read_batch(noc, X_TRID0 + (xq.pushed % X_SLOTS));
                            dfb_x.push_back(KB);
                            xq.pushed++;
                        }
                        const uint32_t jx = (xq.issued + rot) % NBLK, rx = jx * KB;
                        const uint32_t rbx = (KT - rx) < KB ? (KT - rx) : KB;
                        read_x(rx, rbx, xl1 + xq.issued * KB * XT, X_TRID0 + (xq.issued % X_SLOTS));
                        xq.issued++;
                    }
                    retire_x();
                }
#endif
                if ((p & 1) == PAR) {
                    // issue_w: one block (rb rows x ncq columns from row r, column qa) into the next ring slot
                    retire_w(noc, dfb_w, ring);
                    // while the slot is not free: publish landed blocks, else take a consumer unit, else (nothing to
                    // consume) wait for the oldest block in flight
                    while (!dfb_w.pages_reservable_at_back((ring.issued - ring.pushed + 1) * BTS)) {
                        retire_x();
                        if (ring.pushed < ring.issued && read_batch_complete(noc, (ring.pushed % D) + 1)) {
                            dfb_w.push_back(BTS);
                            ring.pushed++;
                        } else if (!service() && ring.pushed < ring.issued) {
                            wait_read_batch(noc, (ring.pushed % D) + 1);
                            dfb_w.push_back(BTS);
                            ring.pushed++;
                        }
                    }
                    if (ring.issued == 0) {
                        ring.base = dfb_w.get_write_ptr();
                    }
                    const uint32_t slot = ring.issued % D;
                    const CoreLocalMem<uint32_t> dst(ring.base + slot * BTS * WT);
                    const NocOptVals tag{.trid = slot + 1};
                    for (uint32_t i = 0; i < rb; i++) {
                        noc.async_read<NocOptions::TXN_ID>(
                            w,
                            dst,
                            ncq * WT,
                            {.bank_id = bank, .offset_bytes = ((r + i) * Nbt + qa) * WT},
                            {.offset_bytes = i * ncq * WT},
                            tag);
                    }
                    ring.issued++;
                } else {
                    retire_w(noc, dfb_w, ring);
                }
                service();
            }
#if PAR_IS_1
            if (c == 0 && q == 0) {
                while (xq.pushed < NBLK) {
                    wait_read_batch(noc, X_TRID0 + (xq.pushed % X_SLOTS));
                    dfb_x.push_back(KB);
                    xq.pushed++;
                }
            }
#endif
        }
    }
    while (ring.pushed < ring.issued) {
        if (read_batch_complete(noc, (ring.pushed % D) + 1)) {
            dfb_w.push_back(BTS);
            ring.pushed++;
        } else if (!service()) {
            wait_read_batch(noc, (ring.pushed % D) + 1);
            dfb_w.push_back(BTS);
            ring.pushed++;
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
    while (cons.done < CHUNKS) {
        service();
    }
#if OUT_MODE != 0
    {
        // the item's results: OUT_MODE 1 the pair of each row at lane 4 * item of pairs row r, OUT_MODE 2 the list of
        // each row as page r * ITEMS + item ([values | local ids], values the bf16 widened to fp32)
        DataflowBuffer stage(cb_stage);
        stage.reserve_back(1);
        const uint32_t item = wi * P + PAR;
        CoreLocalMem<volatile uint32_t> words(stage.get_write_ptr());
        for (uint32_t r = 0; r < ROWS; ++r) {
#if OUT_MODE == 1
            words[4 * r] = bits_of(static_cast<uint32_t>(cons.best_key[r])) << 16;
            words[4 * r + 1] = cons.best_id[r];
            words[4 * r + 2] = 0;
            words[4 * r + 3] = 0;
            noc.async_write(stage, out, 16, {.offset_bytes = 16 * r}, {.page_id = r, .offset_bytes = 16 * item});
#else
            Buf& b = cons.buf[r];
            finish(b);
            const uint32_t base = r * 2 * candidates;
            for (uint32_t i = 0; i < candidates; ++i) {
                words[base + i] = i < b.n ? bits_of(b.keys[i]) << 16 : 0u;
                words[base + candidates + i] = i < b.n ? b.ids[i] : 0xFFFFFFFFu;
            }
            noc.async_write(
                stage,
                out,
                8 * candidates,
                {.offset_bytes = 4 * base},
                {.page_id = r * ITEMS + item, .offset_bytes = 0});
            // the list's entry 0 is the item's row maximum with the lowest id: OUT_MODE 1's pair, for the greedy reader
            // of the same head (the batch's sampled drafts read both)
            const uint32_t pair = ROWS * 2 * candidates + 4 * r;
            words[pair] = words[base];
            words[pair + 1] = b.ids[0];
            words[pair + 2] = 0;
            words[pair + 3] = 0;
            noc.async_write(stage, pairs, 16, {.offset_bytes = 4 * pair}, {.page_id = r, .offset_bytes = 16 * item});
#endif
        }
        noc.async_write_barrier();
        stage.push_back(1);
    }
#endif
}
