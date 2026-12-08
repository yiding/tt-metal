// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// CPU routed-expert MoE for Qwen3.8-Flash-Next decode, computed straight from the packed Bfp4_b expert cache bytes
// (the exact per-device moe_compute layout of an 8-bank Blackhole ring, one 128-expert group shard at a time).
//
//   out[r] = sum_k scores[r,k] * down_e( silu(gate_e(x_r)) * up_e(x_r) ),  e = indices[r,k]
//
// Packed layout (ring 8, see the q38fn MoE survey, section 4): a group shard holds 128 experts.
//   W0/W1 shard: [8 banks][128 experts][10 blocks][10 tile rows][4 tiles], 576 B per Bfp4_b tile.
//   W2    shard: [8 banks][128 experts][ 5 blocks][10 tile rows][4 tiles].
// Bfp4_b tile: 64 shared exponents (one per 16-wide face row) then 64 x 8 bytes of sign/3-bit-magnitude nibbles
// (element j of a face row in byte j/2, low nibble first). value = (-1)^s * m * 2^(E-129).
// A face row is 16 consecutive output columns at one input index k, so a GEMV step is
//   y[n0:n0+16] += (x[k] * 2^(E-129)) * codes.
//
// Execution: a persistent pool of spinning/sleeping workers; the calling thread is worker 0 and works too. A call
// publishes a plan and two work lists, claimed by fetch_add on a packed (limit, index) word per list:
//   phase 1: gate/up units (expert, ring-core section); the last unit of an expert computes h = silu(gate) * up;
//   phase 2: down units (expert, ring core, output column group), each waits until its expert's h is ready; the last
//            unit of a column group writes the score-weighted sum over the top-k slots of every row into out (fixed
//            k order, so the result is bitwise independent of thread count and scheduling).
// The call completes when every output column group is reduced. No worker has to check in: a worker that is asleep or
// preempted when the call starts simply finds less (or no) work, so the call never waits for a thread that holds no
// unit. No allocation in the hot path; all scratch is sized for R <= MAX_ROWS (128) rows at construction.

#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>
#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int HIDDEN = 2560;
constexpr int INTER = 640;
constexpr int TOPK = 10;
constexpr int NUM_EXPERTS = 512;
constexpr int GROUP_EXPERTS = 128;
constexpr int NUM_GROUPS = NUM_EXPERTS / GROUP_EXPERTS;
constexpr int MAX_ROWS = 128;
constexpr int MAX_PAIRS = MAX_ROWS * TOPK;  // (expert, row) pairs per call
constexpr int RING = 8;
constexpr int TILE_BYTES = 576;
constexpr int ROW_TILES = 4;                          // tiles per packed tile row
constexpr int TILE_ROW_BYTES = ROW_TILES * TILE_BYTES;  // 2304
constexpr int BLOCK_TILE_ROWS = 10;
constexpr int BLOCK_BYTES = BLOCK_TILE_ROWS * TILE_ROW_BYTES;  // 23040
constexpr int W01_BLOCKS_PER_BANK = 10;
constexpr int W2_BLOCKS_PER_BANK = 5;
constexpr uint64_t W01_EXPERT_RUN = uint64_t(W01_BLOCKS_PER_BANK) * BLOCK_BYTES;  // 230400
constexpr uint64_t W2_EXPERT_RUN = uint64_t(W2_BLOCKS_PER_BANK) * BLOCK_BYTES;    // 115200
constexpr uint64_t W01_GROUP_BYTES = uint64_t(RING) * GROUP_EXPERTS * W01_EXPERT_RUN;  // 235,929,600
constexpr uint64_t W2_GROUP_BYTES = uint64_t(RING) * GROUP_EXPERTS * W2_EXPERT_RUN;    // 117,964,800
constexpr int MAX_ROW_BLOCK = 12;  // most rows per register-blocked pass (1 tile x 2 halves x 12 = 24 accumulators)

// Ring-8 W0/W1 column split: ring core c owns gate/up columns nt in [S[c], S[c] + N[c]).
constexpr int W01_N[RING] = {3, 2, 3, 2, 3, 2, 3, 2};
constexpr int W01_S[RING] = {0, 3, 5, 8, 10, 13, 15, 18};

// ------------------------------------------------------------------------------------------------------------------
// Static section tables
// ------------------------------------------------------------------------------------------------------------------

// One work section: a list of packed tile rows (4 tiles each) that, summed over all of them, produce complete
// output tiles. pattern 4: the 4 tiles share k tile `ka` and feed 4 output column tiles. pattern 2: tiles 0,1 use k
// tile `ka`, tiles 2,3 use `kb`; tiles 0,2 feed output slot 0 and tiles 1,3 feed slot 1.
struct TileRow {
    uint16_t ka, kb;
};

struct Section {
    int pattern = 0;
    int nblocks = 0;
    int ntile_rows = 0;
    uint64_t block_off[12] = {};  // byte offset of each block relative to the expert's base offset in the shard
    int out_col[4] = {};          // output column (float index) of each output slot
    int out_mat[4] = {};          // 0 gate, 1 up, 2 down (for the tile map export)
    int out_nt[4] = {};
    TileRow rows[120] = {};
};

constexpr int W01_SECTIONS = 12;  // 8 pair sections (one per ring core) + 4 half sections (cores with 3 columns)
constexpr int W2_SECTIONS = 24;   // 8 ring cores x 3 output column groups

struct Tables {
    Section w01[W01_SECTIONS];
    Section w2[W2_SECTIONS];
    int w2_group_col0[W2_SECTIONS];
    int w2_group_ncols[W2_SECTIONS];
};

// bank_experts: the experts of one bank's chunk in the file shard holding the group, i.e. the stride between an
// expert's ring-position runs in experts (128 in the group cache; 256 in the U16 pair cache, whose bank-b chunk is
// [group 2p bank b | group 2p+1 bank b]). The group base pointer then points at the group's bank-0 run of expert 0.
uint64_t w01_block_offset(int stream_block, int bank_experts) {
    const int bank = stream_block / W01_BLOCKS_PER_BANK;
    const int blk = stream_block % W01_BLOCKS_PER_BANK;
    return uint64_t(bank) * bank_experts * W01_EXPERT_RUN + uint64_t(blk) * BLOCK_BYTES;
}

uint64_t w2_block_offset(int core, int blk, int bank_experts) {
    return uint64_t(core) * bank_experts * W2_EXPERT_RUN + uint64_t(blk) * BLOCK_BYTES;
}

void build_tables(Tables& t, int bank_experts) {
    // W0/W1. Core c's stream blocks start at the prefix sum of its block count (8 pair + 4 half when N=3).
    int start = 0;
    int half_index = 0;
    for (int c = 0; c < RING; ++c) {
        const int s = W01_S[c];
        Section& p = t.w01[c];
        p.pattern = 4;
        p.nblocks = 8;
        p.ntile_rows = 80;
        for (int j = 0; j < 8; ++j) {
            p.block_off[j] = w01_block_offset(start + j, bank_experts);
            for (int r = 0; r < BLOCK_TILE_ROWS; ++r) {
                const uint16_t kt = uint16_t(10 * j + r);
                p.rows[j * 10 + r] = {kt, kt};
            }
        }
        // tile row: [G(kt, s), U(kt, s), G(kt, s+1), U(kt, s+1)]
        const int mats[4] = {0, 1, 0, 1};
        const int nts[4] = {s, s, s + 1, s + 1};
        for (int q = 0; q < 4; ++q) {
            p.out_mat[q] = mats[q];
            p.out_nt[q] = nts[q];
            p.out_col[q] = mats[q] * INTER + nts[q] * 32;
        }
        if (W01_N[c] == 3) {
            Section& h = t.w01[RING + half_index++];
            h.pattern = 2;
            h.nblocks = 4;
            h.ntile_rows = 40;
            for (int j = 0; j < 4; ++j) {
                h.block_off[j] = w01_block_offset(start + 8 + j, bank_experts);
                for (int r = 0; r < BLOCK_TILE_ROWS; ++r) {
                    const int m = 10 * j + r;
                    h.rows[j * 10 + r] = {uint16_t(2 * m), uint16_t(2 * m + 1)};
                }
            }
            // tile row: [G(2m, s+2), U(2m, s+2), G(2m+1, s+2), U(2m+1, s+2)]
            for (int q = 0; q < 2; ++q) {
                h.out_mat[q] = q;
                h.out_nt[q] = s + 2;
                h.out_col[q] = q * INTER + (s + 2) * 32;
            }
        }
        start += W01_N[c] == 3 ? 12 : 8;
    }

    // W2. Ring core c holds output tiles [10c, 10c+10) with its K order ring-rotated over the W0/W1 column chunks.
    for (int c = 0; c < RING; ++c) {
        int korder[20];
        int n = 0;
        for (int i = 0; i < RING; ++i) {
            const int q = ((c - i) % RING + RING) % RING;
            for (int x = 0; x < W01_N[q]; ++x) korder[n++] = W01_S[q] + x;
        }
        for (int cg = 0; cg < 3; ++cg) {
            Section& sct = t.w2[c * 3 + cg];
            if (cg < 2) {
                // blocks 2cg, 2cg+1: tile row r = [D(korder[10*b + r], 10c + 4cg + 0..3)]
                sct.pattern = 4;
                sct.nblocks = 2;
                sct.ntile_rows = 20;
                for (int b = 0; b < 2; ++b) {
                    sct.block_off[b] = w2_block_offset(c, 2 * cg + b, bank_experts);
                    for (int r = 0; r < BLOCK_TILE_ROWS; ++r) {
                        const uint16_t kt = uint16_t(korder[10 * b + r]);
                        sct.rows[b * 10 + r] = {kt, kt};
                    }
                }
                for (int q = 0; q < 4; ++q) {
                    sct.out_mat[q] = 2;
                    sct.out_nt[q] = 10 * c + 4 * cg + q;
                    sct.out_col[q] = sct.out_nt[q] * 32;
                }
                t.w2_group_col0[c * 3 + cg] = (10 * c + 4 * cg) * 32;
                t.w2_group_ncols[c * 3 + cg] = 128;
            } else {
                // block 4: tile row r = [D(korder[2r], 10c+8), D(korder[2r], 10c+9), D(korder[2r+1], 10c+8), ...]
                sct.pattern = 2;
                sct.nblocks = 1;
                sct.ntile_rows = 10;
                sct.block_off[0] = w2_block_offset(c, 4, bank_experts);
                for (int r = 0; r < BLOCK_TILE_ROWS; ++r)
                    sct.rows[r] = {uint16_t(korder[2 * r]), uint16_t(korder[2 * r + 1])};
                for (int q = 0; q < 2; ++q) {
                    sct.out_mat[q] = 2;
                    sct.out_nt[q] = 10 * c + 8 + q;
                    sct.out_col[q] = sct.out_nt[q] * 32;
                }
                t.w2_group_col0[c * 3 + cg] = (10 * c + 8) * 32;
                t.w2_group_ncols[c * 3 + cg] = 64;
            }
        }
    }
}

// The section tables of a file layout: bank_experts 128 (group shards) or 256 (pair shards). Only the block offsets
// differ; the tile walk, and so every result bit, is the same.
const Tables& tables(int bank_experts = GROUP_EXPERTS) {
    static const Tables* t128 = [] {
        auto* p = new Tables();
        build_tables(*p, GROUP_EXPERTS);
        return p;
    }();
    static const Tables* t256 = [] {
        auto* p = new Tables();
        build_tables(*p, 2 * GROUP_EXPERTS);
        return p;
    }();
    return bank_experts == 2 * GROUP_EXPERTS ? *t256 : *t128;
}

// ------------------------------------------------------------------------------------------------------------------
// Micro-kernels
// ------------------------------------------------------------------------------------------------------------------

alignas(64) const float kCodeLut[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
                                        -0.f, -1.f, -2.f, -3.f, -4.f, -5.f, -6.f, -7.f};

// Byte control for vpmultishiftqb: dword lane j takes the 8 bits at offset 4j of its (broadcast) qword, i.e. nibble j
// of the face row in its low 4 bits (vpermps only reads index bits 3:0).
inline __m512i nibble_ctrl() {
    alignas(64) uint8_t ctrl[64] = {};
    for (int j = 0; j < 16; ++j) ctrl[4 * j] = uint8_t(4 * j % 64);
    return _mm512_load_si512(ctrl);
}

inline __m512 decode_face_row(const uint8_t* p, __m512i ctrl, __m512 lut) {
    int64_t q;
    std::memcpy(&q, p, 8);
    const __m512i idx = _mm512_multishift_epi64_epi8(ctrl, _mm512_set1_epi64(q));
    return _mm512_permutexvar_ps(idx, lut);
}

// 2^(E-129) for the 16 exponents of one face (E = 0 only occurs for an all-zero face row: maps to 0).
inline __m512 face_scales(const uint8_t* e) {
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(e)));
    return _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(v, 23)), _mm512_set1_ps(0.25f));
}

inline __m512 load16(const float* p) { return _mm512_loadu_ps(p); }
inline __m512 load16(const uint16_t* p) {
    const __m512i v = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    return _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));
}

// Tiles [j0, j0 + JT) of one packed tile row into acc[tile - j0][half][row], NR rows.
// Every accumulator acc[j][h][r] receives its FMAs in the same order (face row pairs fp, then i) whatever JT and NR
// are, so the result of a row is bitwise independent of how rows and tiles are blocked.
template <int JT, int NR, typename XT>
inline void tile_part(const uint8_t* rowp, const XT* const* x, int ka, int kb, int j0, __m512 (&acc)[JT][2][NR],
                      __m512i ctrl, __m512 lut) {
    alignas(64) float a[NR][JT][64];
#pragma GCC unroll 4
    for (int jj = 0; jj < JT; ++jj) {
        const int j = j0 + jj;
        const uint8_t* t = rowp + j * TILE_BYTES;
        const int k0 = (j < 2 ? ka : kb) * 32;
#pragma GCC unroll 4
        for (int f = 0; f < 4; ++f) {
            const __m512 sc = face_scales(t + 16 * f);
#pragma GCC unroll 16
            for (int r = 0; r < NR; ++r)
                _mm512_store_ps(&a[r][jj][16 * f], _mm512_mul_ps(sc, load16(x[r] + k0 + (f >> 1) * 16)));
        }
    }
#pragma GCC unroll 2
    for (int fp = 0; fp < 2; ++fp) {
#pragma GCC unroll 4
        for (int i = 0; i < 16; ++i) {
#pragma GCC unroll 4
            for (int jj = 0; jj < JT; ++jj) {
#pragma GCC unroll 2
                for (int h = 0; h < 2; ++h) {
                    const int fr = 16 * (2 * fp + h) + i;
                    const __m512 w = decode_face_row(rowp + (j0 + jj) * TILE_BYTES + 64 + 8 * fr, ctrl, lut);
#pragma GCC unroll 16
                    for (int r = 0; r < NR; ++r)
                        acc[jj][h][r] = _mm512_fmadd_ps(w, _mm512_set1_ps(a[r][jj][fr]), acc[jj][h][r]);
                }
            }
        }
    }
}

// Software prefetch distance in tile rows (0 = rely on the hardware prefetchers). Tunable via q38_set_prefetch.
// 2 measured best (1..3 within ~1-2%; 0 is 4-25% slower at 16-44 threads, 8 is worse than 2).
std::atomic<int> g_prefetch_rows{2};
// Unit order: 0 = largest first, 1 = expert-major, 2 = balanced (largest first, interleaving compute-heavy and
// memory-heavy units), -1 = auto: balanced for calls with at least MULTI_ROW_PAIRS (expert, row) pairs, else largest
// first. Tunable via q38_set_order.
std::atomic<int> g_order_mode{-1};
// Calls with at least this many (expert, row) pairs (prefill chunks; not decode R = 1 or MTP verify R = 5) use the
// multi-row schedule by default: balanced unit order and merged down units.
constexpr int MULTI_ROW_PAIRS = 64;
// Merge the down units of a ring core (its 3 column groups) into one unit when a call has at least this many (expert,
// row) pairs (0 = never). Tunable via q38_set_w2_merge. D11: every call (1): the merged unit reads the core's whole
// 115,200-byte W2 run front to back; at the decode shapes (R = 1 / 2 / 5, real routing) that is 1-3 % faster than
// per column group units (paired A/B, see the lab note 2026-11-27 - q38fn d11 cpu moe bw). Results are bitwise the same.
constexpr int DEFAULT_W2_MERGE_PAIRS = 1;
std::atomic<int> g_w2_merge_pairs{DEFAULT_W2_MERGE_PAIRS};
// Most rows per register-blocked pass of a section (see run_section_rows). Tunable via q38_set_row_block; 3 is the
// original decode-only blocking (all 4 tiles of a tile row at once).
std::atomic<int> g_row_block{MAX_ROW_BLOCK};
// DM1 fine units: calls with at most this many distinct (missed) experts, in the auto unit order, split each section
// by output tiles into parts (0 = never: the pre-DM1 schedule). Few-expert decode calls are latency-bound on the
// longest unit (a 320-tile pair section, then a 200-tile merged down unit); smaller units let more threads share an
// expert. DM1 kbench (real B=1 cuts, 24 threads): 1 missed expert ~64 -> ~42 us, 2: ~66 -> ~60; from 3 on the call is
// bandwidth-bound and the split rows (half tile rows) stream slower (+0-8 %), hence the bound 2. Bitwise the same: every output tile's accumulation chain and reduction order is unchanged. Tunable via
// q38_set_fine_units; QWEN38_CPU_MOE_FINE_UNITS=0 (cpu/moe.py) turns it off.
constexpr int DEFAULT_FINE_MAX_EXPERTS = 2;
std::atomic<int> g_fine_max_experts{DEFAULT_FINE_MAX_EXPERTS};
// parts per gate/up pair section (1 / 2 / 4; half sections take 2 when this is >= 2) and per down column group
// (0 = merged per ring core as without fine units, 1 = one unit per column group, 2 / 4 = split by output tiles).
// DM1 kbench at 1-2 missed experts: 2 / 1 best (4 / x and x / 2 or 4 within ~2 us, merged down units +5-9 us).
constexpr int DEFAULT_FINE_W01_PARTS = 2;
constexpr int DEFAULT_FINE_W2_PARTS = 1;
std::atomic<int> g_fine_w01_parts{DEFAULT_FINE_W01_PARTS};
std::atomic<int> g_fine_w2_parts{DEFAULT_FINE_W2_PARTS};
// a fine unit: bit 7 set, part in bits 5-6, section in bits 0-4 (the expert slot stays in bits 8+)
constexpr uint32_t FINE_UNIT = 0x80;

inline void prefetch_tile_row(const Section& s, const uint8_t* base, int t) {
    const uint8_t* p = base + s.block_off[t / BLOCK_TILE_ROWS] + (t % BLOCK_TILE_ROWS) * TILE_ROW_BYTES;
    for (int i = 0; i < TILE_ROW_BYTES; i += 64) _mm_prefetch(reinterpret_cast<const char*>(p + i), _MM_HINT_T0);
}

// Run one section for NR rows, JT tiles of each packed tile row per pass over a block (4 / JT passes; the passes
// after the first read the block from L1/L2). base = the expert's base pointer in its shard; x[r] = activation row r
// (K elements of XT); out[r] = output row r (floats; written at the section's output columns).
// JT = 4 keeps 8 * NR accumulators (NR <= 3): one decode of a face row feeds NR FMAs. Fewer tiles per pass leave
// room for more rows (JT = 1: 2 * NR accumulators, NR <= 12), so the decode (3 instructions per 16 weights) is shared
// by more FMAs when an expert has many rows (prefill chunks).
template <int JT, int NR, typename XT>
void run_section(const Section& s, const uint8_t* base, const XT* const* x, float* const* out) {
    const __m512i ctrl = nibble_ctrl();
    const __m512 lut = _mm512_load_ps(kCodeLut);
    // Two-level summation: each block (10 tile rows = 320 k values) accumulates from zero in registers and is then
    // added to the section total, which keeps the fp32 error of the K = 2560 sums near a blocked GEMV's.
    alignas(64) __m512 total[4][2][NR];
    const int pf = g_prefetch_rows.load(std::memory_order_relaxed);
    for (int t = 0; t < pf && t < s.ntile_rows; ++t) prefetch_tile_row(s, base, t);
    for (int b = 0; b < s.nblocks; ++b) {
        const uint8_t* bp = base + s.block_off[b];
        const TileRow* rows = s.rows + b * BLOCK_TILE_ROWS;
        for (int j0 = 0; j0 < 4; j0 += JT) {
            __m512 acc[JT][2][NR];
            for (int j = 0; j < JT; ++j)
                for (int h = 0; h < 2; ++h)
                    for (int r = 0; r < NR; ++r) acc[j][h][r] = _mm512_setzero_ps();
            for (int r = 0; r < BLOCK_TILE_ROWS; ++r) {
                // the first pass streams the block in (whole tile rows); later passes hit the cache
                if (j0 == 0 && pf > 0 && b * BLOCK_TILE_ROWS + r + pf < s.ntile_rows)
                    prefetch_tile_row(s, base, b * BLOCK_TILE_ROWS + r + pf);
                tile_part<JT, NR, XT>(bp + r * TILE_ROW_BYTES, x, rows[r].ka, rows[r].kb, j0, acc, ctrl, lut);
            }
            for (int j = 0; j < JT; ++j)
                for (int h = 0; h < 2; ++h)
                    for (int r = 0; r < NR; ++r)
                        total[j0 + j][h][r] = b == 0 ? acc[j][h][r] : _mm512_add_ps(total[j0 + j][h][r], acc[j][h][r]);
        }
    }
    if (s.pattern == 4) {
        for (int r = 0; r < NR; ++r)
            for (int j = 0; j < 4; ++j)
                for (int h = 0; h < 2; ++h) _mm512_storeu_ps(out[r] + s.out_col[j] + 16 * h, total[j][h][r]);
    } else {
        for (int r = 0; r < NR; ++r)
            for (int j = 0; j < 2; ++j)
                for (int h = 0; h < 2; ++h)
                    _mm512_storeu_ps(out[r] + s.out_col[j] + 16 * h,
                                     _mm512_add_ps(total[j][h][r], total[j + 2][h][r]));
    }
}

template <typename XT>
void run_rows(const Section& s, const uint8_t* base, const XT* const* x, float* const* out, int n) {
    switch (n) {
        case 1: run_section<4, 1, XT>(s, base, x, out); break;
        case 2: run_section<4, 2, XT>(s, base, x, out); break;
        case 3: run_section<4, 3, XT>(s, base, x, out); break;
        case 4: run_section<2, 4, XT>(s, base, x, out); break;
        case 5: run_section<2, 5, XT>(s, base, x, out); break;
        case 6: run_section<2, 6, XT>(s, base, x, out); break;
        case 7: run_section<1, 7, XT>(s, base, x, out); break;
        case 8: run_section<1, 8, XT>(s, base, x, out); break;
        case 9: run_section<1, 9, XT>(s, base, x, out); break;
        case 10: run_section<1, 10, XT>(s, base, x, out); break;
        case 11: run_section<1, 11, XT>(s, base, x, out); break;
        default: run_section<1, 12, XT>(s, base, x, out); break;
    }
}

template <typename XT>
void run_section_rows(const Section& s, const uint8_t* base, const XT* const* x, float* const* out, int nr) {
    const int block = std::clamp(g_row_block.load(std::memory_order_relaxed), 1, MAX_ROW_BLOCK);
    int done = 0;
    while (done < nr) {
        const int left = nr - done;
        // split into passes of at most `block` rows, as even as possible (block 3: 4 -> 2+2, 5 -> 3+2, 7 -> 3+2+2)
        const int chunks = (left + block - 1) / block;
        const int n = (left + chunks - 1) / chunks;
        run_rows<XT>(s, base, x + done, out + done, n);
        done += n;
    }
}

// DM1 (fine units): tiles t0, t0 + step, ... (nt of them) of one section, one tile per pass over a block (JT = 1), NR
// rows. Each accumulator gets exactly run_section's FMA chain (tile_part's order is independent of JT and NR) and
// the same block-by-block total, so the outputs are bitwise run_section's. pattern 4: the tiles' own output columns;
// pattern 2: one output slot (t0 = slot, nt = 2, step = 2: total[slot] + total[slot + 2], as run_section adds them).
template <int NR, typename XT>
void run_section_tiles(const Section& s, const uint8_t* base, const XT* const* x, float* const* out, int t0, int nt,
                       int step) {
    const __m512i ctrl = nibble_ctrl();
    const __m512 lut = _mm512_load_ps(kCodeLut);
    alignas(64) __m512 total[4][2][NR];
    const int pf = g_prefetch_rows.load(std::memory_order_relaxed);
    auto prefetch = [&](int t) {
        const uint8_t* p = base + s.block_off[t / BLOCK_TILE_ROWS] + (t % BLOCK_TILE_ROWS) * TILE_ROW_BYTES;
        for (int i = 0; i < nt; ++i) {
            const uint8_t* q = p + (t0 + i * step) * TILE_BYTES;
            for (int o = 0; o < TILE_BYTES; o += 64) _mm_prefetch(reinterpret_cast<const char*>(q + o), _MM_HINT_T0);
        }
    };
    for (int t = 0; t < pf && t < s.ntile_rows; ++t) prefetch(t);
    for (int b = 0; b < s.nblocks; ++b) {
        const uint8_t* bp = base + s.block_off[b];
        const TileRow* rows = s.rows + b * BLOCK_TILE_ROWS;
        for (int i = 0; i < nt; ++i) {
            const int j = t0 + i * step;
            __m512 acc[1][2][NR];
            for (int h = 0; h < 2; ++h)
                for (int r = 0; r < NR; ++r) acc[0][h][r] = _mm512_setzero_ps();
            for (int r = 0; r < BLOCK_TILE_ROWS; ++r) {
                if (i == 0 && pf > 0 && b * BLOCK_TILE_ROWS + r + pf < s.ntile_rows)
                    prefetch(b * BLOCK_TILE_ROWS + r + pf);
                tile_part<1, NR, XT>(bp + r * TILE_ROW_BYTES, x, rows[r].ka, rows[r].kb, j, acc, ctrl, lut);
            }
            for (int h = 0; h < 2; ++h)
                for (int r = 0; r < NR; ++r)
                    total[j][h][r] = b == 0 ? acc[0][h][r] : _mm512_add_ps(total[j][h][r], acc[0][h][r]);
        }
    }
    if (s.pattern == 4) {
        for (int r = 0; r < NR; ++r)
            for (int i = 0; i < nt; ++i) {
                const int j = t0 + i * step;
                for (int h = 0; h < 2; ++h) _mm512_storeu_ps(out[r] + s.out_col[j] + 16 * h, total[j][h][r]);
            }
    } else {
        for (int r = 0; r < NR; ++r)
            for (int h = 0; h < 2; ++h)
                _mm512_storeu_ps(out[r] + s.out_col[t0] + 16 * h, _mm512_add_ps(total[t0][h][r], total[t0 + 2][h][r]));
    }
}

// One part of a section, all nr rows (passes of at most the row block, split as run_section_rows splits them; a row's
// bits do not depend on the split). parts: the section's part count (pattern 4: 4 / parts contiguous tiles per part;
// pattern 2: 2 parts, one output slot each).
template <typename XT>
void run_section_part(const Section& s, const uint8_t* base, const XT* const* x, float* const* out, int nr, int part,
                      int parts) {
    int t0, nt, step;
    if (s.pattern == 4) {
        nt = 4 / parts;
        t0 = part * nt;
        step = 1;
    } else {
        t0 = part;
        nt = 2;
        step = 2;
    }
    const int block = std::clamp(g_row_block.load(std::memory_order_relaxed), 1, MAX_ROW_BLOCK);
    int done = 0;
    while (done < nr) {
        const int left = nr - done;
        const int chunks = (left + block - 1) / block;
        const int n = (left + chunks - 1) / chunks;
        const XT* const* xs = x + done;
        float* const* os = out + done;
        switch (n) {
            case 1: run_section_tiles<1, XT>(s, base, xs, os, t0, nt, step); break;
            case 2: run_section_tiles<2, XT>(s, base, xs, os, t0, nt, step); break;
            case 3: run_section_tiles<3, XT>(s, base, xs, os, t0, nt, step); break;
            case 4: run_section_tiles<4, XT>(s, base, xs, os, t0, nt, step); break;
            case 5: run_section_tiles<5, XT>(s, base, xs, os, t0, nt, step); break;
            case 6: run_section_tiles<6, XT>(s, base, xs, os, t0, nt, step); break;
            case 7: run_section_tiles<7, XT>(s, base, xs, os, t0, nt, step); break;
            case 8: run_section_tiles<8, XT>(s, base, xs, os, t0, nt, step); break;
            case 9: run_section_tiles<9, XT>(s, base, xs, os, t0, nt, step); break;
            case 10: run_section_tiles<10, XT>(s, base, xs, os, t0, nt, step); break;
            case 11: run_section_tiles<11, XT>(s, base, xs, os, t0, nt, step); break;
            default: run_section_tiles<12, XT>(s, base, xs, os, t0, nt, step); break;
        }
        done += n;
    }
}

// exp(x) for x <= 0 range-reduced polynomial (Cephes expf coefficients, ~1 ulp), scaled with vscalefps.
inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.7f)), _mm512_set1_ps(-104.f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894E-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201E-1f));
    const __m512 r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.f)));
    return _mm512_scalef_ps(p, n);
}

// h[i] = silu(g[i]) * u[i] = g / (1 + exp(-g)) * u
void swiglu_row(const float* gu, float* h) {
    for (int i = 0; i < INTER; i += 16) {
        const __m512 g = _mm512_loadu_ps(gu + i);
        const __m512 u = _mm512_loadu_ps(gu + INTER + i);
        const __m512 e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), g));
        const __m512 s = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.f), e));
        _mm512_storeu_ps(h + i, _mm512_mul_ps(s, u));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Thread pool
// ------------------------------------------------------------------------------------------------------------------

long futex_op(std::atomic<uint32_t>* addr, int op, uint32_t val) {
    return syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), op, val, nullptr, nullptr, 0);
}

double tsc_per_us() {
    static const double v = [] {
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t c0 = __rdtsc();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(20)) {
        }
        const uint64_t c1 = __rdtsc();
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        return double(c1 - c0) / us;
    }();
    return v;
}

struct Job {
    // Claim and run units until none is left. Runs on pool workers, possibly late (after the call it was woken for
    // has completed): it must only touch state that lives until Pool::shutdown() has joined the workers, and never
    // the Pool's owner (`nthreads` is passed in for that reason).
    virtual void run(int tid, int nthreads) = 0;
    virtual void wait() = 0;  // caller: until the published call is complete
};

void spin_pause(uint32_t& spins) {
    // pause, and yield now and then so a preempted thread sharing this CPU can finish its unit
    if (++spins % 4096 == 0)
        sched_yield();
    else
        _mm_pause();
}

// D13: calls of at most this many rows run on the workers only; the calling thread (worker 0) just waits. A caller
// that does not stream expert data keeps its own caches warm for what it does right after the call (the host-routed
// cut's image, the ttnn write: ~3-10 us less per decode cut). At R = 1 / 2 the call is bandwidth-bound and takes the
// same time on one worker fewer; at R = 5 it was ~3 % slower, so larger calls kept the caller working. D43: on the
// current kernel the MTP verify calls (R = 5 at B=1, R = 10 at B=2) take the same time with the caller idle (CPU
// replay of real cuts, 24 threads: within the +-3 % noise) and the cut's write runs warm (25 -> 14 us on the cards),
// so the bound is 10. 0 = the caller always works. Results are bitwise the same either way (work units are reduced in a
// fixed order).
constexpr int DEFAULT_CALLER_IDLE_ROWS = 10;
std::atomic<int> g_caller_idle_rows{DEFAULT_CALLER_IDLE_ROWS};

struct Pool {
    int nthreads = 1;  // including the caller (worker 0)
    std::vector<std::thread> threads;
    std::vector<int> cpus;
    alignas(64) std::atomic<uint32_t> gen{0};
    alignas(64) std::atomic<int> sleepers{0};
    alignas(64) std::atomic<Job*> job{nullptr};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> spin_ticks{0};
    std::atomic<int> started{0};

    Pool(int n, const std::vector<int>& cpu_list, double spin_us) : nthreads(std::max(1, n)), cpus(cpu_list) {
        set_spin_us(spin_us);
        for (int i = 1; i < nthreads; ++i) threads.emplace_back([this, i] { worker(i); });
        while (started.load() < nthreads - 1) std::this_thread::yield();
    }

    ~Pool() { shutdown(); }

    // Stop and join every worker. Idempotent. Must run before anything a worker may touch is freed: the owner calls
    // it explicitly while the Pool (and its own state) is still fully alive.
    void shutdown() {
        if (stop.exchange(true, std::memory_order_seq_cst)) {
            for (auto& t : threads)
                if (t.joinable()) t.join();
            return;
        }
        gen.fetch_add(1, std::memory_order_seq_cst);
        futex_op(&gen, FUTEX_WAKE_PRIVATE, INT_MAX);
        for (auto& t : threads)
            if (t.joinable()) t.join();
        job.store(nullptr, std::memory_order_release);
    }

    void set_spin_us(double us) { spin_ticks.store(uint64_t(std::max(0.0, us) * tsc_per_us())); }

    void pin(int i) {
        if (cpus.empty()) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpus[size_t(i - 1) % cpus.size()], &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    // Wake up to `count` sleepers (each woken worker wakes two more: a wake-up tree instead of one long syscall).
    void wake_some(int count) {
        if (sleepers.load(std::memory_order_seq_cst) > 0) futex_op(&gen, FUTEX_WAKE_PRIVATE, uint32_t(count));
    }

    void worker(int tid) {
        pin(tid);
        uint32_t seen = gen.load(std::memory_order_acquire);
        started.fetch_add(1);
        for (;;) {
            uint64_t deadline = __rdtsc() + spin_ticks.load(std::memory_order_relaxed);
            uint32_t g;
            while ((g = gen.load(std::memory_order_acquire)) == seen) {
                if (__rdtsc() < deadline) {
                    _mm_pause();
                    continue;
                }
                sleepers.fetch_add(1, std::memory_order_seq_cst);
                if (gen.load(std::memory_order_seq_cst) == seen) futex_op(&gen, FUTEX_WAIT_PRIVATE, seen);
                sleepers.fetch_sub(1, std::memory_order_seq_cst);
                deadline = __rdtsc() + spin_ticks.load(std::memory_order_relaxed);
            }
            seen = g;
            if (stop.load(std::memory_order_acquire)) return;
            wake_some(2);
            if (Job* j = job.load(std::memory_order_acquire)) j->run(tid, nthreads);
        }
    }

    void notify() {
        gen.fetch_add(1, std::memory_order_seq_cst);
        wake_some(2);
    }

    // Publish j (its work lists must already be published), work on it, return when it is complete.
    // Publish j and wake the workers (the caller does not work on it; it must call j->wait() before the next call).
    void start(Job* j) {
        job.store(j, std::memory_order_release);
        if (nthreads > 1) notify();
    }

    void run(Job* j, bool caller_works = true) {
        start(j);
        if (nthreads == 1 || caller_works) j->run(0, nthreads);
        j->wait();
    }
};

// A work list claimed by fetch_add: the word packs (limit << 32 | next index). A claim is valid iff the returned
// index < the returned limit; the plan it refers to is the one published with that word, which cannot be replaced
// before the call completes (and the call cannot complete while a claimed unit is unfinished).
struct alignas(64) WorkList {
    std::atomic<uint64_t> word{0};
    void publish(uint32_t limit) { word.store(uint64_t(limit) << 32, std::memory_order_release); }
    // Claims up to `want` consecutive units ("guided": fewer while little is left); returns the first index and sets
    // count, or returns -1. `ways` = threads competing.
    int claim(int ways, int& count) {
        const uint64_t peek = word.load(std::memory_order_relaxed);
        const uint32_t idx = uint32_t(peek), limit = uint32_t(peek >> 32);
        if (idx >= limit) return -1;  // exhausted: don't push the index further
        const uint32_t want = std::clamp<uint32_t>((limit - idx) / uint32_t(4 * ways), 1u, 8u);
        const uint64_t w = word.fetch_add(want, std::memory_order_acquire);
        const uint32_t got = uint32_t(w), lim = uint32_t(w >> 32);
        if (got >= lim) return -1;
        count = int(std::min(want, lim - got));
        return int(got);
    }
};

struct alignas(64) PaddedCounter {
    std::atomic<int> v{0};
    char pad[64 - sizeof(std::atomic<int>)];
};

// ------------------------------------------------------------------------------------------------------------------
// MoE engine
// ------------------------------------------------------------------------------------------------------------------

struct LayerSlot {
    bool set = false;
    const Tables* tab = nullptr;  // the section tables of the layer's file layout (tables(bank_experts))
    const uint8_t* w01[NUM_GROUPS] = {};
    const uint8_t* w2[NUM_GROUPS] = {};
    // M5 C1 (expert cache prototype): experts the device computes for this layer (q38_set_layer_mask). Their (row, k)
    // entries are dropped from the plan: the call returns the routed sum of the other (missed) experts only.
    bool masked = false;
    uint8_t cached[NUM_EXPERTS] = {};
};

struct Mapping {
    void* addr = nullptr;
    size_t size = 0;
};

enum DType : int { DT_F32 = 0, DT_BF16 = 1, DT_I16 = 2, DT_I32 = 3, DT_I64 = 4, DT_U16 = 5 };

struct Engine;

struct CallJob final : Job {
    Engine* eng = nullptr;
    void run(int tid, int nthreads) override;
    void wait() override;
};

struct Engine {
    std::unique_ptr<Pool> pool;
    std::vector<LayerSlot> layers;
    std::vector<Mapping> mappings;
    CallJob job;
    std::string error;

    // ---- per-call plan (written by the caller before the job is published) ----
    const LayerSlot* layer = nullptr;
    const void* hidden = nullptr;
    int hidden_dtype = DT_F32;
    size_t hidden_stride = HIDDEN;  // elements between hidden rows (HIDDEN, or a packed readback row's width)
    float* out = nullptr;
    int R = 0;
    int U = 0;  // unique experts
    int P = 0;  // (expert, row) pairs
    int16_t expert_slot[NUM_EXPERTS];
    int expert_id[MAX_PAIRS];
    int expert_nr[MAX_PAIRS];
    int expert_p0[MAX_PAIRS];
    int pair_row[MAX_PAIRS];
    int row_pair[MAX_ROWS][TOPK];
    float row_score[MAX_ROWS][TOPK];
    // pairs are grouped by expert: build in two passes
    int tmp_cnt[MAX_PAIRS];
    uint32_t units1[MAX_PAIRS * W01_SECTIONS];
    uint32_t units2[MAX_PAIRS * W2_SECTIONS];
    uint32_t units_tmp[MAX_PAIRS * W2_SECTIONS];
    // fine unit lists (calls of at most MAX_FINE_EXPERTS experts): 8 x 4 + 4 x 2 gate/up, 16 x 4 + 8 x 2 down per expert
    static constexpr int MAX_FINE_EXPERTS = 64;
    uint32_t fine1[MAX_FINE_EXPERTS * 40];
    uint32_t fine2[MAX_FINE_EXPERTS * 80];
    const uint32_t* list1_units = units1;
    const uint32_t* list2_units = units2;
    int n1 = 0, n2 = 0;
    int fine_w01 = 1, fine_w2 = 0;  // this call's part counts (fine_w01 1: no fine units)
    WorkList list1, list2;
    alignas(64) std::atomic<int> remaining{0};  // output column groups not yet reduced into out
    PaddedCounter cnt1[MAX_PAIRS];
    PaddedCounter cnt2[W2_SECTIONS];
    int order[MAX_PAIRS];

    float* gu = nullptr;  // [MAX_PAIRS][1280]
    float* hbuf = nullptr;  // [MAX_PAIRS][640]
    float* ybuf = nullptr;  // [MAX_PAIRS][2560]

    Engine(int nthreads, const std::vector<int>& cpus, double spin_us, int nlayers) {
        layers.resize(size_t(nlayers));
        for (auto& s : expert_slot) s = -1;
        auto alloc = [](size_t floats) {
            void* p = nullptr;
            if (posix_memalign(&p, 64, floats * sizeof(float)) != 0) throw std::bad_alloc();
            std::memset(p, 0, floats * sizeof(float));
            return static_cast<float*>(p);
        };
        gu = alloc(size_t(MAX_PAIRS) * 2 * INTER);
        hbuf = alloc(size_t(MAX_PAIRS) * INTER);
        ybuf = alloc(size_t(MAX_PAIRS) * HIDDEN);
        job.eng = this;
        (void)tables(GROUP_EXPERTS);
        (void)tables(2 * GROUP_EXPERTS);
        (void)tsc_per_us();
        pool = std::make_unique<Pool>(nthreads, cpus, spin_us);
    }

    ~Engine() {
        // Join the workers first, with `pool` still set: a late worker may still be inside run_job (it reads the
        // work lists and, until this fix, `pool->nthreads`: std::unique_ptr::reset() nulls the pointer *before*
        // ~Pool joins, so that read was a null dereference). Only then free scratch and unmap.
        pool->shutdown();
        pool.reset();
        free(gu);
        free(hbuf);
        free(ybuf);
        for (auto& m : mappings)
            if (m.addr) munmap(m.addr, m.size);
    }

    template <typename XT>
    void phase1_unit(uint32_t unit) {
        const int u = int(unit >> 8);
        const int sec = int(unit & (FINE_UNIT - 1));
        const int e = expert_id[u];
        const int g = e / GROUP_EXPERTS, l = e % GROUP_EXPERTS;
        const uint8_t* base = layer->w01[g] + uint64_t(l) * W01_EXPERT_RUN;
        const int nr = expert_nr[u], p0 = expert_p0[u];
        const XT* x[MAX_PAIRS];
        float* o[MAX_PAIRS];
        for (int i = 0; i < nr; ++i) {
            x[i] = static_cast<const XT*>(hidden) + size_t(pair_row[p0 + i]) * hidden_stride;
            o[i] = gu + size_t(p0 + i) * 2 * INTER;
        }
        if (unit & FINE_UNIT) {
            const Section& s = layer->tab->w01[sec & 0x1f];
            run_section_part<XT>(s, base, x, o, nr, int((unit >> 5) & 3), s.pattern == 4 ? fine_w01 : 2);
        } else {
            run_section_rows<XT>(layer->tab->w01[sec], base, x, o, nr);
        }
        // cnt1 starts at the expert's unit count + 1: the last unit brings it to 1, computes h, then releases it with 0
        if (cnt1[u].v.fetch_sub(1, std::memory_order_acq_rel) == 2) {
            for (int i = 0; i < nr; ++i) swiglu_row(gu + size_t(p0 + i) * 2 * INTER, hbuf + size_t(p0 + i) * INTER);
            cnt1[u].v.store(0, std::memory_order_release);
        }
    }

    // A phase-2 unit is one down section (sec < W2_SECTIONS) or, merged, all three column groups of one ring core
    // (sec = W2_SECTIONS + core: the core's whole 115,200-byte run, read front to back).
    void phase2_unit(uint32_t unit) {
        const int u = int(unit >> 8);
        const int sec = int(unit & (FINE_UNIT - 1));
        const int e = expert_id[u];
        const int g = e / GROUP_EXPERTS, l = e % GROUP_EXPERTS;
        const uint8_t* base = layer->w2[g] + uint64_t(l) * W2_EXPERT_RUN;
        const int nr = expert_nr[u], p0 = expert_p0[u];
        uint32_t spins = 0;
        while (cnt1[u].v.load(std::memory_order_acquire) != 0) spin_pause(spins);
        const float* x[MAX_PAIRS];
        float* o[MAX_PAIRS];
        for (int i = 0; i < nr; ++i) {
            x[i] = hbuf + size_t(p0 + i) * INTER;
            o[i] = ybuf + size_t(p0 + i) * HIDDEN;
        }
        if (unit & FINE_UNIT) {
            const int sc = sec & 0x1f;
            const Section& s = layer->tab->w2[sc];
            run_section_part<float>(s, base, x, o, nr, int((unit >> 5) & 3), s.pattern == 4 ? fine_w2 : 2);
            if (cnt2[sc].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                reduce_group(sc);
                remaining.fetch_sub(1, std::memory_order_acq_rel);
            }
            return;
        }
        const int s0 = sec < W2_SECTIONS ? sec : (sec - W2_SECTIONS) * 3;
        const int s1 = sec < W2_SECTIONS ? sec + 1 : s0 + 3;
        for (int sc = s0; sc < s1; ++sc) {
            run_section_rows<float>(layer->tab->w2[sc], base, x, o, nr);
            if (cnt2[sc].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                reduce_group(sc);
                remaining.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }

    void reduce_group(int sec) {
        const int c0 = tables().w2_group_col0[sec];
        const int nc = tables().w2_group_ncols[sec];
        for (int r = 0; r < R; ++r) {
            float* o = out + size_t(r) * HIDDEN + c0;
            for (int c = 0; c < nc; c += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_set1_ps(row_score[r][0]),
                                           _mm512_loadu_ps(ybuf + size_t(row_pair[r][0]) * HIDDEN + c0 + c));
                for (int k = 1; k < TOPK; ++k)
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(row_score[r][k]),
                                          _mm512_loadu_ps(ybuf + size_t(row_pair[r][k]) * HIDDEN + c0 + c), acc);
                _mm512_storeu_ps(o + c, acc);
            }
        }
    }

    void run_job(int ways) {
        int count = 0;
        for (int i; (i = list1.claim(ways, count)) >= 0;)
            for (int j = i; j < i + count; ++j) {
                if (hidden_dtype == DT_BF16)
                    phase1_unit<uint16_t>(list1_units[j]);
                else
                    phase1_unit<float>(list1_units[j]);
            }
        for (int i; (i = list2.claim(ways, count)) >= 0;)
            for (int j = i; j < i + count; ++j) phase2_unit(list2_units[j]);
    }

    void wait_complete() {
        uint32_t spins = 0;
        while (remaining.load(std::memory_order_acquire) != 0) spin_pause(spins);
    }

    // Unit tiles (bytes / 576) and compute (in FMA-row units per face row: decode share + rows).
    int unit_tiles(uint32_t unit, bool w01) const {
        if (!w01 && int(unit & 0xff) >= W2_SECTIONS) return int(W2_EXPERT_RUN / TILE_BYTES);  // merged: 200 tiles
        const Section& sc = w01 ? tables().w01[unit & 0xff] : tables().w2[unit & 0xff];
        return sc.ntile_rows * ROW_TILES;
    }

    // Reorder a largest-first unit list so that compute-heavy units (many rows) and memory-heavy units (1-2 rows) run
    // side by side: greedily take from the front (most rows) while the cumulative compute share is behind the
    // cumulative byte share, else from the back. The list still starts with the largest units, and ends with
    // medium-sized ones.
    void balance(uint32_t* units, int n, bool w01) {
        double ctot = 0, btot = 0;
        for (int i = 0; i < n; ++i) {
            const double t = unit_tiles(units[i], w01);
            btot += t;
            ctot += t * (2.0 + expert_nr[units[i] >> 8]);
        }
        int f = 0, b = n - 1, k = 0;
        double c = 0, by = 0;
        while (f <= b) {
            const bool front = c * btot <= by * ctot;
            const uint32_t u = front ? units[f++] : units[b--];
            const double t = unit_tiles(u, w01);
            by += t;
            c += t * (2.0 + expert_nr[u >> 8]);
            units_tmp[k++] = u;
        }
        std::memcpy(units, units_tmp, sizeof(uint32_t) * size_t(n));
    }

    // Build the plan; returns 0 or a negative error code. Row r's indices / scores start idx_stride / score_stride
    // elements after row r-1's (TOPK for [R, 10] tensors; the readback row width for a packed readback).
    int plan(const void* indices, int idx_dtype, const void* scores, int score_dtype, size_t idx_stride,
             size_t score_stride) {
        // gather (row, k) -> expert
        int eid[MAX_ROWS][TOPK];
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < TOPK; ++k) {
                const size_t o = size_t(r) * idx_stride + k;
                const size_t os = size_t(r) * score_stride + k;
                long long e;
                switch (idx_dtype) {
                    case DT_I16: e = static_cast<const int16_t*>(indices)[o]; break;
                    case DT_U16: e = static_cast<const uint16_t*>(indices)[o]; break;
                    case DT_I32: e = static_cast<const int32_t*>(indices)[o]; break;
                    case DT_I64: e = static_cast<const int64_t*>(indices)[o]; break;
                    default: return -3;
                }
                if (e < 0 || e >= NUM_EXPERTS) {
                    error = "expert index " + std::to_string(e) + " at [" + std::to_string(r) + "," +
                            std::to_string(k) + "] is outside [0, 512)";
                    return -4;
                }
                eid[r][k] = layer->masked && layer->cached[e] ? -1 : int(e);
                float s;
                switch (score_dtype) {
                    case DT_F32: s = static_cast<const float*>(scores)[os]; break;
                    case DT_BF16: {
                        const uint32_t b = uint32_t(static_cast<const uint16_t*>(scores)[os]) << 16;
                        std::memcpy(&s, &b, 4);
                        break;
                    }
                    default: return -3;
                }
                row_score[r][k] = s;
            }
        // unique experts in first-seen order and their row counts
        U = 0;
        bool dropped = false;
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < TOPK; ++k) {
                const int e = eid[r][k];
                if (e < 0) {
                    dropped = true;
                    continue;
                }
                if (expert_slot[e] < 0) {
                    expert_slot[e] = int16_t(U);
                    expert_id[U] = e;
                    expert_nr[U] = 0;
                    ++U;
                }
                ++expert_nr[expert_slot[e]];
            }
        P = 0;
        for (int u = 0; u < U; ++u) {
            expert_p0[u] = P;
            tmp_cnt[u] = 0;
            P += expert_nr[u];
        }
        // a dropped (cached) entry reads the zero pair P (score 0 x 0: adds +0 to the row's sum)
        if (dropped) std::memset(ybuf + size_t(P) * HIDDEN, 0, sizeof(float) * HIDDEN);
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < TOPK; ++k) {
                if (eid[r][k] < 0) {
                    row_pair[r][k] = P;
                    row_score[r][k] = 0.0f;
                    continue;
                }
                const int u = expert_slot[eid[r][k]];
                const int p = expert_p0[u] + tmp_cnt[u]++;
                pair_row[p] = r;
                row_pair[r][k] = p;
            }
        if (U == 0) return 0;  // every entry cached: routed() writes zeros
        for (int u = 0; u < U; ++u) expert_slot[expert_id[u]] = -1;

        // order experts by pair count, descending (counting sort; stable). A pair count is <= R for distinct top-k
        // rows; a row listing an expert twice (summed, like the oracle) can push it up to R * TOPK.
        int bucket[MAX_PAIRS + 1] = {};
        for (int u = 0; u < U; ++u) ++bucket[MAX_PAIRS - expert_nr[u]];
        int acc = 0;
        for (int b = 0; b <= MAX_PAIRS; ++b) {
            const int c = bucket[b];
            bucket[b] = acc;
            acc += c;
        }
        for (int u = 0; u < U; ++u) order[bucket[MAX_PAIRS - expert_nr[u]]++] = u;

        // DM1: few experts -> fine units (expert-major, experts by pair count desc)
        const int fine_max = std::min(g_fine_max_experts.load(std::memory_order_relaxed), int(MAX_FINE_EXPERTS));
        const int w01p = g_fine_w01_parts.load(std::memory_order_relaxed);
        if (U <= fine_max && w01p > 1 && g_order_mode.load(std::memory_order_relaxed) == -1) {
            fine_w01 = w01p;
            fine_w2 = g_fine_w2_parts.load(std::memory_order_relaxed);
            n1 = 0;
            n2 = 0;
            for (int i = 0; i < U; ++i) {
                const uint32_t u = uint32_t(order[i]) << 8;
                for (int sec = 0; sec < W01_SECTIONS; ++sec) {
                    const int parts = sec < RING ? fine_w01 : 2;
                    for (int p = 0; p < parts; ++p) fine1[n1++] = u | FINE_UNIT | uint32_t(p << 5) | uint32_t(sec);
                }
                if (fine_w2 == 0) {
                    for (int c = 0; c < RING; ++c) fine2[n2++] = u | uint32_t(W2_SECTIONS + c);
                } else {
                    for (int sec = 0; sec < W2_SECTIONS; ++sec) {
                        if (fine_w2 == 1) {
                            fine2[n2++] = u | uint32_t(sec);
                            continue;
                        }
                        const int parts = tables().w2[sec].pattern == 4 ? fine_w2 : 2;
                        for (int p = 0; p < parts; ++p) fine2[n2++] = u | FINE_UNIT | uint32_t(p << 5) | uint32_t(sec);
                    }
                }
            }
            const int per1 = n1 / U;
            for (int u = 0; u < U; ++u) cnt1[u].v.store(per1 + 1, std::memory_order_relaxed);
            for (int s = 0; s < W2_SECTIONS; ++s) {
                const int parts = fine_w2 < 2 ? 1 : (tables().w2[s].pattern == 4 ? fine_w2 : 2);
                cnt2[s].v.store(U * parts, std::memory_order_relaxed);
            }
            remaining.store(W2_SECTIONS, std::memory_order_relaxed);
            list1_units = fine1;
            list2_units = fine2;
            list2.publish(uint32_t(n2));
            list1.publish(uint32_t(n1));
            return 0;
        }
        list1_units = units1;
        list2_units = units2;

        auto cost = [](int tiles, int nr) { return tiles * (3 + nr); };
        n1 = 0;
        n2 = 0;
        int mode = g_order_mode.load(std::memory_order_relaxed);
        if (mode < 0) mode = P >= MULTI_ROW_PAIRS ? 2 : 0;
        if (mode == 1) {
            // expert-major: each expert's sections back to back (big first), experts by pair count desc. Experts
            // finish phase 1 one after another, so their down units can start while phase 1 drains.
            for (int i = 0; i < U; ++i) {
                const uint32_t u = uint32_t(order[i]) << 8;
                for (int sec = 0; sec < W01_SECTIONS; ++sec) units1[n1++] = u | uint32_t(sec);
                for (int q = 0; q < 16; ++q) units2[n2++] = u | uint32_t((q / 2) * 3 + (q % 2));
                for (int c = 0; c < RING; ++c) units2[n2++] = u | uint32_t(c * 3 + 2);
            }
        } else {
            // largest first: pair sections (320 tiles) and half sections (160 tiles) merged by cost
            int ia = 0, ib = 0;  // ia over (order x 8 pair sections), ib over (order x 4 half sections)
            int na = U * 8, nb = U * 4;
            while (ia < na || ib < nb) {
                const int ua = ia < na ? order[ia / 8] : -1;
                const int ub = ib < nb ? order[ib / 4] : -1;
                const bool take_a = ib >= nb || (ia < na && cost(320, expert_nr[ua]) >= cost(160, expert_nr[ub]));
                if (take_a) {
                    units1[n1++] = (uint32_t(ua) << 8) | uint32_t(ia % 8);
                    ++ia;
                } else {
                    units1[n1++] = (uint32_t(ub) << 8) | uint32_t(8 + ib % 4);
                    ++ib;
                }
            }
            // down: (core, column group 0/1) 80 tiles, (core, group 2) 40 tiles
            ia = 0, ib = 0, na = U * 16, nb = U * 8;
            while (ia < na || ib < nb) {
                const int ua = ia < na ? order[ia / 16] : -1;
                const int ub = ib < nb ? order[ib / 8] : -1;
                const bool take_a = ib >= nb || (ia < na && cost(80, expert_nr[ua]) >= cost(40, expert_nr[ub]));
                if (take_a) {
                    const int q = ia % 16;  // core q/2, group q%2
                    units2[n2++] = (uint32_t(ua) << 8) | uint32_t((q / 2) * 3 + (q % 2));
                    ++ia;
                } else {
                    const int c = ib % 8;
                    units2[n2++] = (uint32_t(ub) << 8) | uint32_t(c * 3 + 2);
                    ++ib;
                }
            }
        }
        const int merge = g_w2_merge_pairs.load(std::memory_order_relaxed);
        if (merge > 0 && P >= merge) {
            // merged down units: (expert, ring core), experts by pair count desc
            n2 = 0;
            for (int i = 0; i < U; ++i)
                for (int c = 0; c < RING; ++c) units2[n2++] = (uint32_t(order[i]) << 8) | uint32_t(W2_SECTIONS + c);
        }
        if (mode == 2) {
            balance(units1, n1, true);
            balance(units2, n2, false);
        }
        for (int u = 0; u < U; ++u) cnt1[u].v.store(W01_SECTIONS + 1, std::memory_order_relaxed);
        for (int s = 0; s < W2_SECTIONS; ++s) cnt2[s].v.store(U, std::memory_order_relaxed);
        remaining.store(W2_SECTIONS, std::memory_order_relaxed);
        // publish: phase 2 first (its units wait on their expert), then phase 1 (release orders the whole plan)
        list2.publish(uint32_t(n2));
        list1.publish(uint32_t(n1));
        return 0;
    }

    bool pending = false;  // an asynchronous call (routed(..., async=true) returned 1) not yet waited for

    // Wait for a pending asynchronous call (no-op otherwise).
    void finish() {
        if (pending) {
            job.wait();
            pending = false;
        }
    }

    // Returns 0 when the call is complete, 1 when `async` started it on the workers only (an idle-caller call, see
    // g_caller_idle_rows; the caller must finish() before reading `output` or making another call), < 0 on error.
    int routed(int slot, const void* hid, int hdtype, int rows, const void* indices, int idx_dtype,
               const void* scores, int score_dtype, float* output, size_t hstride = HIDDEN, size_t istride = TOPK,
               size_t sstride = TOPK, bool async = false) {
        finish();
        if (slot < 0 || size_t(slot) >= layers.size() || !layers[size_t(slot)].set) {
            error = "layer slot " + std::to_string(slot) + " is not registered";
            return -1;
        }
        if (rows < 0 || rows > MAX_ROWS) {
            error = "rows must be in [0, " + std::to_string(MAX_ROWS) + "], got " + std::to_string(rows);
            return -2;
        }
        if (hdtype != DT_F32 && hdtype != DT_BF16) {
            error = "hidden dtype must be fp32 or bf16";
            return -3;
        }
        if (rows == 0) return 0;
        layer = &layers[size_t(slot)];
        hidden = hid;
        hidden_dtype = hdtype;
        hidden_stride = hstride;
        out = output;
        R = rows;
        const int rc = plan(indices, idx_dtype, scores, score_dtype, istride, sstride);
        if (rc != 0) {
            if (error.empty()) error = "unsupported indices/scores dtype";
            return rc;
        }
        if (U == 0) {  // M5 C1: every entry is cached (computed on the device): the missed experts' sum is zero
            for (int r = 0; r < R; ++r) std::memset(out + size_t(r) * HIDDEN, 0, sizeof(float) * HIDDEN);
            return 0;
        }
        const bool caller_idle = R <= g_caller_idle_rows.load(std::memory_order_relaxed) && pool->nthreads > 1;
        if (async && caller_idle) {
            pool->start(&job);
            pending = true;
            return 1;
        }
        pool->run(&job, !caller_idle);
        return 0;
    }
};

void CallJob::run(int, int nthreads) { eng->run_job(nthreads); }
void CallJob::wait() { eng->wait_complete(); }

thread_local std::string g_last_error;

}  // namespace

// ------------------------------------------------------------------------------------------------------------------
// C ABI
// ------------------------------------------------------------------------------------------------------------------

extern "C" {

const char* q38_last_error() { return g_last_error.c_str(); }

int q38_cpu_supported() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi");
}

void* q38_create(int nthreads, const int* cpus, int ncpus, double spin_us, int nlayers) {
    try {
        std::vector<int> cl(cpus, cpus + std::max(0, ncpus));
        return new Engine(nthreads, cl, spin_us, nlayers);
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return nullptr;
    }
}

void q38_destroy(void* h) { delete static_cast<Engine*>(h); }

int q38_threads(void* h) { return static_cast<Engine*>(h)->pool->nthreads; }

void q38_set_spin_us(void* h, double us) { static_cast<Engine*>(h)->pool->set_spin_us(us); }

// Wake sleeping workers so they spin (for spin_us) ahead of an expected call.
void q38_wake(void* h) { static_cast<Engine*>(h)->pool->notify(); }

// Map a file read-only; returns the base address (or null). populate: 1 = MADV_POPULATE_READ (prefault page tables;
// reads the file into the page cache if needed).
const uint8_t* q38_map_file(void* h, const char* path, uint64_t* size_out, int populate) {
    auto* eng = static_cast<Engine*>(h);
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        g_last_error = std::string("open failed: ") + path + ": " + std::strerror(errno);
        return nullptr;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        g_last_error = std::string("fstat failed: ") + std::strerror(errno);
        close(fd);
        return nullptr;
    }
    const size_t size = size_t(st.st_size);
    void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        g_last_error = std::string("mmap failed: ") + std::strerror(errno);
        return nullptr;
    }
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
    if (populate) madvise(p, size, MADV_POPULATE_READ);
    eng->mappings.push_back({p, size});
    if (size_out) *size_out = size;
    return static_cast<const uint8_t*>(p);
}

// Prefault [addr, addr + size) of a mapping (MADV_POPULATE_READ; reads from disk into the page cache if needed).
// Returns 0 or -errno. Safe to call from several threads at once (the GIL is released by ctypes).
int q38_populate(const void* addr, uint64_t size) {
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    const uintptr_t start = uintptr_t(addr) & ~(page - 1);
    const uintptr_t end = uintptr_t(addr) + size;
    if (madvise(reinterpret_cast<void*>(start), end - start, MADV_POPULATE_READ) != 0) return -errno;
    return 0;
}

// Register a layer slot: per group g, the address of its bank-0 run of local expert 0 in W0/W1 and W2; the group's
// bank-b runs are bank_experts expert runs apart (128: a group shard of 235,929,600 / 117,964,800 contiguous bytes;
// 256: the U16 pair layout, group 2p+1's base 128 runs after its pair's). Extents are the caller's responsibility.
int q38_set_layer_banked(void* h, int slot, const uint8_t* const* w01, const uint8_t* const* w2, int bank_experts) {
    auto* eng = static_cast<Engine*>(h);
    if (slot < 0 || size_t(slot) >= eng->layers.size()) {
        g_last_error = "layer slot out of range";
        return -1;
    }
    if (bank_experts != GROUP_EXPERTS && bank_experts != 2 * GROUP_EXPERTS) {
        g_last_error = "bank_experts must be 128 or 256";
        return -1;
    }
    LayerSlot& s = eng->layers[size_t(slot)];
    for (int g = 0; g < NUM_GROUPS; ++g) {
        if (!w01[g] || !w2[g]) {
            g_last_error = "null group shard pointer";
            return -1;
        }
        s.w01[g] = w01[g];
        s.w2[g] = w2[g];
    }
    s.tab = &tables(bank_experts);
    s.set = true;
    return 0;
}

// M5 C1: the layer slot's cached experts (`mask`: 512 bytes, nonzero = cached; null clears it). Calls on the slot then
// skip those (row, k) entries and return the sum of the other experts only.
int q38_set_layer_mask(void* h, int slot, const uint8_t* mask) {
    auto* eng = static_cast<Engine*>(h);
    if (slot < 0 || size_t(slot) >= eng->layers.size()) {
        g_last_error = "layer slot out of range";
        return -1;
    }
    LayerSlot& s = eng->layers[size_t(slot)];
    s.masked = false;
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        s.cached[e] = mask != nullptr && mask[e] ? 1 : 0;
        s.masked = s.masked || s.cached[e];
    }
    return 0;
}

// Register a layer slot of the group layout (bank_experts 128).
int q38_set_layer(void* h, int slot, const uint8_t* const* w01, const uint8_t* const* w2) {
    return q38_set_layer_banked(h, slot, w01, w2, GROUP_EXPERTS);
}

int q38_routed(void* h, int slot, const void* hidden, int hidden_dtype, int rows, const void* indices,
               int idx_dtype, const void* scores, int score_dtype, float* out) {
    auto* eng = static_cast<Engine*>(h);
    eng->error.clear();
    const int rc = eng->routed(slot, hidden, hidden_dtype, rows, indices, idx_dtype, scores, score_dtype, out);
    if (rc != 0) g_last_error = eng->error;
    return rc;
}

// The routed sum straight from a host-routed readback (ttnn/moe.py HOST_ROUTED_READBACK_WIDTH layout): `rows` rows of
// `width` uint16 each, [hidden bf16 bits x 2560 | scores bf16 bits x 10 | expert ids x 10 | padding]. Same values,
// same plan, same bits as q38_routed on the unpacked hidden (bf16) / indices (uint16) / scores (bf16).
int q38_routed_packed(void* h, int slot, const uint16_t* bits, int rows, int width, float* out) {
    auto* eng = static_cast<Engine*>(h);
    eng->error.clear();
    if (width < HIDDEN + 2 * TOPK) {
        g_last_error = "packed readback width " + std::to_string(width) + " < " + std::to_string(HIDDEN + 2 * TOPK);
        return -2;
    }
    const size_t w = size_t(width);
    const int rc = eng->routed(slot, bits, DT_BF16, rows, bits + HIDDEN + TOPK, DT_U16, bits + HIDDEN, DT_BF16, out,
                               w, w, w);
    if (rc != 0) g_last_error = eng->error;
    return rc;
}

// D13: the routed sum's bf16 TILE host image, written in place (segments.Qwen38HostRoutedStaging's persistent image of
// ttnn/moe.py host_routed_image). `src`: `rows` x HIDDEN fp32 (row-major); `dst[s]`: shard s's TILE buffer, the hidden
// columns [s * HIDDEN / shards, (s + 1) * HIDDEN / shards) of ceil(rows / 32) x (HIDDEN / shards / 32) row-major 32 x 32
// tiles of four row-major 16 x 16 faces. Only the `rows` data rows are written (the tile padding keeps what is there).
// The cast is torch's float -> bfloat16 (round to nearest even; any NaN -> 0xFFFF, as ATen's vectorized conversion).
static inline uint16_t bf16_bits_rne(uint32_t u) {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFFFu;
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

int q38_tile_image(const float* src, int rows, int shards, uint16_t* const* dst) {
    if (rows < 0 || shards < 1 || HIDDEN % (shards * 32) != 0) {
        g_last_error = "tile image: bad rows / shards";
        return -2;
    }
    const int columns = HIDDEN / shards;
    const int column_tiles = columns / 32;
    for (int r = 0; r < rows; ++r) {
        const uint32_t* row = reinterpret_cast<const uint32_t*>(src) + size_t(r) * HIDDEN;
        const int tile_row = r / 32, in_tile = r % 32;
        const size_t face_row = size_t(in_tile >= 16 ? 2 : 0) * 256 + size_t(in_tile % 16) * 16;
        for (int s = 0; s < shards; ++s) {
            uint16_t* base = dst[s] + size_t(tile_row) * column_tiles * 1024 + face_row;
            const uint32_t* from = row + size_t(s) * columns;
            for (int t = 0; t < column_tiles; ++t) {
                uint16_t* tile = base + size_t(t) * 1024;
                for (int c = 0; c < 16; ++c) tile[c] = bf16_bits_rne(from[t * 32 + c]);
                for (int c = 0; c < 16; ++c) tile[256 + c] = bf16_bits_rne(from[t * 32 + 16 + c]);
            }
        }
    }
    return 0;
}

// D13: q38_routed_packed that returns as soon as the workers have the call when it is an idle-caller call (returns 1;
// the caller does other work, then q38_finish), else runs it to completion (returns 0). Same bits either way.
int q38_routed_packed_async(void* h, int slot, const uint16_t* bits, int rows, int width, float* out) {
    auto* eng = static_cast<Engine*>(h);
    eng->error.clear();
    if (width < HIDDEN + 2 * TOPK) {
        g_last_error = "packed readback width " + std::to_string(width) + " < " + std::to_string(HIDDEN + 2 * TOPK);
        return -2;
    }
    const size_t w = size_t(width);
    const int rc = eng->routed(slot, bits, DT_BF16, rows, bits + HIDDEN + TOPK, DT_U16, bits + HIDDEN, DT_BF16, out,
                               w, w, w, true);
    if (rc < 0) g_last_error = eng->error;
    return rc;
}

void q38_finish(void* h) { static_cast<Engine*>(h)->finish(); }

void q38_set_prefetch(int tile_rows) { g_prefetch_rows.store(std::max(0, tile_rows)); }
void q38_set_order(int mode) { g_order_mode.store(mode >= -1 && mode <= 2 ? mode : 0); }
void q38_set_w2_merge(int min_pairs) { g_w2_merge_pairs.store(std::max(0, min_pairs)); }
void q38_set_caller_idle_rows(int rows) { g_caller_idle_rows.store(std::max(0, rows)); }
int q38_caller_idle_rows() { return g_caller_idle_rows.load(); }
int q38_default_caller_idle_rows() { return DEFAULT_CALLER_IDLE_ROWS; }
// DM1: max_experts 0 = no fine units; w01_parts 1 / 2 / 4; w2_parts 0 (merged) / 1 / 2 / 4. Bitwise either way.
void q38_set_fine_units(int max_experts, int w01_parts, int w2_parts) {
    g_fine_max_experts.store(std::max(0, max_experts));
    g_fine_w01_parts.store(w01_parts == 2 || w01_parts == 4 ? w01_parts : 1);
    g_fine_w2_parts.store(w2_parts == 1 || w2_parts == 2 || w2_parts == 4 ? w2_parts : 0);
}
int q38_default_fine_units() { return DEFAULT_FINE_MAX_EXPERTS; }
void q38_set_row_block(int rows) { g_row_block.store(std::clamp(rows, 1, MAX_ROW_BLOCK)); }
int q38_max_rows() { return MAX_ROWS; }
int q38_default_w2_merge() { return DEFAULT_W2_MERGE_PAIRS; }

uint64_t q38_group_bytes(int which) { return which == 0 ? W01_GROUP_BYTES : W2_GROUP_BYTES; }

// Tile map of one expert as the kernel interprets it, in file order (bank runs concatenated): for every tile
// (mat 0 gate / 1 up / 2 down, kt, nt). which 0: W0/W1 (3200 tiles), 1: W2 (1600 tiles). Returns the tile count.
int q38_tile_map(int which, int32_t* out) {
    const Tables& t = tables();
    if (which == 0) {
        for (int s = 0; s < W01_SECTIONS; ++s) {
            const Section& sc = t.w01[s];
            for (int b = 0; b < sc.nblocks; ++b) {
                const uint64_t off = sc.block_off[b];
                const uint64_t bank = off / (uint64_t(GROUP_EXPERTS) * W01_EXPERT_RUN);
                const uint64_t blk = (off % (uint64_t(GROUP_EXPERTS) * W01_EXPERT_RUN)) / BLOCK_BYTES;
                for (int r = 0; r < BLOCK_TILE_ROWS; ++r) {
                    const TileRow tr = sc.rows[b * 10 + r];
                    for (int j = 0; j < 4; ++j) {
                        const size_t pos = (bank * W01_BLOCKS_PER_BANK + blk) * 40 + size_t(r) * 4 + j;
                        const int slot = sc.pattern == 4 ? j : (j & 1);
                        out[pos * 3 + 0] = sc.out_mat[slot];
                        out[pos * 3 + 1] = (sc.pattern == 4 || j < 2) ? tr.ka : tr.kb;
                        out[pos * 3 + 2] = sc.out_nt[slot];
                    }
                }
            }
        }
        return 3200;
    }
    for (int s = 0; s < W2_SECTIONS; ++s) {
        const Section& sc = t.w2[s];
        for (int b = 0; b < sc.nblocks; ++b) {
            const uint64_t off = sc.block_off[b];
            const uint64_t core = off / (uint64_t(GROUP_EXPERTS) * W2_EXPERT_RUN);
            const uint64_t blk = (off % (uint64_t(GROUP_EXPERTS) * W2_EXPERT_RUN)) / BLOCK_BYTES;
            for (int r = 0; r < BLOCK_TILE_ROWS; ++r) {
                const TileRow tr = sc.rows[b * 10 + r];
                for (int j = 0; j < 4; ++j) {
                    const size_t pos = (core * W2_BLOCKS_PER_BANK + blk) * 40 + size_t(r) * 4 + j;
                    const int slot = sc.pattern == 4 ? j : (j & 1);
                    out[pos * 3 + 0] = 2;
                    out[pos * 3 + 1] = (sc.pattern == 4 || j < 2) ? tr.ka : tr.kb;
                    out[pos * 3 + 2] = sc.out_nt[slot];
                }
            }
        }
    }
    return 1600;
}

}  // extern "C"
