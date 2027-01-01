// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CPU routed experts of nc95 (latent MoE: 512 experts, top-10, latent 768 -> 4096 -> 768, clamped relu^2, no gate),
// computed straight from the device's bfp4_b or bfp8_b expert tiles (N37). Port of qwen38_flash_next/cpu/bf4_moe.cpp: the same
// micro-kernel, thread pool, caller-idle calls, expert-major work lists and fixed-order reduction; the section tables
// of q38fn's ring-8 moe_compute layout are replaced by the plain interleaved TILE layout of nc95's weight cache.
//
//   out[r] = sum_q sum_k  w[r,k] * ( a_e(r) [quarter q] @ W2_e [quarter q] ),   e = idx[r,k], (r, k) missed only
//   a_e(r) = bf16( relu(16 tanh(bf16(lat_r @ W1_e) / 16))^2 )
//
// The rounding points mirror the device's indexed path (tt/fused/experts_idx, N6c/N20): the up product packed to
// bf16, relu^2 in fp32 then rounded to bf16 (RNE), the down product in fp32 per k quarter (Q = 4 quarters of 1024),
// each quarter's slot-weighted sum as mul then add in slot order (fp32), then the quarters added in order.
//
// Weight layout (nc95 tt/weights.py, the device cache tensorbins `L<i>.moe.w1` / `.w2`, mesh shards = cards):
//   w1 shard [1, 256, 768, 4096] TILE: expert e's 24 x 128 tiles row-major (tile (kt, nt) at (kt*128+nt)*tile bytes)
//   w2 shard [1, 256, 4096, 768] TILE: expert e's 128 x 24 tiles row-major
// Bfp4_b tile: 64 shared exponents (one per 16-wide face row) then 64 x 8 bytes of sign/3-bit-magnitude nibbles; a face
// row is 16 consecutive output columns n at one input index k, value = (-1)^s * m * 2^(E-129). Bfp8_b (a layer slot with 8 bits):
// 64 x 16 bytes of sign/7-bit magnitude instead, value = (-1)^s * m * 2^(E-133). A layer slot holds one
// pointer per expert (both matrices), so a slot may point anywhere (device cache files, test buffers, virtual layers).
//
// Work: a "group" is 4 consecutive output tiles (128 columns) over a k range, read as one run of 4 tiles per k tile (2304 bytes of bfp4_b).
//   phase 1 units (expert, w1 groups g0 .. g0+w-1 of one quarter): h columns of the group, activation applied in the
//            unit's epilogue (elementwise), stored as bf16; the last unit of an (expert, quarter) releases it;
//   phase 2 units (expert, quarter q, column groups c0 .. c0+w-1): o_q columns (32 k tiles), each waits for its
//            (expert, quarter) h; the last unit of a column group reduces it into out (fixed order: bitwise
//            independent of thread count, unit widths, row blocking and scheduling).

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

// Tests only (build.library_path(flags)): hold one worker at a time this many us after the call's last count, where the
// caller may already be running the next call. Not defined in the kernel's own build: no code.
#ifdef NC95_MOE_TEST_HOLD_US
#define NC95_MOE_TEST_HOLD()                                  \
    do {                                                      \
        static std::atomic<bool> held{false};                 \
        if (remaining.load() == 0 && !held.exchange(true)) {  \
            usleep(NC95_MOE_TEST_HOLD_US);                    \
            held.store(false);                                \
        }                                                     \
    } while (0)
#else
#define NC95_MOE_TEST_HOLD() ((void)0)
#endif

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

constexpr int LAT = 768;
constexpr int HID = 4096;
constexpr int LT = LAT / 32;  // 24
constexpr int HT = HID / 32;  // 128
constexpr int TOPK = 10;
constexpr int NUM_EXPERTS = 512;
constexpr int MAX_ROWS = 128;
constexpr int MAX_PAIRS = MAX_ROWS * TOPK;
constexpr int QUARTERS = 4;                                          // device experts_idx Q (k quarters of w2)
constexpr int KQ = HT / QUARTERS;                                    // 32 w2 k tiles per quarter
constexpr int W1_GROUPS = HT / 4;                                    // 32 groups of 4 h tiles
constexpr int W1_GROUPS_Q = W1_GROUPS / QUARTERS;                    // 8 per quarter
constexpr int W2_GROUPS = LT / 4;                                    // 6 groups of 4 output tiles
constexpr int BANKS = 8;                                             // N16 banked layout (layout 2)
constexpr int SUM_BLOCK = 8;  // k tiles per register accumulation block (then added to the group total)
constexpr int MAX_ROW_BLOCK = 12;
constexpr float CLAMP = 16.0f;

// ------------------------------------------------------------------------------------------------------------------
// Micro-kernels (bf4_moe.cpp, unchanged)
// ------------------------------------------------------------------------------------------------------------------

alignas(64) const float kCodeLut[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
                                        -0.f, -1.f, -2.f, -3.f, -4.f, -5.f, -6.f, -7.f};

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

// The weights' formats: bytes of a tile and of a face row (16 numbers), 2^(E-127) times SCALE is what a mantissa of 1 is worth,
// and Row, which makes 16 floats of a face row's mantissas.
struct Bfp4 {
    static constexpr int TILE_BYTES = 576, ROW_BYTES = 8;
    static constexpr float SCALE = 0.25f;
    struct Row {
        __m512i ctrl = nibble_ctrl();
        __m512 lut = _mm512_load_ps(kCodeLut);
        __m512 operator()(const uint8_t* p) const { return decode_face_row(p, ctrl, lut); }
    };
};

struct Bfp8 {
    static constexpr int TILE_BYTES = 1088, ROW_BYTES = 16;
    static constexpr float SCALE = 1.0f / 64;
    struct Row {
        __m512i magnitude = _mm512_set1_epi32(0x7f), sign = _mm512_set1_epi32(int(0x80000000u));
        __m512 operator()(const uint8_t* p) const {
            const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
            const __m512i m = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_and_si512(v, magnitude)));
            return _mm512_castsi512_ps(_mm512_ternarylogic_epi32(m, _mm512_slli_epi32(v, 24), sign, 0xf8));  // m | (v & sign)
        }
    };
};

template <typename Fmt>
constexpr uint64_t EXPERT_BYTES = uint64_t(LT) * HT * Fmt::TILE_BYTES;  // per matrix: 1,769,472 or 3,342,336
template <typename Fmt>
constexpr uint64_t W1_ROW = uint64_t(HT) * Fmt::TILE_BYTES;  // one k tile row of w1
template <typename Fmt>
constexpr uint64_t W2_ROW = uint64_t(LT) * Fmt::TILE_BYTES;  // one k tile row of w2
constexpr uint64_t expert_bytes(int bits) { return bits == 8 ? EXPERT_BYTES<Bfp8> : EXPERT_BYTES<Bfp4>; }

template <typename Fmt>
inline __m512 face_scales(const uint8_t* e) {
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(e)));
    return _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(v, 23)), _mm512_set1_ps(Fmt::SCALE));
}

inline __m512 load16(const float* p) { return _mm512_loadu_ps(p); }
inline __m512 load16(const uint16_t* p) {
    const __m512i v = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    return _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));
}

// Tiles [j0, j0 + JT) of one 4-tile run (one k tile `kt`) into acc[tile - j0][half][row], NR rows. Every accumulator
// receives its FMAs in the same order whatever JT and NR are (rows are bitwise independent of the blocking).
// Tile addressing of one span (N38 S4): tile (k step t, column j). RunAddr: RW consecutive tiles per k step (layouts 0
// and 1, one run at p0 + t * stride); ColAddr: one pointer per column, its k tiles consecutive (layout 2, banked).
template <typename Fmt>
struct RunAddr {
    static constexpr int TILE_BYTES = Fmt::TILE_BYTES;
    const uint8_t* p0;
    uint64_t stride;
    const uint8_t* tile(int t, int j) const { return p0 + uint64_t(t) * stride + uint64_t(j) * TILE_BYTES; }
    template <int RW>
    void prefetch(int t) const {
        const uint8_t* p = p0 + uint64_t(t) * stride;
        for (int i = 0; i < RW * TILE_BYTES; i += 64) _mm_prefetch(reinterpret_cast<const char*>(p + i), _MM_HINT_T0);
    }
};

template <typename Fmt, int RW>
struct ColAddr {
    static constexpr int TILE_BYTES = Fmt::TILE_BYTES;
    const uint8_t* col[RW];
    const uint8_t* tile(int t, int j) const { return col[j] + uint64_t(t) * TILE_BYTES; }
    template <int RW2>
    void prefetch(int t) const {
        for (int j = 0; j < RW; ++j)
            for (int i = 0; i < TILE_BYTES; i += 64)
                _mm_prefetch(reinterpret_cast<const char*>(col[j] + uint64_t(t) * TILE_BYTES + i), _MM_HINT_T0);
    }
};

template <typename Fmt, int JT, int NR, typename XT, typename A>
inline void tile_part(const A& ad, int t_, const XT* const* x, int kt, int j0, __m512 (&acc)[JT][2][NR],
                      const typename Fmt::Row& row) {
    alignas(64) float a[NR][JT][64];
    const int k0 = kt * 32;
#pragma GCC unroll 4
    for (int jj = 0; jj < JT; ++jj) {
        const uint8_t* t = ad.tile(t_, j0 + jj);
#pragma GCC unroll 4
        for (int f = 0; f < 4; ++f) {
            const __m512 sc = face_scales<Fmt>(t + 16 * f);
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
                    const __m512 w = row(ad.tile(t_, j0 + jj) + 64 + Fmt::ROW_BYTES * fr);
#pragma GCC unroll 16
                    for (int r = 0; r < NR; ++r)
                        acc[jj][h][r] = _mm512_fmadd_ps(w, _mm512_set1_ps(a[r][jj][fr]), acc[jj][h][r]);
                }
            }
        }
    }
}

std::atomic<int> g_prefetch_rows{2};  // software prefetch distance in 4-tile runs (q38fn: 2)
std::atomic<int> g_row_block{MAX_ROW_BLOCK};

// One span: `nk` runs of RW consecutive tiles (RW = 4 per column group spanned; run t at p0 + t * stride, k tile
// kt0 + t), NR rows. total[j][h][r] = output tile j, half h (16 columns), row r. Two-level summation: blocks of
// SUM_BLOCK k tiles accumulate from zero in registers (JT tiles per pass; passes after the first read the block from
// L1/L2) and are added to the total in block order. Every accumulator's FMA chain and block order is independent of
// RW, JT and NR, so the results are bitwise independent of how columns and rows are spanned and blocked.
template <typename Fmt, int RW, int JT, int NR, typename XT, typename A>
void run_group(const A& ad, int nk, int kt0, const XT* const* x, __m512 (&total)[RW][2][NR]) {
    const typename Fmt::Row row;
    const int pf = g_prefetch_rows.load(std::memory_order_relaxed);
    auto prefetch = [&](int t) { ad.template prefetch<RW>(t); };
    for (int t = 0; t < pf && t < nk; ++t) prefetch(t);
    for (int b0 = 0; b0 < nk; b0 += SUM_BLOCK) {
        const int nb = std::min(SUM_BLOCK, nk - b0);
        for (int j0 = 0; j0 < RW; j0 += JT) {
            __m512 acc[JT][2][NR];
            for (int j = 0; j < JT; ++j)
                for (int h = 0; h < 2; ++h)
                    for (int r = 0; r < NR; ++r) acc[j][h][r] = _mm512_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const int t = b0 + i;
                if (j0 == 0 && pf > 0 && t + pf < nk) prefetch(t + pf);
                tile_part<Fmt, JT, NR, XT>(ad, t, x, kt0 + t, j0, acc, row);
            }
            for (int j = 0; j < JT; ++j)
                for (int h = 0; h < 2; ++h)
                    for (int r = 0; r < NR; ++r)
                        total[j0 + j][h][r] = b0 == 0 ? acc[j][h][r] : _mm512_add_ps(total[j0 + j][h][r], acc[j][h][r]);
        }
    }
}

// tiles per pass: NR = 1 up to 8 (16 accumulators), 2-3: 4, 4-6: 2, 7-12: 1 (q38fn's blocking for 4-tile runs)
template <int RW, int NR>
constexpr int jt_for() {
    return NR <= 3 ? 4 : NR <= 6 ? 2 : 1;
}

// ---- activation: a = bf16(relu(16 tanh(bf16(v) / 16))^2) ------------------------------------------------------

inline __m512 bf16_rne(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), lsb);
    return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32(int(0xFFFF0000u))));
}

// exp(x), x <= ~88 (bf4_moe.cpp exp512: Cephes expf polynomial, ~1 ulp)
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

// tanh (Cephes tanhf: odd polynomial below 0.625, 1 - 2 / (exp(2|x|) + 1) above; ~1-2 ulp)
inline __m512 tanh512(__m512 x) {
    const __m512 ax = _mm512_abs_ps(x);
    const __m512 z = _mm512_mul_ps(x, x);
    __m512 p = _mm512_set1_ps(-5.70498872745E-3f);
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(2.06390887954E-2f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-5.37397155531E-2f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.33314422036E-1f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-3.33332819422E-1f));
    const __m512 small = _mm512_fmadd_ps(_mm512_mul_ps(p, z), x, x);
    const __m512 e = exp512(_mm512_add_ps(ax, ax));
    __m512 big = _mm512_sub_ps(_mm512_set1_ps(1.f), _mm512_div_ps(_mm512_set1_ps(2.f), _mm512_add_ps(e, _mm512_set1_ps(1.f))));
    big = _mm512_or_ps(big, _mm512_and_ps(x, _mm512_castsi512_ps(_mm512_set1_epi32(int(0x80000000u)))));
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.625f), _CMP_LT_OQ), big, small);
}

inline __m512 act16(__m512 v) {
    const __m512 h = bf16_rne(v);                                    // up product packed to bf16
    const __m512 t = tanh512(_mm512_mul_ps(h, _mm512_set1_ps(1.0f / CLAMP)));
    const __m512 c = _mm512_max_ps(_mm512_mul_ps(t, _mm512_set1_ps(CLAMP)), _mm512_setzero_ps());  // relu(16 tanh)
    return bf16_rne(_mm512_mul_ps(c, c));                            // squared in fp32, RNE to bf16
}

inline void store_bf16x16(uint16_t* dst, __m512 v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(v), 16)));
}

// ------------------------------------------------------------------------------------------------------------------
// Thread pool (bf4_moe.cpp, unchanged)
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
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        return double(c1 - c0) / us;
    }();
    return v;
}

struct Job {
    virtual void run(int tid, int nthreads) = 0;
    virtual void wait() = 0;
};

void spin_pause(uint32_t& spins) {
    if (++spins % 4096 == 0)
        sched_yield();
    else
        _mm_pause();
}

// Calls of at most this many rows run on the workers only; the caller waits (q38fn D13 / D43: 10).
constexpr int DEFAULT_CALLER_IDLE_ROWS = 10;
std::atomic<int> g_caller_idle_rows{DEFAULT_CALLER_IDLE_ROWS};

struct Pool {
    int nthreads = 1;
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

// A work list claimed by fetch_add on one word (limit << 32 | next index). A late worker, still in run_job after its
// call has completed, may claim units of the NEXT call here, and that is right: the claim reads the word that publishes
// the plan (acquire on publish's release), so it sees that call's whole plan, and the call cannot complete, nor the
// plan be replaced, before the claimed unit is done. The relaxed peek may be stale: it only sets how many to ask for.
struct alignas(64) WorkList {
    std::atomic<uint64_t> word{0};
    void publish(uint32_t limit) { word.store(uint64_t(limit) << 32, std::memory_order_release); }
    int claim(int ways, int& count) {
        const uint64_t peek = word.load(std::memory_order_relaxed);
        const uint32_t idx = uint32_t(peek), limit = uint32_t(peek >> 32);
        if (idx >= limit) return -1;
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
// Unit widths
// ------------------------------------------------------------------------------------------------------------------
// Calls with at most g_fine_max_experts distinct (missed) experts use the fine widths, others the coarse ones.
// w1 width: groups per phase-1 unit (1 / 2 / 4 / 8: 55 / 111 / 221 / 442 KB); w2 width: column groups per phase-2
// unit (1 / 2 / 3 / 6: 74 / 147 / 221 / 442 KB, 6 = the quarter's whole contiguous run). Bitwise the same for any
// setting. Defaults from the N37 width sweep (12 threads, real routing, R = 1..12, M = 1..30): every setting is within
// ~3 % except w1 8 at M <= 2 (+30 %); (2, 1) is best at M = 1, (4, 2) at M >= 2 (by 1-3 %).
constexpr int DEFAULT_FINE_MAX_EXPERTS = 1;
constexpr int DEFAULT_FINE_W1 = 2, DEFAULT_FINE_W2 = 1;
constexpr int DEFAULT_COARSE_W1 = 4, DEFAULT_COARSE_W2 = 2;
std::atomic<int> g_fine_max_experts{DEFAULT_FINE_MAX_EXPERTS};
std::atomic<int> g_fine_w1{DEFAULT_FINE_W1}, g_fine_w2{DEFAULT_FINE_W2};
std::atomic<int> g_coarse_w1{DEFAULT_COARSE_W1}, g_coarse_w2{DEFAULT_COARSE_W2};
// Most column groups read as one contiguous run per k tile within a unit (w1: 1 / 2, w2: 1 / 2 / 3 / 6; only for
// passes of <= 3 rows). Bitwise the same for any setting. N37: spans > 1 are 2-20 % slower at every M and R measured
// (the contiguous wider runs do not pay for the extra passes over each block), so the default is 1 / 1.
constexpr int DEFAULT_W1_SPAN = 1, DEFAULT_W2_SPAN = 1;
std::atomic<int> g_w1_span{DEFAULT_W1_SPAN}, g_w2_span{DEFAULT_W2_SPAN};

int valid_w1(int w) { return (w == 1 || w == 2 || w == 4 || w == 8) ? w : 1; }
int valid_w2(int w) { return (w == 1 || w == 2 || w == 3 || w == 6) ? w : 1; }

// ------------------------------------------------------------------------------------------------------------------
// Engine
// ------------------------------------------------------------------------------------------------------------------

struct LayerSlot {
    bool set = false;
    const uint8_t* w1[NUM_EXPERTS] = {};
    const uint8_t* w2[NUM_EXPERTS] = {};
    // N37 layout: 0 = the device cache's row-major TILE order; 1 = unit-major (CPU copy): w1 group g's 24 x 4 tiles
    // contiguous ([g][kt][4 tiles]), w2 (quarter q, group c)'s 32 x 4 tiles contiguous ([q][c][kt][4 tiles]).
    // 2 = N16 banked (N38 S4, tt/banked_host: the full-layer host image of a card, banks concatenated): an expert
    // pointer is its run in bank 0; bank b's run is bank_bytes further per bank. w1 h column n = unit n (24 k tiles) in
    // bank n % 8 at unit n / 8 of the run; w2 (output column j, quarter q) = unit 4 j + q (32 k tiles), same rule.
    int layout = 0;
    int bits = 4;  // the tiles' format: 4 (Bfp4) or 8 (Bfp8)
    uint64_t bank_bytes = 0;
    bool masked = false;  // q38fn M5 C1 layer mask: experts computed elsewhere (the device's cache slots)
    uint8_t cached[NUM_EXPERTS] = {};
};

struct Mapping {
    void* addr = nullptr;
    size_t size = 0;
};

enum DType : int { DT_F32 = 0, DT_BF16 = 1, DT_I16 = 2, DT_I32 = 3, DT_I64 = 4, DT_U16 = 5, DT_U8 = 6 };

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

    // per-call plan
    const LayerSlot* layer = nullptr;
    const void* lat = nullptr;
    int lat_dtype = DT_BF16;
    size_t lat_stride = LAT;
    float* out = nullptr;
    int R = 0, U = 0, P = 0;
    int w1w = 1, w2w = 1;
    int16_t expert_slot[NUM_EXPERTS];
    int expert_id[NUM_EXPERTS];
    int expert_nr[NUM_EXPERTS];
    int expert_p0[NUM_EXPERTS];
    int order[NUM_EXPERTS];
    int tmp_cnt[NUM_EXPERTS];
    int pair_row[MAX_PAIRS];
    int row_pair[MAX_ROWS][TOPK];
    float row_w[MAX_ROWS][TOPK];
    uint32_t units1[NUM_EXPERTS * W1_GROUPS];
    uint32_t units2[NUM_EXPERTS * QUARTERS * W2_GROUPS];
    int n1 = 0, n2 = 0;
    WorkList list1, list2;
    alignas(64) std::atomic<int> remaining{0};
    PaddedCounter cnt1[NUM_EXPERTS * QUARTERS];  // per (expert, quarter): phase-1 units left
    PaddedCounter cnt2[W2_GROUPS];               // per output column group: phase-2 units left

    uint16_t* hbuf = nullptr;  // [MAX_PAIRS][HID] bf16 bits (the activation, exactly bf16)
    float* ybuf = nullptr;     // [MAX_PAIRS + 1][QUARTERS][LAT] fp32 (pair P: zeros for dropped slots)

    Engine(int nthreads, const std::vector<int>& cpus, double spin_us, int nlayers) {
        layers.resize(size_t(nlayers));
        for (auto& s : expert_slot) s = -1;
        void* p = nullptr;
        if (posix_memalign(&p, 64, size_t(MAX_PAIRS) * HID * sizeof(uint16_t)) != 0) throw std::bad_alloc();
        hbuf = static_cast<uint16_t*>(p);
        std::memset(hbuf, 0, size_t(MAX_PAIRS) * HID * sizeof(uint16_t));
        if (posix_memalign(&p, 64, size_t(MAX_PAIRS + 1) * QUARTERS * LAT * sizeof(float)) != 0) throw std::bad_alloc();
        ybuf = static_cast<float*>(p);
        std::memset(ybuf, 0, size_t(MAX_PAIRS + 1) * QUARTERS * LAT * sizeof(float));
        job.eng = this;
        (void)tsc_per_us();
        pool = std::make_unique<Pool>(nthreads, cpus, spin_us);
    }

    ~Engine() {
        pool->shutdown();
        pool.reset();
        free(hbuf);
        free(ybuf);
        for (auto& m : mappings)
            if (m.addr) munmap(m.addr, m.size);
    }

    // ---- phase 1: (expert u, w1 groups g0 .. g0 + w1w - 1) -------------------------------------------------------
    // S groups (4S tiles) per span: one contiguous 4S-tile run per k tile.
    template <typename Fmt, int S, int NR, typename XT>
    void w1_span_rows(const uint8_t* wb, int g, const XT* const* x, uint16_t* const* h) {
        alignas(64) __m512 total[4 * S][2][NR];
        if (layer->layout == 2) {  // banked: h column n in bank n % 8, unit n / 8 (24 k tiles each)
            ColAddr<Fmt, 4 * S> ad;
            for (int j = 0; j < 4 * S; ++j) {
                const int n = g * 4 + j;
                ad.col[j] = wb + uint64_t(n % BANKS) * layer->bank_bytes + uint64_t(n / BANKS) * LT * Fmt::TILE_BYTES;
            }
            run_group<Fmt, 4 * S, jt_for<4 * S, NR>(), NR, XT>(ad, LT, 0, x, total);
        } else if (layer->layout == 1)
            run_group<Fmt, 4 * S, jt_for<4 * S, NR>(), NR, XT>(RunAddr<Fmt>{wb + uint64_t(g) * LT * 4 * Fmt::TILE_BYTES, 4 * Fmt::TILE_BYTES},
                                                         LT, 0, x, total);
        else
            run_group<Fmt, 4 * S, jt_for<4 * S, NR>(), NR, XT>(RunAddr<Fmt>{wb + uint64_t(g) * 4 * Fmt::TILE_BYTES, W1_ROW<Fmt>}, LT, 0, x,
                                                         total);
        for (int r = 0; r < NR; ++r)
            for (int j = 0; j < 4 * S; ++j)
                for (int hh = 0; hh < 2; ++hh) store_bf16x16(h[r] + (g * 4 + j) * 32 + 16 * hh, act16(total[j][hh][r]));
    }

    template <typename Fmt, int S, typename XT>
    void w1_span(const uint8_t* wb, int g, const XT* const* x, uint16_t* const* h, int n) {
        switch (n) {
            case 1: w1_span_rows<Fmt, S, 1, XT>(wb, g, x, h); break;
            case 2: w1_span_rows<Fmt, S, 2, XT>(wb, g, x, h); break;
            case 3: w1_span_rows<Fmt, S, 3, XT>(wb, g, x, h); break;
            default: {  // more rows per pass: one group at a time (compute-bound, no span gain)
                for (int s = 0; s < S; ++s) {
                    switch (n) {
                        case 4: w1_span_rows<Fmt, 1, 4, XT>(wb, g + s, x, h); break;
                        case 5: w1_span_rows<Fmt, 1, 5, XT>(wb, g + s, x, h); break;
                        case 6: w1_span_rows<Fmt, 1, 6, XT>(wb, g + s, x, h); break;
                        case 7: w1_span_rows<Fmt, 1, 7, XT>(wb, g + s, x, h); break;
                        case 8: w1_span_rows<Fmt, 1, 8, XT>(wb, g + s, x, h); break;
                        case 9: w1_span_rows<Fmt, 1, 9, XT>(wb, g + s, x, h); break;
                        case 10: w1_span_rows<Fmt, 1, 10, XT>(wb, g + s, x, h); break;
                        case 11: w1_span_rows<Fmt, 1, 11, XT>(wb, g + s, x, h); break;
                        default: w1_span_rows<Fmt, 1, 12, XT>(wb, g + s, x, h); break;
                    }
                }
            }
        }
    }

    // A unit's last count (cnt1 here, cnt2 / remaining in phase 2) may be what lets the call complete: the caller then
    // returns and may plan the next one while this worker is still in the function. So a unit reads everything it needs
    // of the call (the width too) into locals first and reads nothing of the plan after that count.
    template <typename Fmt, typename XT>
    void phase1_unit(uint32_t unit) {
        const int u = int(unit >> 8);
        const int g0 = int(unit & 0xff);
        const int e = expert_id[u];
        const uint8_t* wb = layer->w1[e];
        const int nr = expert_nr[u], p0 = expert_p0[u];
        const XT* x[MAX_PAIRS];
        uint16_t* h[MAX_PAIRS];
        for (int i = 0; i < nr; ++i) {
            x[i] = static_cast<const XT*>(lat) + size_t(pair_row[p0 + i]) * lat_stride;
            h[i] = hbuf + size_t(p0 + i) * HID;
        }
        const int block = std::clamp(g_row_block.load(std::memory_order_relaxed), 1, MAX_ROW_BLOCK);
        const int w = w1w;
        const int span = layer->layout == 1 ? 1 : std::min(w, g_w1_span.load(std::memory_order_relaxed));
        for (int g = g0; g < g0 + w; g += span) {
            int done = 0;
            while (done < nr) {
                const int left = nr - done;
                const int chunks = (left + block - 1) / block;
                const int n = (left + chunks - 1) / chunks;
                if (span >= 2)
                    w1_span<Fmt, 2, XT>(wb, g, x + done, h + done, n);
                else
                    w1_span<Fmt, 1, XT>(wb, g, x + done, h + done, n);
                done += n;
            }
        }
        cnt1[u * QUARTERS + g0 / W1_GROUPS_Q].v.fetch_sub(1, std::memory_order_acq_rel);
    }

    // ---- phase 2: (expert u, quarter q, column groups c0 .. c0 + w2w - 1) ----------------------------------------
    template <typename Fmt, int S, int NR>
    void w2_span_rows(const uint8_t* wb, int q, int c, const uint16_t* const* x, float* const* y) {
        alignas(64) __m512 total[4 * S][2][NR];
        if (layer->layout == 2) {  // banked: (output column j, quarter q) = unit u = 4 j + q in bank u % 8, unit u / 8
            ColAddr<Fmt, 4 * S> ad;
            for (int jj = 0; jj < 4 * S; ++jj) {
                const int u = (c * 4 + jj) * QUARTERS + q;
                ad.col[jj] = wb + uint64_t(u % BANKS) * layer->bank_bytes + uint64_t(u / BANKS) * KQ * Fmt::TILE_BYTES;
            }
            run_group<Fmt, 4 * S, jt_for<4 * S, NR>(), NR, uint16_t>(ad, KQ, q * KQ, x, total);
        } else if (layer->layout == 1)
            run_group<Fmt, 4 * S, jt_for<4 * S, NR>(), NR, uint16_t>(
                RunAddr<Fmt>{wb + uint64_t(q * W2_GROUPS + c) * KQ * 4 * Fmt::TILE_BYTES, 4 * Fmt::TILE_BYTES}, KQ, q * KQ, x, total);
        else
            run_group<Fmt, 4 * S, jt_for<4 * S, NR>(), NR, uint16_t>(
                RunAddr<Fmt>{wb + uint64_t(q) * KQ * W2_ROW<Fmt> + uint64_t(c) * 4 * Fmt::TILE_BYTES, W2_ROW<Fmt>}, KQ, q * KQ, x, total);
        for (int r = 0; r < NR; ++r)
            for (int j = 0; j < 4 * S; ++j)
                for (int hh = 0; hh < 2; ++hh) _mm512_storeu_ps(y[r] + (c * 4 + j) * 32 + 16 * hh, total[j][hh][r]);
    }

    template <typename Fmt, int S>
    void w2_span(const uint8_t* wb, int q, int c, const uint16_t* const* x, float* const* y, int n) {
        switch (n) {
            case 1: w2_span_rows<Fmt, S, 1>(wb, q, c, x, y); break;
            case 2: w2_span_rows<Fmt, S, 2>(wb, q, c, x, y); break;
            case 3: w2_span_rows<Fmt, S, 3>(wb, q, c, x, y); break;
            default:
                for (int s = 0; s < S; ++s) {
                    switch (n) {
                        case 4: w2_span_rows<Fmt, 1, 4>(wb, q, c + s, x, y); break;
                        case 5: w2_span_rows<Fmt, 1, 5>(wb, q, c + s, x, y); break;
                        case 6: w2_span_rows<Fmt, 1, 6>(wb, q, c + s, x, y); break;
                        case 7: w2_span_rows<Fmt, 1, 7>(wb, q, c + s, x, y); break;
                        case 8: w2_span_rows<Fmt, 1, 8>(wb, q, c + s, x, y); break;
                        case 9: w2_span_rows<Fmt, 1, 9>(wb, q, c + s, x, y); break;
                        case 10: w2_span_rows<Fmt, 1, 10>(wb, q, c + s, x, y); break;
                        case 11: w2_span_rows<Fmt, 1, 11>(wb, q, c + s, x, y); break;
                        default: w2_span_rows<Fmt, 1, 12>(wb, q, c + s, x, y); break;
                    }
                }
        }
    }

    template <typename Fmt>
    void phase2_unit(uint32_t unit, int ways) {
        const int u = int(unit >> 8);
        const int q = int((unit >> 4) & 0xf);
        const int c0 = int(unit & 0xf);
        const int e = expert_id[u];
        const uint8_t* wb = layer->w2[e];
        const int nr = expert_nr[u], p0 = expert_p0[u];
        uint32_t spins = 0;
        // Help with phase 1 instead of only waiting: if every worker was held up since the call before, all of them go
        // on with list 2 and arrive here, and with an idle caller nobody else runs phase 1 (the call never ended). The
        // unit held here keeps its call open, so what is claimed is of the same call; phase-1 units never wait: no
        // nesting.
        while (cnt1[u * QUARTERS + q].v.load(std::memory_order_acquire) != 0)
            if (!run_phase1(ways)) spin_pause(spins);
        const uint16_t* x[MAX_PAIRS];
        float* y[MAX_PAIRS];
        for (int i = 0; i < nr; ++i) {
            x[i] = hbuf + size_t(p0 + i) * HID;
            y[i] = ybuf + (size_t(p0 + i) * QUARTERS + q) * LAT;
        }
        const int block = std::clamp(g_row_block.load(std::memory_order_relaxed), 1, MAX_ROW_BLOCK);
        const int w = w2w;  // see phase1_unit: the loop's condition is evaluated after the unit's last count
        int span = layer->layout == 1 ? 1 : std::min(w, g_w2_span.load(std::memory_order_relaxed));
        while (w % span) --span;
        for (int c = c0; c < c0 + w; c += span) {
            int done = 0;
            while (done < nr) {
                const int left = nr - done;
                const int chunks = (left + block - 1) / block;
                const int n = (left + chunks - 1) / chunks;
                switch (span) {
                    case 6: w2_span<Fmt, 6>(wb, q, c, x + done, y + done, n); break;
                    case 3: w2_span<Fmt, 3>(wb, q, c, x + done, y + done, n); break;
                    case 2: w2_span<Fmt, 2>(wb, q, c, x + done, y + done, n); break;
                    default: w2_span<Fmt, 1>(wb, q, c, x + done, y + done, n); break;
                }
                done += n;
            }
            for (int cc = c; cc < c + span; ++cc)
                if (cnt2[cc].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    reduce_group(cc);
                    remaining.fetch_sub(1, std::memory_order_acq_rel);
                }
            NC95_MOE_TEST_HOLD();
        }
    }

    // out[r, cols of c] = sum over quarters (in order) of the quarter's slot sum (w * o as mul then add, slot order)
    void reduce_group(int c) {
        for (int r = 0; r < R; ++r) {
            float* o = out + size_t(r) * LAT + c * 128;
            for (int col = 0; col < 128; col += 16) {
                __m512 tot = _mm512_setzero_ps();
                for (int q = 0; q < QUARTERS; ++q) {
                    const size_t off = size_t(q) * LAT + c * 128 + col;
                    __m512 acc = _mm512_mul_ps(_mm512_set1_ps(row_w[r][0]),
                                               _mm512_loadu_ps(ybuf + size_t(row_pair[r][0]) * QUARTERS * LAT + off));
                    for (int k = 1; k < TOPK; ++k)
                        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(row_w[r][k]),
                                                               _mm512_loadu_ps(ybuf + size_t(row_pair[r][k]) * QUARTERS * LAT + off)));
                    tot = q == 0 ? acc : _mm512_add_ps(tot, acc);
                }
                _mm512_storeu_ps(o + col, tot);
            }
        }
    }

    template <typename Fmt>
    void phase1_format(uint32_t unit) {
        if (lat_dtype == DT_BF16)
            phase1_unit<Fmt, uint16_t>(unit);
        else
            phase1_unit<Fmt, float>(unit);
    }

    // One claim of phase-1 units; false if none is left.
    bool run_phase1(int ways) {
        int count = 0;
        const int i = list1.claim(ways, count);
        if (i < 0) return false;
        for (int j = i; j < i + count; ++j) {
            if (layer->bits == 8)
                phase1_format<Bfp8>(units1[j]);
            else
                phase1_format<Bfp4>(units1[j]);
        }
        return true;
    }

    void run_job(int ways) {
        int count = 0;
        while (run_phase1(ways)) {
        }
        for (int i; (i = list2.claim(ways, count)) >= 0;)
            for (int j = i; j < i + count; ++j) {
                if (layer->bits == 8)
                    phase2_unit<Bfp8>(units2[j], ways);
                else
                    phase2_unit<Bfp4>(units2[j], ways);
            }
    }

    void wait_complete() {
        uint32_t spins = 0;
        while (remaining.load(std::memory_order_acquire) != 0) spin_pause(spins);
    }

    int plan(const void* indices, int idx_dtype, const void* weights, int w_dtype, const uint8_t* miss, size_t istride,
             size_t wstride, size_t mstride) {
        int eid[MAX_ROWS][TOPK];
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < TOPK; ++k) {
                const size_t o = size_t(r) * istride + k;
                long long e;
                switch (idx_dtype) {
                    case DT_I16: e = static_cast<const int16_t*>(indices)[o]; break;
                    case DT_U16: e = static_cast<const uint16_t*>(indices)[o]; break;
                    case DT_I32: e = static_cast<const int32_t*>(indices)[o]; break;
                    case DT_I64: e = static_cast<const int64_t*>(indices)[o]; break;
                    default: return -3;
                }
                if (e < 0 || e >= NUM_EXPERTS) {
                    error = "expert index " + std::to_string(e) + " at [" + std::to_string(r) + "," + std::to_string(k) +
                            "] is outside [0, 512)";
                    return -4;
                }
                const bool skip = (miss != nullptr && miss[size_t(r) * mstride + k] == 0) ||
                                  (layer->masked && layer->cached[e]);
                if (!skip && layer->w1[e] == nullptr) {
                    error = "expert " + std::to_string(e) + " has no weights in this layer slot";
                    return -5;
                }
                eid[r][k] = skip ? -1 : int(e);
                const size_t os = size_t(r) * wstride + k;
                float s;
                switch (w_dtype) {
                    case DT_F32: s = static_cast<const float*>(weights)[os]; break;
                    case DT_BF16: {
                        const uint32_t b = uint32_t(static_cast<const uint16_t*>(weights)[os]) << 16;
                        std::memcpy(&s, &b, 4);
                        break;
                    }
                    default: return -3;
                }
                row_w[r][k] = s;
            }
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
        if (dropped) std::memset(ybuf + size_t(P) * QUARTERS * LAT, 0, sizeof(float) * QUARTERS * LAT);
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < TOPK; ++k) {
                if (eid[r][k] < 0) {
                    row_pair[r][k] = P;
                    row_w[r][k] = 0.0f;
                    continue;
                }
                const int u = expert_slot[eid[r][k]];
                const int p = expert_p0[u] + tmp_cnt[u]++;
                pair_row[p] = r;
                row_pair[r][k] = p;
            }
        if (U == 0) return 0;
        for (int u = 0; u < U; ++u) expert_slot[expert_id[u]] = -1;

        // experts by pair count, descending (stable counting sort)
        int bucket[MAX_PAIRS + 1] = {};
        for (int u = 0; u < U; ++u) ++bucket[MAX_PAIRS - expert_nr[u]];
        int acc = 0;
        for (int b = 0; b <= MAX_PAIRS; ++b) {
            const int c = bucket[b];
            bucket[b] = acc;
            acc += c;
        }
        for (int u = 0; u < U; ++u) order[bucket[MAX_PAIRS - expert_nr[u]]++] = u;

        const bool fine = U <= g_fine_max_experts.load(std::memory_order_relaxed);
        w1w = valid_w1((fine ? g_fine_w1 : g_coarse_w1).load(std::memory_order_relaxed));
        w2w = valid_w2((fine ? g_fine_w2 : g_coarse_w2).load(std::memory_order_relaxed));
        // quarter-major: an expert's first quarter is ready early, so its down units can start while phase 1 drains
        n1 = 0;
        n2 = 0;
        for (int q = 0; q < QUARTERS; ++q)
            for (int i = 0; i < U; ++i) {
                const uint32_t u = uint32_t(order[i]) << 8;
                for (int g = q * W1_GROUPS_Q; g < (q + 1) * W1_GROUPS_Q; g += w1w) units1[n1++] = u | uint32_t(g);
            }
        for (int q = 0; q < QUARTERS; ++q)
            for (int i = 0; i < U; ++i) {
                const uint32_t u = uint32_t(order[i]) << 8;
                for (int c = 0; c < W2_GROUPS; c += w2w) units2[n2++] = u | uint32_t(q << 4) | uint32_t(c);
            }
        for (int u = 0; u < U; ++u)
            for (int q = 0; q < QUARTERS; ++q) cnt1[u * QUARTERS + q].v.store(W1_GROUPS_Q / w1w, std::memory_order_relaxed);
        for (int c = 0; c < W2_GROUPS; ++c) cnt2[c].v.store(U * QUARTERS, std::memory_order_relaxed);
        remaining.store(W2_GROUPS, std::memory_order_relaxed);
        list2.publish(uint32_t(n2));
        list1.publish(uint32_t(n1));
        return 0;
    }

    bool pending = false;

    void finish() {
        if (pending) {
            job.wait();
            pending = false;
        }
    }

    int routed(int slot, const void* x, int xdtype, int rows, const void* indices, int idx_dtype, const void* weights,
               int w_dtype, const uint8_t* miss, float* output, size_t xstride, size_t istride, size_t wstride,
               size_t mstride, bool async) {
        finish();
        if (slot < 0 || size_t(slot) >= layers.size() || !layers[size_t(slot)].set) {
            error = "layer slot " + std::to_string(slot) + " is not registered";
            return -1;
        }
        if (rows < 0 || rows > MAX_ROWS) {
            error = "rows must be in [0, " + std::to_string(MAX_ROWS) + "], got " + std::to_string(rows);
            return -2;
        }
        if (xdtype != DT_F32 && xdtype != DT_BF16) {
            error = "latent dtype must be fp32 or bf16";
            return -3;
        }
        if (rows == 0) return 0;
        layer = &layers[size_t(slot)];
        lat = x;
        lat_dtype = xdtype;
        lat_stride = xstride;
        out = output;
        R = rows;
        const int rc = plan(indices, idx_dtype, weights, w_dtype, miss, istride, wstride, mstride);
        if (rc != 0) {
            if (error.empty()) error = "unsupported indices / weights dtype";
            return rc;
        }
        if (U == 0) {
            for (int r = 0; r < R; ++r) std::memset(out + size_t(r) * LAT, 0, sizeof(float) * LAT);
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

const char* nc95_last_error() { return g_last_error.c_str(); }

int nc95_cpu_supported() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi");
}

void* nc95_create(int nthreads, const int* cpus, int ncpus, double spin_us, int nlayers) {
    try {
        std::vector<int> cl(cpus, cpus + std::max(0, ncpus));
        return new Engine(nthreads, cl, spin_us, nlayers);
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return nullptr;
    }
}

void nc95_destroy(void* h) { delete static_cast<Engine*>(h); }

// The record of a cached layer's route (moe_route.unpack_record) from its rows' places in the library's pinned memory, `place` bytes each, which have `lat` bytes of the row of the down projection, `top` experts, and 48 bytes behind these' start their weights (moe_route/kernels/rows.rs: PLACE)
void nc95_places_record(const uint8_t* base, int rows, long place, long lat, int top, uint8_t* out) {
    const long part = top * 4L;
    for (int r = 0; r < rows; r++) {
        const uint8_t* row = base + r * place;
        std::memcpy(out + r * part, row + lat, part);
        std::memcpy(out + (rows + r) * part, row + lat + 48, part);
        std::memcpy(out + 2 * rows * part + r * lat, row, lat);
    }
}

int nc95_threads(void* h) { return static_cast<Engine*>(h)->pool->nthreads; }
void nc95_set_spin_us(void* h, double us) { static_cast<Engine*>(h)->pool->set_spin_us(us); }
void nc95_wake(void* h) { static_cast<Engine*>(h)->pool->notify(); }

const uint8_t* nc95_map_file(void* h, const char* path, uint64_t* size_out, int populate) {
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

int nc95_populate(const void* addr, uint64_t size) {
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    const uintptr_t start = uintptr_t(addr) & ~(page - 1);
    const uintptr_t end = uintptr_t(addr) + size;
    if (madvise(reinterpret_cast<void*>(start), end - start, MADV_POPULATE_READ) != 0) return -errno;
    return 0;
}

// Register a layer slot: per global expert e its w1 tiles ([768, 4096], nc95_expert_bytes) and w2 tiles ([4096, 768]),
// each in row-major TILE order. A null pair marks an expert the slot cannot compute (a call routing to it fails).
int nc95_set_layer(void* h, int slot, const uint8_t* const* w1, const uint8_t* const* w2) {
    auto* eng = static_cast<Engine*>(h);
    if (slot < 0 || size_t(slot) >= eng->layers.size()) {
        g_last_error = "layer slot out of range";
        return -1;
    }
    LayerSlot& s = eng->layers[size_t(slot)];
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        if ((w1[e] == nullptr) != (w2[e] == nullptr)) {
            g_last_error = "expert " + std::to_string(e) + ": w1 and w2 must both be set or both null";
            return -1;
        }
        s.w1[e] = w1[e];
        s.w2[e] = w2[e];
    }
    s.set = true;
    return 0;
}

// Format of a layer slot's tiles: 4 (Bfp4, default) or 8 bits (Bfp8). Before its layout, which is checked against it.
int nc95_set_layer_bits(void* h, int slot, int bits) {
    auto* eng = static_cast<Engine*>(h);
    if (slot < 0 || size_t(slot) >= eng->layers.size() || (bits != 4 && bits != 8)) {
        g_last_error = "layer slot out of range, or a format of neither 4 nor 8 bits";
        return -1;
    }
    eng->layers[size_t(slot)].bits = bits;
    return 0;
}

// Tile order of a layer slot's expert pointers: 0 = device row-major TILE order (default), 1 = unit-major, 2 = banked
// (bank_bytes: the byte distance between consecutive banks of the image; a multiple of an expert's run, an eighth of nc95_expert_bytes).
int nc95_set_layer_layout2(void* h, int slot, int layout, uint64_t bank_bytes) {
    auto* eng = static_cast<Engine*>(h);
    if (slot < 0 || size_t(slot) >= eng->layers.size() || layout < 0 || layout > 2) {
        g_last_error = "layer slot or layout out of range";
        return -1;
    }
    const uint64_t run = expert_bytes(eng->layers[size_t(slot)].bits) / BANKS;
    if (layout == 2 && (bank_bytes == 0 || bank_bytes % run != 0)) {
        g_last_error = "banked layout: bank_bytes must be a positive multiple of " + std::to_string(run);
        return -1;
    }
    eng->layers[size_t(slot)].layout = layout;
    eng->layers[size_t(slot)].bank_bytes = layout == 2 ? bank_bytes : 0;
    return 0;
}

int nc95_set_layer_layout(void* h, int slot, int layout) {
    if (layout == 2) {
        g_last_error = "layout 2 needs nc95_set_layer_layout2 (bank_bytes)";
        return -1;
    }
    return nc95_set_layer_layout2(h, slot, layout, 0);
}

int nc95_set_layer_mask(void* h, int slot, const uint8_t* mask) {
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

// The missed experts' routed sum: lat [rows, 768] (fp32 / bf16), indices [rows, 10] (global ids), weights [rows, 10]
// (fp32 / bf16 slot weights, routed_scale included), miss [rows, 10] uint8 (nonzero = computed here; null = every
// slot) -> out [rows, 768] fp32. Returns 0 (complete), 1 (async idle-caller call started: nc95_finish before reading
// out or calling again), or < 0 (error, see nc95_last_error).
int nc95_routed(void* h, int slot, const void* lat, int lat_dtype, int rows, const void* indices, int idx_dtype,
                const void* weights, int w_dtype, const uint8_t* miss, float* out, int async) {
    auto* eng = static_cast<Engine*>(h);
    eng->error.clear();
    const int rc = eng->routed(slot, lat, lat_dtype, rows, indices, idx_dtype, weights, w_dtype, miss, out, LAT, TOPK,
                               TOPK, TOPK, async != 0);
    if (rc < 0) g_last_error = eng->error;
    return rc;
}

void nc95_finish(void* h) { static_cast<Engine*>(h)->finish(); }

void nc95_set_prefetch(int runs) { g_prefetch_rows.store(std::max(0, runs)); }
void nc95_set_caller_idle_rows(int rows) { g_caller_idle_rows.store(std::max(0, rows)); }
int nc95_default_caller_idle_rows() { return DEFAULT_CALLER_IDLE_ROWS; }
void nc95_set_row_block(int rows) { g_row_block.store(std::clamp(rows, 1, MAX_ROW_BLOCK)); }
// fine_max: calls with <= fine_max distinct experts use the fine widths. Widths: w1 1/2/4/8, w2 1/2/3/6.
void nc95_set_units(int fine_max, int fine_w1, int fine_w2, int coarse_w1, int coarse_w2) {
    g_fine_max_experts.store(std::max(0, fine_max));
    g_fine_w1.store(valid_w1(fine_w1));
    g_fine_w2.store(valid_w2(fine_w2));
    g_coarse_w1.store(valid_w1(coarse_w1));
    g_coarse_w2.store(valid_w2(coarse_w2));
}
void nc95_default_units(int* out5) {
    out5[0] = DEFAULT_FINE_MAX_EXPERTS;
    out5[1] = DEFAULT_FINE_W1;
    out5[2] = DEFAULT_FINE_W2;
    out5[3] = DEFAULT_COARSE_W1;
    out5[4] = DEFAULT_COARSE_W2;
}
void nc95_set_spans(int w1_span, int w2_span) {
    g_w1_span.store(std::clamp(w1_span, 1, 2));
    g_w2_span.store(std::clamp(w2_span, 1, 6));
}
int nc95_max_rows() { return MAX_ROWS; }
uint64_t nc95_expert_bytes(int bits) { return expert_bytes(bits); }

}  // extern "C"
