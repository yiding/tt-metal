// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_score reader. Reads the R row positions (fp32 [1, 1, R, 1] tile, exact integers) and derives the live key
// bound B = min(Sp, max(topk, ceil32(max position + 1))) -- the top-k search length; scores are computed for key tiles
// [0, B / 32) only. Those tiles are dealt over the first `active` cores (at least min_tiles each, so a short context
// does not pay every core's query read); this core takes its contiguous share [c0, c0 + nc).
// Feeds the compute: the 16 index-query tiles (faces 0-1 = rows 0..15 read, faces 2-3 zero), the four fp32 per-head
// weight tiles built from the [1, 1, R, 4] fp32 weight tile, then batches of kb key tiles x 4 dim tiles of the index
// cache [1, 1, Smax, 128] bf16 TILE.
// bound_q (a power of two >= 32) is the rounding quantum of B: 2048 makes B a whole number of the top-k's 2048-key
// chunks, so a decode row and the same row inside a verify (whose B covers 3 more rows) get the same B except when a
// 2048 boundary falls between them; topk_large_indices orders tied keys differently for different search lengths.
// SCORE_RT (N52 run-time width): the key bucket is not compiled in: Sp = min(smax, the smallest min_bucket * 2^j >=
// base + wadd) with base = row 0 of a second position tile (the step's verify base: every unit of a step uses the
// step's bucket); Sp replaces sp_tiles * 32 as the cap of B, and the top-k search length ceil_topk(max(Sp, topk)) goes
// to the writer (mailbox word 3 + rows_max). Equal to the compiled form at the same Sp.
// Compile-time args: TensorAccessorArgs q, ik, w, pos (, base with SCORE_RT). Named: rows, sp_tiles, kb, topk,
// min_tiles, bound_q (, wadd, smax, min_bucket with SCORE_RT).
// Runtime args: 0 q, 1 ik, 2 w, 3 pos addresses, 4 core index, 5 cores (, 6 base address with SCORE_RT).
// PAGED (N54): ik is a paged index-key pool; 4 more runtime args (paged.h: table address, lane row, page bytes, lbs)
// after the above, named cb_pt = the table row's L1 page. Key tile row t is read from the pool tile row of the lane's
// logical tile row t; the rest is unchanged.
// Last runtime arg (DSL1, every form): row0, the first of this call's `rows` rows in the q / w tiles (a lane's rows of
// the lane-major step tile; 0 = rows 0..rows-1 as before). The positions stay the call's own tile (rows 0..rows-1).
// Rows row0.. are moved to rows 0.. of the L1 query faces (an exact copy; rows >= rows of those faces are not used:
// every output row depends on its own query row only, and only rows < rows are written).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dsa_select_cbs.h"
#ifdef PAGED
#include "../../kernels/paged.h"
#endif

using namespace dsa_select;

namespace {
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t sp_tiles = get_named_compile_time_arg_val("sp_tiles");
constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
constexpr uint32_t topk = get_named_compile_time_arg_val("topk");
constexpr uint32_t min_tiles = get_named_compile_time_arg_val("min_tiles");
constexpr uint32_t bound_q = get_named_compile_time_arg_val("bound_q");
static_assert(bound_q >= 32 && (bound_q & (bound_q - 1)) == 0, "bound_q: a power of two >= 32");

// fp32 bits of a non-negative integer-valued float (< 2^24) -> the integer
inline uint32_t f2u(uint32_t b) {
    const uint32_t e = (b >> 23) & 0xFF;
    if (e < 127) {
        return 0;
    }
    const uint32_t m = (b & 0x7FFFFF) | 0x800000;
    const uint32_t sh = e - 127;
    return sh >= 23 ? (m << (sh - 23)) : (m >> (23 - sh));
}

inline void zero(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}
}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t ik_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t cores = get_arg_val<uint32_t>(5);

    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto ik_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<ik_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(q_args, q_addr);
    const auto ik = TensorAccessor(ik_args, ik_addr);
    const auto wt = TensorAccessor(w_args, w_addr);
    const auto pos = TensorAccessor(pos_args, pos_addr);

#if defined(PAGED) && defined(SCORE_RT)
    constexpr uint32_t row0_arg = 11;
#elif defined(PAGED)
    constexpr uint32_t row0_arg = 10;
#elif defined(SCORE_RT)
    constexpr uint32_t row0_arg = 7;
#else
    constexpr uint32_t row0_arg = 6;
#endif
    const uint32_t row0 = get_arg_val<uint32_t>(row0_arg);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t scratch = get_write_ptr(cb_scratch);  // 2 KB: position face, weight face
    noc_async_read(pos.get_noc_addr(0), scratch, 1024);
    noc_async_read(wt.get_noc_addr(0), scratch + 1024, 1024);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    volatile tt_l1_ptr uint32_t* ww = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024);
    uint32_t p[rows];
    uint32_t pmax = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        p[r] = f2u(pw[r * 16]);
        pmax = p[r] > pmax ? p[r] : pmax;
    }
#ifdef SCORE_RT
    constexpr uint32_t wadd = get_named_compile_time_arg_val("wadd");
    constexpr uint32_t smax = get_named_compile_time_arg_val("smax");
    constexpr uint32_t min_bucket = get_named_compile_time_arg_val("min_bucket");
    constexpr auto base_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    const auto basep = TensorAccessor(base_args, get_arg_val<uint32_t>(6));
    noc_async_read(basep.get_noc_addr(0), scratch, 64);  // the position face's first row (p[] already taken)
    noc_async_read_barrier();
    const uint32_t need = f2u(pw[0]) + wadd;
    uint32_t sp = min_bucket;
    while (sp < need) {
        sp *= 2;
    }
    sp = sp > smax ? smax : sp;
    const uint32_t cap = sp;
    const uint32_t wlen = ((sp > topk ? sp : topk) + topk - 1) / topk * topk;
#else
    const uint32_t cap = sp_tiles * 32;
    const uint32_t wlen = 0;
#endif
    uint32_t bound = (pmax + 1 + bound_q - 1) & ~(bound_q - 1);
    bound = bound < topk ? topk : bound;
    bound = bound > cap ? cap : bound;
    const uint32_t nt = bound / 32;
    uint32_t active = (nt + min_tiles - 1) / min_tiles;
    active = active > cores ? cores : (active == 0 ? 1 : active);
    uint32_t c0 = 0, nc = 0;
    if (core < active) {
        const uint32_t base = nt / active, extra = nt % active;
        c0 = core * base + (core < extra ? core : extra);
        nc = base + (core < extra ? 1 : 0);
    }

    // mailboxes: compute (nc), writer (c0, nc, bound, positions)
    cb_reserve_back(cb_meta_c, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta_c))[0] = nc;
    cb_push_back(cb_meta_c, 1);
    cb_reserve_back(cb_meta_w, 1);
    volatile tt_l1_ptr uint32_t* mw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta_w));
    mw[0] = c0;
    mw[1] = nc;
    mw[2] = bound;
    for (uint32_t r = 0; r < rows; ++r) {
        mw[3 + r] = p[r];
    }
    mw[3 + rows_max] = wlen;
    cb_push_back(cb_meta_w, 1);
    if (nc == 0) {
        return;
    }
#ifdef PAGED
#ifdef SCORE_RT
    constexpr uint32_t pt_arg = 7;
#else
    constexpr uint32_t pt_arg = 6;
#endif
    constexpr uint32_t cb_pt = get_named_compile_time_arg_val("cb_pt");
    cb_reserve_back(cb_pt, 1);
    const nc95_paged::Table pt = nc95_paged::load_args(pt_arg, get_write_ptr(cb_pt));
#endif

    // index query: faces 0-1 of each of the 16 tiles (rows 0..15), faces 2-3 zero
    cb_reserve_back(cb_q, 16);
    const uint32_t qa = get_write_ptr(cb_q);
    for (uint32_t t = 0; t < 16; ++t) {
        noc_async_read(q.get_noc_addr(t), qa + t * 2048, 1024);
        zero(qa + t * 2048 + 1024, 1024);
    }
    // weights: tile h row r = w[r, h] in all 32 columns (faces 0, 1); other rows zero
    cb_reserve_back(cb_w, 4);
    const uint32_t wa = get_write_ptr(cb_w);
    zero(wa, 4 * 4096);
    for (uint32_t h = 0; h < 4; ++h) {
        volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wa + h * 4096);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t v = ww[(row0 + r) * 16 + h];
            for (uint32_t c = 0; c < 16; ++c) {
                tile[r * 16 + c] = v;        // face 0
                tile[256 + r * 16 + c] = v;  // face 1
            }
        }
    }
    noc_async_read_barrier();
    if (row0 != 0) {  // rows row0.. -> rows 0.. of faces 0 and 1 (ascending: a source row is read before it is overwritten)
        for (uint32_t t = 0; t < 16; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                volatile tt_l1_ptr uint32_t* fa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qa + t * 2048 + f * 512);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t w = 0; w < 8; ++w) {
                        fa[r * 8 + w] = fa[(row0 + r) * 8 + w];
                    }
                }
            }
        }
    }
    cb_push_back(cb_q, 16);
    cb_push_back(cb_w, 4);

    for (uint32_t b0 = 0; b0 < nc; b0 += kb) {
        const uint32_t kk = nc - b0 < kb ? nc - b0 : kb;
        cb_reserve_back(cb_k, kb * 4);
        const uint32_t ka = get_write_ptr(cb_k);
        for (uint32_t j = 0; j < kk; ++j) {
#ifdef PAGED
            const uint32_t tile0 = nc95_paged::tile_row(pt, c0 + b0 + j) * 4;
#else
            const uint32_t tile0 = (c0 + b0 + j) * 4;
#endif
            for (uint32_t d = 0; d < 4; ++d) {
                noc_async_read(ik.get_noc_addr(tile0 + d), ka + (j * 4 + d) * 2048, 2048);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, kb * 4);
    }
}
