// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_select compute: topk_large_indices' multi-core top-k for 512 of a row (its reduce_segmented_row and
// merge_landed_survivor with their calls in the same order, so that equal scores end up in the same order), but it adds
// the halves of both devices itself, gives the blocks the numbers they have in the cache, and on a row's first core
// makes 4 tokens of each block. NO_SORT: for the simulator, which can't run topk_xl; blocks 0 to 511 are chosen.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "common.h"
#ifdef TRISC_MATH
#include "llk_sfpu/ckernel_sfpu_binary.h"
// Value 0 becomes value 0 plus the next tile's, rounded to bfloat16, ties to even: what add_binary_tile<NearestEven>
// gives with 16-bit Dst. Only 512 numbers.
inline void add_next() {
#pragma GCC unroll 1  // unrolled, the compiler could take the replay buffer for it, where the sort has its own
    for (uint32_t i = 0; i < 16; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0], y = sfpi::dst_reg[32];
        sfpi::dst_reg[0] = float32_to_bf16_rne(x + y);
        sfpi::dst_reg++;
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
inline void still() { addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7); }
// The 512 blocks in the first half of a tile, of chunks first to first + chunks - 1: each becomes the block of the
// cache that it is in. A page of the cache holds whole chunks.
inline void to_pages(uint32_t first, uint32_t chunks, const uint32_t* gain) {
    still();
    for (uint32_t c = 0; c < chunks; ++c) {
        TT_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, gain[c] & 0xffff);
        TT_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_UPPER, gain[c] >> 16);
        // Of a chunk that has moved already the number can be that of a later one, so first find out which are which:
        // bit 31.
        for (uint32_t row = 0; row < 32; row += 4) {
            for (uint32_t odd = 0; odd < 4; odd += 2) {
                TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, row + odd);
                TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
                TTI_SFPSHFT((-9) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1);
                TT_SFPIADD(
                    (-(first + c)) & 0xfff,
                    p_sfpu::LREG1,
                    p_sfpu::LREG1,
                    sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPSETCC(0, p_sfpu::LREG1, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
                TTI_SFPIADD(
                    0, p_sfpu::LREG4, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
                TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, row + odd);
                TTI_SFPENCC(0, 0, 0, 0);
            }
        }
    }
    if (chunks > 1) {
        TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, 0xffff);
        TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_UPPER, 0x7fff);
        for (uint32_t row = 0; row < 32; row += 4) {
            for (uint32_t odd = 0; odd < 4; odd += 2) {
                TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, row + odd);
                TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);
                TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, row + odd);
            }
        }
    }
}
// Of the 512 blocks in the first half of this tile, block i in row i % 32 and column i / 32, the 2048 tokens in the
// first halves of the next 4 tiles. Token 4 * i + j comes to the place where, after each face is transposed, untilizing
// the 4 tiles has it: 8 faces next to each other, so face i % 32 / 4, row 4 * (i % 4) + j, column i / 32.
inline void to_tokens() {
    still();
    for (uint32_t face = 0; face < 8; ++face) {
        const uint32_t to = 64 * (1 + face / 2) + 16 * (face % 2);
        for (uint32_t odd = 0; odd < 4; odd += 2) {
            TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 4 * face + odd);
            TTI_SFPSHFT(2, p_sfpu::LREG0, p_sfpu::LREG0, 1);
            TTI_SFPIADD(1, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(2, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(3, p_sfpu::LREG0, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPTRANSP(0, 0, 0, 0);
            TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, to + odd);
            TT_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, to + 4 + odd);
            TT_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, to + 8 + odd);
            TT_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, to + 12 + odd);
        }
    }
}
#ifdef NO_SORT
// Blocks 0 to 511 as the sort leaves them, block i in row i % 32 and column i / 32.
inline void in_order() {
    for (uint32_t i = 0; i < 16; ++i) {
        sfpi::vUInt lane = sfpi::as<sfpi::vUInt>(sfpi::vConstTileId);
        sfpi::vUInt x = ((lane & 14) << 5) + (lane >> 4) + 2 * (i & ~1u) + 32 * (i & 1);
        sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>() = x;
        sfpi::dst_reg++;
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
#endif
#endif
#ifdef NO_SORT  // for the simulator, which can't run it: only what moves the data
#define SORT(...)
#else
#define SORT(...) __VA_ARGS__
#endif
ALWI void chunk_to(uint32_t dst, uint32_t elements, uint32_t stamp, bool ascending, bool first) {
    cb_wait_front(cb_halves, 2);
    if (first) {
        topk_xl_copy_tile_init(cb_halves);
    } else {
        topk_xl_copy_tile_init_short(cb_halves);
    }
    topk_xl_copy_tile<K>(cb_halves, dst, 0, elements);
    topk_xl_copy_tile<K>(cb_halves, dst + 1, 1, elements);
    cb_pop_front(cb_halves, 2);
    MATH((_llk_math_eltwise_unary_sfpu_params_(add_next, dst, VectorMode::RC_custom)));
    SORT(topk_xl_add_lsb_indices_init();)
    SORT(topk_xl_add_lsb_indices_rt<K>(dst, stamp);)
    SORT(if (first) { topk_xl_init<K, true>(); } else { topk_large_indices_reinit_fused_after_stamp(); })
    SORT(topk_xl_local_sort<K>(dst, ascending);)
}
// Where chunk of the row has its last valid block. After it, large negative numbers, as the mask has them.
ALWI uint32_t elements_of(const Work& w, uint32_t chunk) {
    const uint32_t first = chunk * K, end = w.complete < w.bound ? w.complete : w.bound;
    return end <= first ? 0 : end - first < K ? end - first : K;
}

void kernel_main() {
    const uint32_t row = get_arg_val<uint32_t>(0), split = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_halves, cb_ids);
    if (split == 0) {
        pack_untilize_dest_init<4, 4>(cb_ids);
    } else {
        pack_untilize_dest_init<1, 1>(cb_ids);
    }
    cb_wait_front(cb_meta, 1);
    const uint32_t position = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);
    const Work w = work_of(position, row, split);
    if (split >= w.active) {
        return;
    }
    const bool sends = split != 0;
    tile_regs_acquire();
    const uint32_t end = w.mine.first_chunk + w.mine.num_chunks;
    for (uint32_t from = w.mine.first_chunk, segment = 0; from < end; ++segment) {
        const uint32_t block = from / 32, stop = (block + 1) * 32 < end ? (block + 1) * 32 : end,
                       base = segment ? 2 : 0;
        const bool last = stop == end, mirror = segment || (last && sends && !w.children);
        chunk_to(base, elements_of(w, from), from & 31, false, segment == 0);
        if (from + 1 == stop) {
            SORT(topk_xl_rebuild<K, true>(base, mirror);)
        } else {
            for (uint32_t chunk = from + 1; chunk < stop; ++chunk) {
                chunk_to(base + 1, elements_of(w, chunk), chunk & 31, true, false);
                SORT(topk_xl_merge<K, true>(base);)
                SORT(topk_xl_rebuild<K, true>(base, mirror && chunk + 1 == stop);)
            }
        }
        SORT(topk_xl_separate_indices_row_major_global_init();)
        SORT(topk_xl_separate_indices_row_major_global_base<K>(base, block * 32 * K);)
        if (segment) {
            SORT(topk_xl_init<K, false>();)
            SORT(topk_xl_merge<K, false>(0);)
            SORT(topk_xl_rebuild<K, false>(0, last && sends && !w.children);)
        }
        from = stop;
    }
#ifdef NO_SORT
    MATH((_llk_math_eltwise_unary_sfpu_params_(in_order, 1, VectorMode::RC_custom)));
#endif
    [[maybe_unused]] uint32_t gain[16];  // MAX_CORE_CHUNKS; only the math core uses it
    cb_wait_front(cb_table, 1);
    for (uint32_t c = 0; c < w.mine.num_chunks; ++c) {
        gain[c] = read_tile_value(cb_table, 0, c);
    }
    cb_pop_front(cb_table, 1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        to_pages, 1, VectorMode::RC_custom, w.mine.first_chunk, w.mine.num_chunks, gain)));
    for (uint32_t child = 0; child < w.children; ++child) {
        cb_wait_front(cb_landing, 2);
        reconfig_data_format_srca(cb_landing);
        copy_init(cb_landing);
        copy_tile(cb_landing, 0, 2);
        copy_tile(cb_landing, 1, 3);
        cb_pop_front(cb_landing, 2);
        reconfig_data_format_srca(cb_halves);
        SORT(topk_xl_init<K, false>();)
        SORT(topk_xl_merge<K, false>(0);)
        SORT(topk_xl_rebuild<K, false>(0, sends && child + 1 == w.children);)
    }
    if (sends) {
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_send, 2);
        pack_untilize_uninit(cb_send);
        pack_reconfig_data_format(cb_send);
        pack_tile(0, cb_send);
        pack_tile(1, cb_send);
        cb_push_back(cb_send, 2);
    } else {
        MATH((_llk_math_eltwise_unary_sfpu_params_(to_tokens, 1, VectorMode::RC_custom)));
        transpose_dest_init<true, false>(cb_ids);
        for (uint32_t t = 2; t < 6; ++t) {
            transpose_dest<true, false>(t);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_ids, 1);
        pack_untilize_dest<4, 4>(cb_ids, 1, 0, 2);
        cb_push_back(cb_ids, 1);
    }
    tile_regs_release();
    // The sort leaves the SFPU's LaneConfig with a bit set that other programs may not expect.
    MATH((TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0)));
    MATH((TTI_SFPCONFIG(0, 0xF, 0)));
    if (sends || w.children) {  // as in topk_large_indices: one copy, so that the unpacker is as programs expect it
        reconfig_data_format_srca(cb_halves);
        copy_init(cb_halves);
        tile_regs_acquire();
        copy_tile(cb_halves, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}
