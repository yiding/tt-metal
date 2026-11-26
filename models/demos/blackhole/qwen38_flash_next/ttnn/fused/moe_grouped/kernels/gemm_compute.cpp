// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped GEMM, compute. Per row tile t of the column: the gate/up projection of t (this core's gate/up groups,
// K tiles 0..hidden_tiles-1 ascending into fp32 DEST, then moe_compute's activation on the packer's SFPU -> cb_act),
// then the down projection of t - 1 (this core's down groups over the exchanged intermediate in each group's stored K
// order -> cb_out bf16 tiles). Every output tile is the same tile products in the same K order, fidelity and DEST
// format as moe_compute's expert rows program (rows_compute.cpp), so its rows are moe_compute's bit for bit.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/moe_activation.h"

namespace {

using ttnn::experimental::prim::detail::MoEActivationFunction;

constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_w01 = get_named_compile_time_arg_val("cb_w01");
constexpr uint32_t cb_w2 = get_named_compile_time_arg_val("cb_w2");
constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
constexpr uint32_t cb_inter = get_named_compile_time_arg_val("cb_inter");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_ctl = get_named_compile_time_arg_val("cb_ctl");
constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t intermediate_tiles = get_named_compile_time_arg_val("intermediate_tiles");
constexpr uint32_t w01_tiles = get_named_compile_time_arg_val("w01_tiles");
constexpr uint32_t w2_tiles = get_named_compile_time_arg_val("w2_tiles");
constexpr uint32_t act_tiles = get_named_compile_time_arg_val("act_tiles");
constexpr uint32_t out_tiles = get_named_compile_time_arg_val("out_tiles");
constexpr uint32_t max_groups = 4;
constexpr auto activation_function = MoEActivationFunction(get_named_compile_time_arg_val("activation_function"));
constexpr uint32_t full_width = 4;
constexpr uint32_t ablate = get_named_compile_time_arg_val("ablate");
// T10 `t10`: the down groups packed ROW_MAJOR into cb_out (pack_untilize_dest, group g at column g * width of an
// out_tiles-wide row; T2's held 941fbf4f); 0: bf16 tiles, untilized on the writer RISC
constexpr uint32_t out_untilize = get_named_compile_time_arg_val("t10");
// T10 `x_tilize`: this core's x piece of row tile t (cb_xrm, 32 ROW_MAJOR rows of x_piece tiles) tilized by the
// unpacker (tilize_block -> cb_xt; bf16 through srcA and DEST and back, an exact copy) for the reader to multicast;
// row tile t + 1 is tilized between the gate/up of t and the down of t - 1, so the column's x exchange of t + 1 runs
// under the down. 0: the reader RISC tilizes.
constexpr uint32_t x_tilize = get_named_compile_time_arg_val("x_tilize");
constexpr uint32_t cb_xrm = get_named_compile_time_arg_val("cb_xrm");
constexpr uint32_t cb_xt = get_named_compile_time_arg_val("cb_xt");
constexpr uint32_t x_piece = hidden_tiles / get_named_compile_time_arg_val("column_cores");

struct Groups {
    uint32_t count;
    uint32_t width[max_groups];
    uint32_t first_tile[max_groups];  // in the core's weight slot
    uint32_t korder[max_groups][intermediate_tiles];
};

// moe_compute's pack_activation (rows_compute.cpp): the activation of a `width`-tile group on the packer's SFPU,
// DEST 0 (and 2) -> cb_act from first_tile.
FORCE_INLINE void pack_activation(uint32_t width, uint32_t first_tile) {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    if (width == full_width) {
        ::moe_activation::PackActivation<activation_function, /*kPairs=*/2>::compute();
    } else {
        ::moe_activation::PackActivation<activation_function, /*kPairs=*/1>::compute();
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile<true>(0, cb_act, first_tile);
    if (width == full_width) {
        pack_tile<true>(2, cb_act, first_tile + 1);
    }
}

FORCE_INLINE void gate_up(const Groups& gu) {
    if constexpr (activation_function != MoEActivationFunction::GELU) {
        ::moe_activation::pack_init_activation<activation_function>();
    }
    cb_wait_front(cb_x, hidden_tiles);
    cb_reserve_back(cb_act, act_tiles);
    uint32_t act_tile = 0;
    for (uint32_t g = 0; g < gu.count; ++g) {
        const uint32_t width = gu.width[g];
        matmul_block_init(cb_x, cb_w01, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < ((ablate & 4) ? 0 : hidden_tiles); ++k) {
            matmul_block(cb_x, cb_w01, k, gu.first_tile[g] + k * width, 0, false, width, 1, 1);
        }
        tile_regs_commit();
        pack_activation(width, act_tile);
        tile_regs_release();
        act_tile += width / 2;
    }
    cb_push_back(cb_act, act_tiles);
    cb_pop_front(cb_x, hidden_tiles);
}

// The packer's untilize mode for the down groups of this core (all of one width: 4, or 2 on the half-group cores).
// The BH DEST remap is configured once at the start (kernel_main), so these per-row-tile inits are packer-only
// (configure_remap = false): moe_compute's comment on tt-metal#17132 is about the MATH remap write racing in-flight
// packs.
template <uint32_t width>
FORCE_INLINE void down_groups(const Groups& dn) {
    if constexpr (out_untilize != 0) {
        pack_untilize_dest_init<width, out_tiles, false, TILE_C_DIM, false, /*configure_remap=*/false>(cb_out);
    }
    uint32_t out_tile = 0;
    for (uint32_t g = 0; g < dn.count; ++g) {
        matmul_block_init(cb_inter, cb_w2, /*transpose=*/false, /*ct_dim=*/width, /*rt_dim=*/1, /*kt_dim=*/1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < ((ablate & 8) ? 0 : intermediate_tiles); ++i) {
            matmul_block(cb_inter, cb_w2, dn.korder[g][i], dn.first_tile[g] + i * width, 0, false, width, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (out_untilize != 0) {
            pack_untilize_dest<width, out_tiles>(cb_out, 1, g);
        } else {
            for (uint32_t q = 0; q < width; ++q) {
                pack_tile<true>(q, cb_out, out_tile + q);
            }
        }
        tile_regs_release();
        out_tile += width;
    }
    if constexpr (out_untilize != 0) {
        pack_untilize_uninit(cb_out);
    }
}

FORCE_INLINE void down(const Groups& dn) {
    cb_wait_front(cb_inter, intermediate_tiles);
    cb_reserve_back(cb_out, out_tiles);
    if (dn.width[0] == full_width) {
        down_groups<full_width>(dn);
    } else {
        down_groups<full_width / 2>(dn);
    }
    cb_push_back(cb_out, out_tiles);
    cb_pop_front(cb_inter, intermediate_tiles);
}

FORCE_INLINE void tilize_x() {
    reconfig_data_format_srca(cb_w01, cb_xrm);
    tilize_init(cb_xrm, x_piece, cb_xt);
    cb_wait_front(cb_xrm, x_piece);
    cb_reserve_back(cb_xt, x_piece);
    tilize_block(cb_xrm, x_piece, cb_xt);
    cb_push_back(cb_xt, x_piece);
    cb_pop_front(cb_xrm, x_piece);
    tilize_uninit(cb_xrm, cb_xt);
    reconfig_data_format_srca(cb_xrm, cb_w01);
}

}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    Groups gu{}, dn{};
    gu.count = get_arg_val<uint32_t>(arg++);
    for (uint32_t g = 0; g < gu.count; ++g) {
        gu.width[g] = get_arg_val<uint32_t>(arg++);
        gu.first_tile[g] = get_arg_val<uint32_t>(arg++);
    }
    dn.count = get_arg_val<uint32_t>(arg++);
    for (uint32_t g = 0; g < dn.count; ++g) {
        dn.width[g] = get_arg_val<uint32_t>(arg++);
        dn.first_tile[g] = get_arg_val<uint32_t>(arg++);
        for (uint32_t i = 0; i < intermediate_tiles; ++i) {
            dn.korder[g][i] = get_arg_val<uint32_t>(arg++);
        }
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w01, cb_act);
    cb_wait_front(cb_ctl, 1);
    const uint32_t jobs = read_tile_value(cb_ctl, 0, 0);
    if (jobs == 0) {
        return;
    }
    if constexpr (out_untilize != 0) {
        // the BH DEST remap pack_untilize needs, once, before any math or pack of this kernel
        pack_untilize_dest_init<full_width, out_tiles>(cb_out);
        pack_untilize_uninit(cb_out);
    }
    pack_reconfig_data_format(cb_act);
    reconfig_data_format_srcb(cb_x);
    reconfig_data_format_srca(cb_w01);
    MATH((ckernel::zeroacc()));

    // step s: gate/up of row tile s, then down of row tile s - 1 (whose intermediate the writers exchanged meanwhile)
    uint32_t gu_job = 0, gu_in_job = 0, dn_job = 0, dn_in_job = 0;
    uint32_t gu_job_tiles = (read_tile_value(cb_ctl, 0, 2 + 2) + 31) / 32;
    uint32_t dn_job_tiles = gu_job_tiles;
    const uint32_t total = read_tile_value(cb_ctl, 0, 1);
    if constexpr (x_tilize != 0) {
        if (total > 0) {
            tilize_x();  // row tile 0
        }
    }
    for (uint32_t step = 0; step <= total; ++step) {
        if (step < total) {
            if (gu_in_job == 0) {
                cb_wait_front(cb_w01, w01_tiles);
            }
            gate_up(gu);
            if (++gu_in_job == gu_job_tiles) {
                cb_pop_front(cb_w01, w01_tiles);
                gu_in_job = 0;
                if (++gu_job < jobs) {
                    gu_job_tiles = (read_tile_value(cb_ctl, 0, 2 + 3 * gu_job + 2) + 31) / 32;
                }
            }
            if constexpr (x_tilize != 0) {
                if (step + 1 < total) {
                    tilize_x();
                }
            }
        }
        if (step > 0) {
            if (dn_in_job == 0) {
                cb_wait_front(cb_w2, w2_tiles);
            }
            down(dn);
            if (++dn_in_job == dn_job_tiles) {
                cb_pop_front(cb_w2, w2_tiles);
                dn_in_job = 0;
                if (++dn_job < jobs) {
                    dn_job_tiles = (read_tile_value(cb_ctl, 0, 2 + 3 * dn_job + 2) + 31) / 32;
                }
            }
        }
    }
}
