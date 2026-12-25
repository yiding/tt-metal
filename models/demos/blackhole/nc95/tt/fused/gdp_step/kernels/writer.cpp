// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused GDP step, writer (one value head per core): the next conv window (X3 rows rows..rows+2 -> window rows
// 0..2) and, for a verify, the history (X3 whole: rows 0..rows+2 = the conv inputs of window and rows); the state after
// each row (verify: snapshot row t; the last row: the state); the gated-norm output tiles.
// Compile-time args: 0 rows, 1 heads, 2 verify, 3 dvs (N19 dv split: this core's v columns / state / output tiles; half 0
// also the q / k window columns, after half 1's reader signals semaphore 2 (N29); the g hand-off to the other half,
// semaphore 1); TensorAccessorArgs of window, state, snap, hist, out.
// Runtime args: addresses of window, state, snap, hist, out; head; q, k, v first column tiles of the head; then (N13
// lanes mode) row0, lanes, and the NoC-0 / NoC-1 x, y of the head's lane-0 core (same half); d and the NoC-0 / NoC-1
// x, y of the other half's core (N19). Lanes mode: the output rows of lane l > 0 go into
// the lane-0 core's cb_rx at rows row0.. (L1 to L1), then its semaphore 0 + 1; the lane-0 core waits for lanes - 1,
// moves the received rows into its output tiles and writes whole tiles (no partial DRAM tile writes, which race in the
// DRAM controller's read-modify-write). lanes == 1 (B=1): whole tiles, no CB / semaphore.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "../../kernels/gdp_dm.h"
#include "cbs.h"
#include "../../kernels/gdp_qk_once.h"  // N47 q / k once per dv pair
#include "../../kernels/gdp_zone.h"  // DP12 / NX1 measurement zones (off by default)

using namespace gdp;
using namespace gdp_dm;

namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t heads = get_compile_time_arg_val(1);
constexpr bool verify = get_compile_time_arg_val(2) != 0;
constexpr uint32_t dvs = get_compile_time_arg_val(3);  // N19 dv split (cbs.h Split)
using SP = Split<dvs>;
constexpr uint32_t ct = SP::ct, dvl = SP::dvl, stl = SP::stl;
}  // namespace

void kernel_main() {
    GZONE("g-wr-all")
    uint32_t a = 0;
    const uint32_t win_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t snap_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hist_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t head = get_arg_val<uint32_t>(a++);
    const uint32_t q0 = get_arg_val<uint32_t>(a++);
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t v0 = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t lanes = get_arg_val<uint32_t>(a++);
    const uint32_t dest_x = get_arg_val<uint32_t>(a + 2 * noc_index);  // (noc0 x, y, noc1 x, y) of the lane-0 core
    const uint32_t dest_y = get_arg_val<uint32_t>(a + 2 * noc_index + 1);
    a += 4;
    const uint32_t d = get_arg_val<uint32_t>(a++);  // N19: the dv half, and the other half's core (noc0 x, y, noc1 x, y)
    const uint32_t mate_x = get_arg_val<uint32_t>(a + 2 * noc_index);
    const uint32_t mate_y = get_arg_val<uint32_t>(a + 2 * noc_index + 1);
    a += 4;
    // N29: the output tiles also go to an L1 activation width-shard (wo's DRAM-sharded matmul input; 0 = none):
    // address, tiles per shard core, shard core count, then per shard core NoC 0 x, y, NoC 1 x, y
    const uint32_t sh_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sh_tpc = get_arg_val<uint32_t>(a++);
    a++;  // shard core count
    const uint32_t sh_base = a;

    constexpr auto win_args = TensorAccessorArgs<4>();
    constexpr auto s_args = TensorAccessorArgs<win_args.next_compile_time_args_offset()>();
    constexpr auto snap_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<snap_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto W = TensorAccessor(win_args, win_addr);
    const auto S = TensorAccessor(s_args, s_addr);
    const auto SN = TensorAccessor(snap_args, snap_addr);
    const auto HI = TensorAccessor(hist_args, hist_addr);
    const auto O = TensorAccessor(out_args, out_addr);

    uint32_t col[ct];
    for (uint32_t g = 0; g < ct; ++g) {
        col[g] = SP::col(g, q0, k0, v0, d);
    }
    // dv split: the q / k columns are the same on both halves: half 0 writes them (N47 split: each half its own)
    const uint32_t g0 = (d == 0 || gdp_qk::on) ? 0 : q_tiles + k_tiles;

    // window / history
    GZB("g-wr-win")
    CircularBuffer(cb_wscr).reserve_back(ct);
    const uint32_t scr_l1 = CircularBuffer(cb_wscr).get_write_ptr();
#ifdef GDP_WIN_PAD_ZERO
    // The window tile written below is this scratch tile: rows 0..2 from X3, rows 3..31 (the [1, 1, 3, C] tensor's
    // tile padding) zero here, not this L1's leftovers from earlier programs (any bytes, non-finite bf16 included).
    // gdp_prefill's pre2 multiplies the whole window tile by a 0/1 matrix whose padding coefficients are 0 (the FPU
    // gives exactly 0 for a zero operand, so the leftovers never reached a live row; win_pad_check), but the window's
    // padding is now zero by construction. Before the X3 wait: the reader's reads hide it. The first owned tile is
    // filled by the RISC, the others copied from its zero bottom faces (1 KB) on the NoC.
    {
        uint32_t z = 0;
        for (uint32_t g = g0; g < ct; ++g) {
            if (!gdp_qk::owns_tile(g, d)) {
                continue;
            }
            const uint32_t t = scr_l1 + g * bf16_tile_bytes;
            if (z == 0) {
                fill_words(t, bf16_tile_bytes / 4, 0);
                z = t + 2 * bf16_face_bytes;
            } else {
                zero_rows_from_bf16(t, 3, z);
            }
        }
    }
#endif
    CircularBuffer(cb_x3).wait_front(ct);
    const uint32_t x3_l1 = CircularBuffer(cb_x3).get_read_ptr();
    for (uint32_t g = g0; g < ct; ++g) {
        if (!gdp_qk::owns_tile(g, d)) {
            continue;
        }
        copy_rows_top_bf16(scr_l1 + g * bf16_tile_bytes, 0, x3_l1 + g * bf16_tile_bytes, rows, 3);
    }
    noc_async_read_barrier();
    if constexpr (dvs == 2 && !gdp_qk::on) {  // N29: half 1's reader has read the shared q / k window (history) columns
        if (d == 0) {
            volatile tt_l1_ptr uint32_t* sp2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            noc_semaphore_wait(sp2, 1);
            noc_semaphore_set(sp2, 0);
        }
    }
    for (uint32_t g = g0; g < ct; ++g) {
        if (!gdp_qk::owns_tile(g, d)) {
            continue;
        }
        noc_async_write(scr_l1 + g * bf16_tile_bytes, W.get_noc_addr(col[g]), bf16_tile_bytes);
        if constexpr (verify) {
            noc_async_write(x3_l1 + g * bf16_tile_bytes, HI.get_noc_addr(col[g]), bf16_tile_bytes);
        }
    }
    noc_async_write_barrier();
    CircularBuffer(cb_x3).pop_front(ct);
    GZE

    if constexpr (gdp_qk::on) {  // N47: this half's normalised q / k rows into the other half's CBs
        GZONE("g-wr-qkx")
        constexpr uint32_t fb = fp32_tile_bytes;
        // compute pushes q, k_0, k_1, k_2 in order (slots it does not compute without a pack)
        const uint32_t nk = d == 0 ? head_tiles : k_tiles;
        CircularBuffer(cb_qh).wait_front(q_tiles);
        CircularBuffer(cb_ql).wait_front(q_tiles);
        CircularBuffer(cb_kh).wait_front(nk);
        CircularBuffer(cb_kl).wait_front(nk);
        auto send = [&](uint32_t l1, uint32_t bytes) { noc_async_write(l1, get_noc_addr(mate_x, mate_y, l1), bytes); };
        const uint32_t qh = CircularBuffer(cb_qh).get_read_ptr(), ql = CircularBuffer(cb_ql).get_read_ptr();
        const uint32_t kh = CircularBuffer(cb_kh).get_read_ptr(), kl = CircularBuffer(cb_kl).get_read_ptr();
        if (d == 0) {  // q, k_0
            send(qh, q_tiles * fb);
            send(ql, q_tiles * fb);
            send(kh, head_tiles * fb);
            send(kl, head_tiles * fb);
        } else {  // k_1, k_2
            send(kh + head_tiles * fb, 2 * head_tiles * fb);
            send(kl + head_tiles * fb, 2 * head_tiles * fb);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(mate_x, mate_y, get_semaphore(gdp_qk::sem_qkx)), 1);
        noc_async_atomic_barrier();
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gdp_qk::sem_qkx));
        noc_semaphore_wait(sp, 1);
        noc_semaphore_set(sp, 0);
        CircularBuffer(gdp_qk::cb_qkx).reserve_back(1);
        CircularBuffer(gdp_qk::cb_qkx).push_back(1);
    }

    // the state after each row
    for (uint32_t t = 0; t < rows; ++t) {
        GZONE("g-wr-st")  // row t's state (snapshot / final) written, after the compute's row
        CircularBuffer(cb_outs).wait_front(stl);
        const uint32_t l1 = CircularBuffer(cb_outs).get_read_ptr();
        for (uint32_t p = 0; p < stl; ++p) {
            const uint32_t gp = SP::state_tile(p, d);
            if constexpr (verify) {
                noc_async_write(
                    l1 + p * fp32_tile_bytes, SN.get_noc_addr((t * heads + head) * state_tiles + gp), fp32_tile_bytes);
            }
            if (t + 1 == rows) {
                noc_async_write(l1 + p * fp32_tile_bytes, S.get_noc_addr(head * state_tiles + gp), fp32_tile_bytes);
            }
        }
        noc_async_write_barrier();
        CircularBuffer(cb_outs).pop_front(stl);
    }

    if constexpr (dvs == 2) {
        // g hand-off: this half's g tiles into slots d*dvl.. of both halves' cb_g (same L1 address on every core: the
        // CB's first and only use), then semaphore 1 of the other half + 1; wait for the other half's, reset
        GZONE("g-wr-gx")
        CircularBuffer(cb_gx).wait_front(dvl);
        const uint32_t gx = CircularBuffer(cb_gx).get_read_ptr();
        CircularBuffer(cb_g).reserve_back(dv_tiles);
        const uint32_t gl = CircularBuffer(cb_g).get_write_ptr() + d * dvl * fp32_tile_bytes;
        local_copy(gl, gx, dvl * fp32_tile_bytes);
        noc_async_write(gx, get_noc_addr(mate_x, mate_y, gl), dvl * fp32_tile_bytes);
        noc_async_write_barrier();
        noc_async_read_barrier();
        noc_semaphore_inc(get_noc_addr(mate_x, mate_y, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(sp, 1);
        noc_semaphore_set(sp, 0);
        CircularBuffer(cb_g).push_back(dv_tiles);
        CircularBuffer(cb_gx).pop_front(dvl);
    }

    GZB("g-wr-owait") CircularBuffer(cb_out).wait_front(dvl); GZE
    const uint32_t ol = CircularBuffer(cb_out).get_read_ptr();
    if (lanes > 1 && row0 != 0) {  // lanes mode, lane > 0: rows 0..rows-1 -> the lane-0 core's cb_rx rows row0..
        GZONE("g-wr-lsend")
        const uint32_t rx = CircularBuffer(cb_rx).get_write_ptr();  // same address on every core
        for (uint32_t j = 0; j < dvl; ++j) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t off = f * bf16_face_bytes;
                noc_async_write(ol + j * bf16_tile_bytes + off,
                                get_noc_addr(dest_x, dest_y, rx + j * bf16_tile_bytes + off + row0 * bf16_row_bytes),
                                rows * bf16_row_bytes);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(dest_x, dest_y, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
    } else {
        if (lanes > 1) {  // lanes mode, lane 0: the other lanes' rows from cb_rx into the output tiles
            volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
            GZB("g-wr-lwait") noc_semaphore_wait(sp, lanes - 1); GZE
            noc_semaphore_set(sp, 0);
            const uint32_t rx = CircularBuffer(cb_rx).get_write_ptr();
            for (uint32_t j = 0; j < dvl; ++j) {
                copy_rows_top_bf16(ol + j * bf16_tile_bytes, rows, rx + j * bf16_tile_bytes, rows, (lanes - 1) * rows);
            }
            noc_async_read_barrier();
        }
        GZONE("g-wr-out")
        for (uint32_t j = 0; j < dvl; ++j) {
            const uint32_t t = head * dv_tiles + d * dvl + j;
            noc_async_write(ol + j * bf16_tile_bytes, O.get_noc_addr(t), bf16_tile_bytes);
            if (sh_addr != 0) {
                const uint32_t c = t / sh_tpc;
                const uint32_t x = get_arg_val<uint32_t>(sh_base + 4 * c + 2 * noc_index),
                               y = get_arg_val<uint32_t>(sh_base + 4 * c + 2 * noc_index + 1);
                noc_async_write(ol + j * bf16_tile_bytes, get_noc_addr(x, y, sh_addr + (t % sh_tpc) * bf16_tile_bytes),
                                bf16_tile_bytes);
            }
        }
    }
    noc_async_write_barrier();
    CircularBuffer(cb_out).pop_front(dvl);
}
