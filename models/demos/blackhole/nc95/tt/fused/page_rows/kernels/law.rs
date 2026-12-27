// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Which pool row a lane's row is, and which part of a call a processor does. Without the kernel library, so that tests/test_page_rows_rust_no_device.py can run it on the host.

/// What to add to the rows of a lane's block `block` to get those of the pool's block `at`.
#[inline(always)]
pub fn step(block: u32, at: u32, shift: u32) -> u32 { at.wrapping_sub(block) << shift }

/// The pool row of row `id`. Without a block for it, it stays as it is: that is 0xFFFFFFFF, no key.
#[inline(always)]
pub fn pool_row(id: u32, steps: &[u32], shift: u32) -> u32 {
    match steps.get((id >> shift) as usize) { Some(step) => id.wrapping_add(*step), None => id }
}

/// Whether a call of `rows` rows of `pieces` pieces each is dealt out by the piece: if there are as many processors as pieces. Else each gets whole rows, `workers` apart.
#[inline(always)]
pub fn by_pieces(rows: u32, pieces: u32, workers: u32) -> bool { rows <= workers / pieces }
