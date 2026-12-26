// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! How all cores get to know the lanes' positions: one core, with dealer.rs, reads them, deals out the others, and sends both to all of them. Else each of the 109 cores would read a page per lane, all from the same DRAM bank.
use super::deal::*;
use crate::safe::*;

/// The lanes' positions, then their shares as words. The rest is 0.
pub type Lanes16 = Line<U32, 16>;
// Semaphores 0 to 3 are those of the trees in select.rs.
link! { Where = semaphore 4 { 0: Lanes16, 1 }; }

/// The line, from the positions
#[allow(dead_code)]
pub fn line(positions: &[u32; LANES_MAX], lanes: usize, rows: u32, cores: u32, most: u32) -> [Element<U32>; 16] {
    let Some(shares) = deal(&positions[..lanes], rows, cores, most) else { panic!() };
    core::array::from_fn(|i| Element::new(if i < LANES_MAX { positions[i] } else if i < LANES_MAX + lanes { shares[i - LANES_MAX].word() } else { 0 }))
}
/// The work of a core, from the line
#[allow(dead_code)]
pub fn work(line: &Numbers<U32, 16>, core: u32, lanes: usize, rows: u32, most: u32) -> Option<Work> {
    let positions: [u32; LANES_MAX] = core::array::from_fn(|i| line.get(i as u32).value());
    let shares: [Share; LANES_MAX] = core::array::from_fn(|i| Share::of(line.get((LANES_MAX + i) as u32).value()));
    Work::of(core, &shares[..lanes], &positions[..lanes], rows, most)
}
