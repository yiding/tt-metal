// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For kernels that write several blocks at the same time
use crate::safe::*;

/// Writes that are under way, at most N. The buffer needs room for one more, as the next block is filled before the oldest one is waited for.
pub struct OnTheWay<'scope, R, const N: usize> { under_way: [Option<Started<'scope, R>>; N], next: usize }
impl<'scope, R: Arrive, const N: usize> OnTheWay<'scope, R, N> {
    pub fn new() -> Self { OnTheWay { under_way: [const { None }; N], next: 0 } }
    /// What the oldest one wrote goes back to its buffer.
    #[inline(always)]
    pub fn add(&mut self, x: Started<'scope, R>) {
        if let Some(oldest) = self.under_way[self.next].replace(x) { oldest.wait(); }
        self.next = if self.next + 1 == N { 0 } else { self.next + 1 };
    }
}
