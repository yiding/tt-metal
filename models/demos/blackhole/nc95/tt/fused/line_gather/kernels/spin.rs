// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For the check tools (`line_gather.spin`): one core that is busy for some time, so that its card starts its next program late.
#![forbid(unsafe_code)]
use crate::safe::*;

kernel! {
    spin
    constants { }
    buffers { }
    tensors { }
    args { rounds: u32 }
}

fn spin(mut k: Kernel, _: Buffers, _: Tensors, a: Args) {
    k.reader(|_| for i in 0..a.rounds { core::hint::black_box(i); });
}
