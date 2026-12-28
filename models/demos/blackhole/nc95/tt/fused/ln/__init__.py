# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused LayerNorm (N11 item 3): bf16(((x - mean) * rsqrt(var + eps)) * w + b) of x [1, 1, rows, D] (rows <= 16)
as one program (the DSA indexer's q-input and k norms; replaces ~15 composed programs each). N cores split the hidden,
and one more adds their row sums of x and x^2, as in tt/fused/resid. Not bitwise
against Ops.layer_norm: one-pass variance (E[x^2] - mean^2) and a different summation order (~1e-7 relative), output
rounded to bf16 (what both consumers do next).

w_rep, b_rep: fp32 [1, 1, 32, D] (resid.replicate_rows of the host vectors).
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt.fused.resid import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

BF16 = ttnn.bfloat16
MAX_ROWS = 16


def run(x, w_rep, b_rep, eps: float, cores: int | None = None, shard=None):
    """shard (N29, rows <= 32): an L1 width-sharded memory config (a DRAM-sharded matmul's activation layout): the
    output tiles are also written there; returns (out, shard tensor)."""
    rows = int(tuple(x.shape)[-2])
    D = int(tuple(x.shape)[-1])
    assert D % 32 == 0 and x.layout == ttnn.TILE_LAYOUT, (x.shape, x.dtype)
    DT = D // 32
    N = cores or max(n for n in range(1, min(rust.MAX_CORES, DT) + 1) if DT % n == 0)
    assert DT % N == 0
    refuse("ln", rust.unsupported_ln(rows=rows, bf16=x.dtype == BF16, n=N))
    out, sht = rust.ln(x, w_rep, b_rep, eps, n=N, shard=shard)
    return out if shard is None else (out, sht)
