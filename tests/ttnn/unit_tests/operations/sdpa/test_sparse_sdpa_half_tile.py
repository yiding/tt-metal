# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa with H = 16 query heads (16x32 tiles) on Blackhole.

Sixteen heads run on 16x32 query-row tiles (Q, scores, running max / sum / output), half the math of a 32-row tile.
Every query row's arithmetic is the same as on a 32x32 tile, so the output must be bitwise the first 16 heads of the
same call with the heads zero-padded to 32: ragged valid-key counts (partial and fully masked tiles), single-chunk
tokens, staged and unstaged gathers, an fp8 cache, qk_start_dim, the QSA prefill slab. Unsupported
combinations (key splits, k_chunk_size > 32, attention sink, scaled FP8 cache) are rejected.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from ttnn.operations.transformer_golden import MASKED_INDEX
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import golden, to_dev, pcc

BF16_KV = ttnn.transformer.SparseKVFormat.BF16
FP8_KV = ttnn.transformer.SparseKVFormat.FP8_E4M3


def _hifi4_fp32(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _indices(S, t, nv_fn, gen, topk):
    idx = torch.full((1, 1, S, topk), MASKED_INDEX, dtype=torch.int64)
    for s in range(S):
        nv = max(1, min(topk, t, nv_fn(s)))
        idx[0, 0, s, :nv] = torch.randperm(t, generator=gen)[:nv]
    return idx


def _run(device, q, kv_dev, idx_dev, v_dim, kc=32, kv_format=BF16_KV, **kw):
    out = ttnn.transformer.sparse_sdpa(
        to_dev(q, device, ttnn.bfloat16),
        kv_dev,
        idx_dev,
        v_dim,
        kv_format=kv_format,
        scale=256**-0.5,
        k_chunk_size=kc,
        compute_kernel_config=_hifi4_fp32(device),
        **kw,
    )
    return ttnn.to_torch(out)


def _bitwise(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _check(device, q16, kv, idx, v_dim, kv_dtype=ttnn.bfloat16, **kw):
    """H=16 == the first 16 heads of the zero-padded H=32 call, bitwise; returns the H=16 output."""
    kv_dev = to_dev(kv if kv_dtype == ttnn.bfloat16 else kv.float(), device, kv_dtype)
    idx_dev = to_dev(idx.to(torch.int32), device, ttnn.uint32)
    q32 = torch.cat([q16, torch.zeros_like(q16)], dim=1)
    out16 = _run(device, q16, kv_dev, idx_dev, v_dim, **kw)
    out32 = _run(device, q32, kv_dev, idx_dev, v_dim, **kw)
    assert out16.shape[1] == 16
    assert _bitwise(out16, out32[:, :16].contiguous())
    return out16


@run_for_blackhole()
@pytest.mark.parametrize(
    "S,t,k_dim,v_dim,start,kc,extra",
    [
        (77, 4096, 512, 256, 256, 32, {}),  # TP2 QSA geometry, ragged rows
        (77, 4096, 512, 256, 0, 32, {}),  # without qk_start_dim
        (300, 8192, 512, 256, 256, 32, {"kv_l1_stage_rows": 8192}),  # staged
        (40, 4096, 1024, 512, 512, 32, {}),  # TP1 row geometry
        (3, 1024, 576, 512, 0, 32, {}),  # DeepSeek-like head dim
    ],
)
def test_sparse_sdpa_half_tile_bitwise(device, S, t, k_dim, v_dim, start, kc, extra):
    gen = torch.Generator().manual_seed(S + t + kc)
    q = torch.zeros(1, 16, S, k_dim)
    q[:, :12, :, start:] = torch.randn(1, 12, S, k_dim - start, generator=gen) * 2
    q = q.to(torch.bfloat16)
    kv = (torch.randn(1, 1, t, k_dim, generator=gen) * 0.5).to(torch.bfloat16)
    idx = _indices(S, t, lambda s: [2048, 2051, 1, 31, 33, 700][s % 6], gen, 2080)
    kw = dict(extra)
    if start:
        kw["qk_start_dim"] = start
    out = _check(device, q, kv, idx, v_dim, kc=kc, **kw)
    ref = golden(q.float(), kv.float(), idx, 256**-0.5, v_dim).float()
    assert pcc(out.float()[:, :, : min(S, 8)], ref[:, :, : min(S, 8)]) >= 0.999


@run_for_blackhole()
def test_sparse_sdpa_half_tile_all_heads_real(device):
    """All 16 heads carry data (no zero rows)."""
    gen = torch.Generator().manual_seed(7)
    q = torch.randn(1, 16, 50, 512, generator=gen).to(torch.bfloat16)
    kv = (torch.randn(1, 1, 4096, 512, generator=gen) * 0.5).to(torch.bfloat16)
    idx = _indices(50, 4096, lambda s: 100 + 37 * s, gen, 2080)
    out = _check(device, q, kv, idx, 256)
    ref = golden(q.float(), kv.float(), idx, 256**-0.5, 256).float()
    assert pcc(out.float()[:, :, :8], ref[:, :, :8]) >= 0.999


@run_for_blackhole()
def test_sparse_sdpa_half_tile_fp8_kv(device):
    gen = torch.Generator().manual_seed(9)
    q = torch.zeros(1, 16, 50, 512)
    q[:, :12, :, 256:] = torch.randn(1, 12, 50, 256, generator=gen) * 2
    kv = (torch.randn(1, 1, 4096, 512, generator=gen) * 0.5).to(torch.bfloat16)
    idx = _indices(50, 4096, lambda s: 1000 + s, gen, 2080)
    _check(device, q.to(torch.bfloat16), kv, idx, 256, kv_dtype=ttnn.fp8_e4m3, kv_format=FP8_KV, qk_start_dim=256)


@run_for_blackhole()
@pytest.mark.parametrize("p0,t", [(0, 32768), (30720, 32768)])
def test_sparse_sdpa_half_tile_qsa_prefill_slab(device, p0, t):
    """The QSA prefill slab (2048 rows at p0: 512 random 4-row blocks + the causal tail), staged."""
    S = 2048
    gen = torch.Generator().manual_seed(p0)
    q = torch.zeros(1, 16, S, 512)
    q[:, :12, :, 256:] = torch.randn(1, 12, S, 256, generator=gen) * 2
    kv = (torch.randn(1, 1, t, 512, generator=gen) * 0.5).to(torch.bfloat16)
    idx = torch.full((1, 1, S, 2080), MASKED_INDEX, dtype=torch.int64)
    for r in range(S):
        p = p0 + r
        c = (p + 1) // 4
        if c <= 512:
            row = torch.arange(p + 1)
        else:
            blocks = torch.randperm(c, generator=gen)[:512]
            row = torch.cat([(blocks[:, None] * 4 + torch.arange(4)).reshape(-1), torch.arange(4 * c, p + 1)])
        idx[0, 0, r, : row.numel()] = row
    _check(device, q.to(torch.bfloat16), kv, idx, 256, kv_l1_stage_rows=56 * 1024, kv_valid_rows=p0 + S, qk_start_dim=256)


@run_for_blackhole()
def test_sparse_sdpa_half_tile_key_split_rejected(device, expect_error):
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(1, 16, 1, 512, generator=gen).to(torch.bfloat16)
    kv = to_dev((torch.randn(1, 1, 1024, 512, generator=gen) * 0.5).to(torch.bfloat16), device, ttnn.bfloat16)
    idx = to_dev(_indices(1, 1024, lambda s: 900, gen, 1024).to(torch.int32), device, ttnn.uint32)
    with expect_error(RuntimeError, "16x32 tiles"):
        _run(device, q, kv, idx, 256, num_key_splits=8)


@run_for_blackhole()
def test_sparse_sdpa_half_tile_k_chunk_rejected(device, expect_error):
    gen = torch.Generator().manual_seed(2)
    q = torch.randn(1, 16, 4, 512, generator=gen).to(torch.bfloat16)
    kv = to_dev((torch.randn(1, 1, 4096, 512, generator=gen) * 0.5).to(torch.bfloat16), device, ttnn.bfloat16)
    idx = to_dev(_indices(4, 4096, lambda s: 300, gen, 2080).to(torch.int32), device, ttnn.uint32)
    with expect_error(RuntimeError, "16x32 tiles"):
        _run(device, q, kv, idx, 256, kc=160)


@run_for_blackhole()
@pytest.mark.parametrize("heads", [8, 24, 48])
def test_sparse_sdpa_head_count_rejected(device, expect_error, heads):
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(1, heads, 4, 512, generator=gen).to(torch.bfloat16)
    kv = to_dev((torch.randn(1, 1, 1024, 512, generator=gen) * 0.5).to(torch.bfloat16), device, ttnn.bfloat16)
    idx = to_dev(_indices(4, 1024, lambda s: 100, gen, 128).to(torch.int32), device, ttnn.uint32)
    with expect_error(RuntimeError, "H must be"):
        _run(device, q, kv, idx, 256)
