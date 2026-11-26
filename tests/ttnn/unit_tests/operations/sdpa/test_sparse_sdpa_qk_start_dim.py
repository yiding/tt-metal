# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa qk_start_dim (the QK product over head-dim columns [qk_start_dim, K_DIM) only) on Blackhole.

For a q whose leading qk_start_dim columns are zero (q = [0 | q_k] against cache rows [V | K]), the skipped products
are exact zeros, so the output must be bitwise the full product's: one-core-per-token, staged, key-split, fp8 cache,
partial / masked chunks, k_chunk > 32 and several query tile-rows. With a non-zero prefix the output must match the
golden of the truncated product. Bad values are rejected.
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


def _inputs(H, S, t, k_dim, zero_cols, nv_fn, seed, topk=2080, real_heads=None):
    gen = torch.Generator().manual_seed(seed)
    q = torch.zeros(1, H, S, k_dim)
    heads = H if real_heads is None else real_heads
    q[:, :heads, :, zero_cols:] = torch.randn(1, heads, S, k_dim - zero_cols, generator=gen) * 2
    kv = (torch.randn(1, 1, t, k_dim, generator=gen) * 0.5).to(torch.bfloat16)
    idx = torch.full((1, 1, S, topk), MASKED_INDEX, dtype=torch.int64)
    for s in range(S):
        nv = max(1, min(topk, nv_fn(s)))
        idx[0, 0, s, :nv] = torch.randperm(t, generator=gen)[:nv]
    return q.to(torch.bfloat16), kv, idx


def _upload(device, q, kv, idx, kv_dtype=ttnn.bfloat16):
    return (
        to_dev(q, device, ttnn.bfloat16),
        to_dev(kv if kv_dtype == ttnn.bfloat16 else kv.float(), device, kv_dtype),
        to_dev(idx.to(torch.int32), device, ttnn.uint32),
    )


def _run(device, tensors, v_dim, kc=32, kv_format=BF16_KV, **kw):
    q_dev, kv_dev, idx_dev = tensors
    out = ttnn.transformer.sparse_sdpa(
        q_dev,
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


@run_for_blackhole()
@pytest.mark.parametrize(
    "H,S,t,k_dim,v_dim,start,kc,extra",
    [
        (32, 77, 4096, 512, 256, 256, 32, {}),  # TP2 QSA geometry, ragged rows, partial chunks
        (32, 300, 8192, 512, 256, 256, 32, {"kv_l1_stage_rows": 8192}),  # staged
        (32, 2, 4096, 512, 256, 256, 32, {"num_key_splits": 8}),  # key split (decode / verify)
        (32, 40, 4096, 1024, 512, 512, 32, {}),  # TP1 geometry
        (32, 40, 4096, 512, 256, 128, 32, {}),  # a prefix shorter than v_dim
        (32, 40, 4096, 512, 256, 256, 160, {}),  # k_chunk > 32 (several key tiles per chunk)
        (64, 40, 4096, 512, 256, 256, 32, {}),  # two query tile-rows
    ],
)
def test_sparse_sdpa_qk_start_dim_bitwise(device, H, S, t, k_dim, v_dim, start, kc, extra):
    """q zero in its leading `start` columns: qk_start_dim=start is bitwise qk_start_dim=0."""
    q, kv, idx = _inputs(
        H, S, t, k_dim, start, lambda s: [2048, 2051, 1, 31, 33, 700][s % 6], seed=S + t + start, real_heads=12
    )
    tensors = _upload(device, q, kv, idx)
    base = _run(device, tensors, v_dim, kc=kc, **extra)
    out = _run(device, tensors, v_dim, kc=kc, qk_start_dim=start, **extra)
    assert _bitwise(out, base), f"H={H} S={S} start={start} kc={kc} {extra}"
    ref = golden(q.float(), kv.float(), idx, 256**-0.5, v_dim).float()
    assert pcc(out.float()[:, :, : min(S, 8)], ref[:, :, : min(S, 8)]) >= 0.999


@run_for_blackhole()
def test_sparse_sdpa_qk_start_dim_fp8_kv(device):
    """An fp8_e4m3 cache (bfp8 K tiles)."""
    q, kv, idx = _inputs(32, 50, 4096, 512, 256, lambda s: 1000 + s, seed=9, real_heads=12)
    tensors = _upload(device, q, kv, idx, kv_dtype=ttnn.fp8_e4m3)
    base = _run(device, tensors, 256, kv_format=FP8_KV)
    assert _bitwise(_run(device, tensors, 256, kv_format=FP8_KV, qk_start_dim=256), base)


@run_for_blackhole()
def test_sparse_sdpa_qk_start_dim_truncated_product(device):
    """A non-zero prefix is ignored: the output is the golden over the truncated q/K columns."""
    k_dim, v_dim, start = 512, 256, 256
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(1, 32, 40, k_dim, generator=gen).to(torch.bfloat16)
    kv = (torch.randn(1, 1, 4096, k_dim, generator=gen) * 0.5).to(torch.bfloat16)
    idx = torch.full((1, 1, 40, 2080), MASKED_INDEX, dtype=torch.int64)
    for s in range(40):
        idx[0, 0, s, : 900 + s] = torch.randperm(4096, generator=gen)[: 900 + s]
    out = _run(device, _upload(device, q, kv, idx), v_dim, qk_start_dim=start)
    q_trunc = q.float().clone()
    q_trunc[..., :start] = 0
    ref = golden(q_trunc, kv.float(), idx, 256**-0.5, v_dim).float()
    assert pcc(out.float(), ref) >= 0.999


@run_for_blackhole()
def test_sparse_sdpa_qk_start_dim_program_cache(device):
    """qk_start_dim is part of the program: 0 and 256 are distinct programs, each reused."""
    q, kv, idx = _inputs(32, 40, 4096, 512, 256, lambda s: 600 + s, seed=13, real_heads=12)
    tensors = _upload(device, q, kv, idx)
    device.clear_program_cache()
    a = _run(device, tensors, 256)
    b = _run(device, tensors, 256, qk_start_dim=256)
    entries = device.num_program_cache_entries()
    assert _bitwise(_run(device, tensors, 256, qk_start_dim=256), b)
    assert _bitwise(_run(device, tensors, 256), a)
    assert device.num_program_cache_entries() == entries
    assert _bitwise(a, b)


@run_for_blackhole()
@pytest.mark.parametrize("start", [16, 512, 600])
def test_sparse_sdpa_qk_start_dim_rejected(device, expect_error, start):
    """Not a multiple of 32, or not below K_DIM."""
    q, kv, idx = _inputs(32, 4, 1024, 512, 256, lambda s: 100, seed=1)
    tensors = _upload(device, q, kv, idx)
    with expect_error(RuntimeError, "qk_start_dim"):
        _run(device, tensors, 256, qk_start_dim=start)
