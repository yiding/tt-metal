# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa kv_l1_stage_rows (L1 KV staging) on Blackhole.

With kv_l1_stage_rows the worker cores first copy a window of cache rows from DRAM into their L1 (one slice per core)
and then gather every selected key inside the window from its owner core's L1 instead of DRAM. Only where the bytes
come from changes, so every check is bitwise against the unstaged op on the same inputs (plus a golden sanity check):
  - windows covering the whole cache, part of it (keys outside come from DRAM), a kv_valid_rows hint that moves the
    window, and a stale hint below the largest index;
  - fewer tokens than cores (cores with no token still stage and meet the barrier), bf16 and fp8 caches, an indexed
    cache, a non-rectangular core grid, repeated dispatches and program-cache hits with a changed hint / cache length;
  - the key-split program ignores the request.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from ttnn.operations.transformer_golden import MASKED_INDEX
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import golden, to_dev, pcc

BF16_KV = ttnn.transformer.SparseKVFormat.BF16
FP8_KV = ttnn.transformer.SparseKVFormat.FP8_E4M3
H = 32
TOPK = 2080
KC = 32


def _hifi4_fp32(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _indices(S, t, nv_fn, gen, topk=TOPK, lo=0):
    """Selections like the QSA prefill rows: random 4-row blocks from [lo, t) plus a short tail."""
    idx = torch.full((1, 1, S, topk), MASKED_INDEX, dtype=torch.int64)
    for s in range(S):
        nv = max(1, min(topk, nv_fn(s)))
        idx[0, 0, s, :nv] = lo + torch.randperm(t - lo, generator=gen)[:nv]
    return idx


def _inputs(S, t, k_dim, nv_fn, seed=0, topk=TOPK, lo=0, batch=1):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, S, k_dim, generator=gen).to(torch.bfloat16)
    kv = torch.randn(batch, 1, t, k_dim, generator=gen).to(torch.bfloat16)
    return q, kv, _indices(S, t, nv_fn, gen, topk, lo)


def _upload(device, q, kv, idx, kv_dtype=ttnn.bfloat16):
    return (
        to_dev(q, device, ttnn.bfloat16),
        to_dev(kv if kv_dtype == ttnn.bfloat16 else kv.float(), device, kv_dtype),
        to_dev(idx.to(torch.int32), device, ttnn.uint32),
    )


def _run(device, tensors, v_dim, stage=None, hint=None, kv_format=BF16_KV, splits=None, **kw):
    q_dev, kv_dev, idx_dev = tensors
    out = ttnn.transformer.sparse_sdpa(
        q_dev,
        kv_dev,
        idx_dev,
        v_dim,
        kv_format=kv_format,
        scale=q_dev.shape[-1] ** -0.5,
        k_chunk_size=KC,
        compute_kernel_config=_hifi4_fp32(device),
        num_key_splits=splits,
        kv_l1_stage_rows=stage,
        kv_valid_rows=hint,
        **kw,
    )
    return ttnn.to_torch(out)


def _bitwise(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@run_for_blackhole()
@pytest.mark.parametrize(
    "S,t,stage,hint",
    [
        (77, 4096, 4096, None),  # whole cache staged; fewer tokens than cores
        (77, 4096, 1024, None),  # window = the last rows below T; most keys from DRAM
        (77, 4096, 1024, 2500),  # window [2500 - R*cores, 2500): a hint inside the cache
        (77, 4096, 4096, 3000),  # stale hint: keys >= 3000 come from DRAM
        (256, 8192, 8192, 8192),  # every core has tokens
        (3, 4096, 4096, None),  # a few tokens
    ],
)
def test_sparse_sdpa_l1_stage_bitwise(device, S, t, stage, hint):
    """TP2 QSA geometry (K_DIM 512, v_dim 256): staged == unstaged bitwise; both close to the golden."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(S, t, k_dim, lambda s: [2048, 2051, 1, 31, 33, 700][s % 6], seed=S + t)
    tensors = _upload(device, q, kv, idx)
    base = _run(device, tensors, v_dim)
    out = _run(device, tensors, v_dim, stage=stage, hint=hint)
    assert _bitwise(out, base), f"S={S} t={t} stage={stage} hint={hint}"
    ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
    assert pcc(out.float()[:, :, : min(S, 8)], ref[:, :, : min(S, 8)]) >= 0.999


@run_for_blackhole()
def test_sparse_sdpa_l1_stage_tp1_geometry(device):
    """TP1 geometry (K_DIM 1024 rows, v_dim 512): 2 KB staged rows."""
    k_dim, v_dim = 1024, 512
    q, kv, idx = _inputs(40, 4096, k_dim, lambda s: 2048 - 17 * s, seed=5)
    tensors = _upload(device, q, kv, idx)
    base = _run(device, tensors, v_dim)
    assert _bitwise(_run(device, tensors, v_dim, stage=4096), base)


@run_for_blackhole()
def test_sparse_sdpa_l1_stage_fp8_kv(device):
    """An fp8_e4m3 cache stages its native 1-byte rows."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(50, 4096, k_dim, lambda s: 1000 + s, seed=9)
    tensors = _upload(device, q, kv, idx, kv_dtype=ttnn.fp8_e4m3)
    base = _run(device, tensors, v_dim, kv_format=FP8_KV)
    assert _bitwise(_run(device, tensors, v_dim, stage=2048, kv_format=FP8_KV), base)


@run_for_blackhole()
def test_sparse_sdpa_l1_stage_indexed_cache(device):
    """cache_batch_idx: the staged rows are the selected slot's."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(40, 2048, k_dim, lambda s: 600 + s, seed=13, batch=3)
    tensors = _upload(device, q, kv, idx)
    for slot in (0, 2):
        base = _run(device, tensors, v_dim, cache_batch_idx=slot)
        assert _bitwise(_run(device, tensors, v_dim, stage=2048, cache_batch_idx=slot), base), f"slot {slot}"


@run_for_blackhole()
def test_sparse_sdpa_l1_stage_sub_core_grid(device):
    """A non-rectangular worker grid (two ranges): the owner table follows the grid's core order."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(60, 4096, k_dim, lambda s: 2048, seed=17)
    tensors = _upload(device, q, kv, idx)
    grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3)),
            ttnn.CoreRange(ttnn.CoreCoord(5, 1), ttnn.CoreCoord(6, 4)),
        ]
    )
    base = _run(device, tensors, v_dim, sub_core_grids=grid)
    assert _bitwise(_run(device, tensors, v_dim, stage=4096, sub_core_grids=grid), base)


@run_for_blackhole()
def test_sparse_sdpa_l1_stage_repeat_and_cache_hits(device):
    """Back-to-back dispatches (the barrier's semaphores reset), and program-cache hits with a changed hint and a
    changed cache length (both dispatch values): bitwise every time, one program."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(100, 4096, k_dim, lambda s: 2048 if s % 3 else 77, seed=21)
    tensors = _upload(device, q, kv, idx)
    base = _run(device, tensors, v_dim)
    device.clear_program_cache()
    outs = [_run(device, tensors, v_dim, stage=2048, hint=h) for h in (None, None, 4096, 3000, 1500, None)]
    for i, out in enumerate(outs):
        assert _bitwise(out, base), f"dispatch {i}"
    entries = device.num_program_cache_entries()
    # A longer cache (same rows per core): the window moves with T, the program is reused.
    kv_long = torch.cat([kv, torch.randn(1, 1, 1024, k_dim).to(torch.bfloat16)], dim=2)
    tensors_long = (tensors[0], to_dev(kv_long, device, ttnn.bfloat16), tensors[2])
    assert _bitwise(_run(device, tensors_long, v_dim, stage=2048, hint=4096), base)
    assert device.num_program_cache_entries() == entries


@run_for_blackhole()
def test_sparse_sdpa_l1_stage_ignored_with_key_splits(device):
    """The key-split program ignores the staging request (same program, same output)."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(2, 4096, k_dim, lambda s: 2048, seed=25)
    tensors = _upload(device, q, kv, idx)
    split = _run(device, tensors, v_dim, splits=8)
    assert _bitwise(_run(device, tensors, v_dim, splits=8, stage=4096), split)


@run_for_blackhole()
@pytest.mark.parametrize("p0,t", [(0, 32768), (30720, 32768), (120000, 131072)])
def test_sparse_sdpa_l1_stage_qsa_prefill_slab(device, p0, t):
    """The QSA prefill slab (2048 rows at position p0, 512 random 4-row blocks + the causal tail, or every causal
    row while they fit the budget), staged over the model's window (the last 56k rows below p0 + 2048): bitwise."""
    k_dim, v_dim, S = 512, 256, 2048
    gen = torch.Generator().manual_seed(p0)
    q = torch.zeros(1, H, S, k_dim)
    q[:, :12, :, 256:] = torch.randn(1, 12, S, 256, generator=gen) * 2
    kv = (torch.randn(1, 1, t, k_dim, generator=gen) * 0.5).to(torch.bfloat16)
    idx = torch.full((1, 1, S, TOPK), MASKED_INDEX, dtype=torch.int64)
    for r in range(S):
        p = p0 + r
        c = (p + 1) // 4
        if c <= 512:
            row = torch.arange(p + 1)
        else:
            blocks = torch.randperm(c, generator=gen)[:512]
            row = torch.cat([(blocks[:, None] * 4 + torch.arange(4)).reshape(-1), torch.arange(4 * c, p + 1)])
        idx[0, 0, r, : row.numel()] = row
    tensors = _upload(device, q.to(torch.bfloat16), kv, idx)
    base = _run(device, tensors, v_dim)
    out = _run(device, tensors, v_dim, stage=56 * 1024, hint=p0 + S)
    assert _bitwise(out, base)
