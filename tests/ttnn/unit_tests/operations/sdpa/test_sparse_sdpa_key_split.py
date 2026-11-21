# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa num_key_splits (flash-decode key split) on Blackhole.

With num_key_splits each query token's selected keys are dealt over several cores at run time (from the token's
valid-key count); the per-core online-softmax partials (max, row-sum, unnormalized output) are merged up a binomial
tree and normalized once. The math is the unsplit op's up to accumulation order, so the checks are:
  - accuracy vs the torch golden (PCC, max abs error), and not worse than the unsplit op's error by more than a small
    margin (both are bf16 pipelines; the split only reorders the bf16 running-state roundings);
  - the default (no / 1 split, or a split that does not fit the grid) is bitwise the unsplit program;
  - one program serves every valid-key count (run-time split), also under trace replay.
Decode geometries: 32 padded heads, K_DIM 512 / v_dim 256 (and 1024 / 512), TOPK 2080 (2048 + a tail), k_chunk 32.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from ttnn.operations.transformer_golden import MASKED_INDEX
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import golden, to_dev, pcc

BF16_KV = ttnn.transformer.SparseKVFormat.BF16
H = 32
TOPK = 2080
KC = 32
T = 8192


def _hifi4_fp32(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _inputs(S, nvs, k_dim, seed=0, heads=H, topk=TOPK, t=T):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(1, heads, S, k_dim, generator=gen).to(torch.bfloat16)
    kv = torch.randn(1, 1, t, k_dim, generator=gen).to(torch.bfloat16)
    idx = torch.full((1, 1, S, topk), MASKED_INDEX, dtype=torch.int64)
    for s in range(S):
        nv = nvs[s % len(nvs)]
        idx[0, 0, s, :nv] = torch.randperm(t, generator=gen)[:nv]
    return q, kv, idx


def _run(device, tensors, v_dim, splits, config=None, kc=KC, sink=None):
    q_dev, kv_dev, idx_dev = tensors
    out = ttnn.transformer.sparse_sdpa(
        q_dev,
        kv_dev,
        idx_dev,
        v_dim,
        kv_format=BF16_KV,
        scale=q_dev.shape[-1] ** -0.5,
        k_chunk_size=kc,
        compute_kernel_config=config if config is not None else _hifi4_fp32(device),
        attention_sink=sink,
        num_key_splits=splits,
    )
    return ttnn.to_torch(out).float()


def _upload(device, q, kv, idx):
    return (
        to_dev(q, device, ttnn.bfloat16),
        to_dev(kv, device, ttnn.bfloat16),
        to_dev(idx.to(torch.int32), device, ttnn.uint32),
    )


def _check(split_out, base_out, ref, label):
    p = pcc(split_out, ref)
    err = (split_out - ref).abs().max().item()
    base_err = (base_out - ref).abs().max().item()
    mean_err = (split_out - ref).abs().mean().item()
    base_mean = (base_out - ref).abs().mean().item()
    assert p >= 0.999, f"{label}: PCC {p:.6f}"
    # The split reorders bf16 roundings of the running state; it must not be materially less accurate.
    assert err <= 1.5 * base_err + 2e-3, f"{label}: max err {err:.4g} vs unsplit {base_err:.4g}"
    assert mean_err <= 1.25 * base_mean + 1e-4, f"{label}: mean err {mean_err:.4g} vs unsplit {base_mean:.4g}"
    return p, err, base_err


@run_for_blackhole()
@pytest.mark.parametrize("splits", [2, 8, 16, 64])
@pytest.mark.parametrize("S", [1, 5])
@pytest.mark.parametrize("nv", [1, 31, 32, 33, 100, 512, 1000, 2048, 2055, 2080])
def test_sparse_sdpa_key_split_decode(device, S, nv, splits):
    """TP2 decode geometry (K_DIM 512, v_dim 256), every key-count regime: one key, partial and full single
    chunks, fewer chunks than splits (empty splits), the budget, the budget plus the reuse tail, the full row."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(S, [nv, max(1, nv // 3), max(1, nv - 7)], k_dim, seed=nv + 7 * S)
    tensors = _upload(device, q, kv, idx)
    ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
    base = _run(device, tensors, v_dim, None)
    out = _run(device, tensors, v_dim, splits)
    _check(out, base, ref, f"S={S} nv={nv} splits={splits}")


@run_for_blackhole()
@pytest.mark.parametrize("S,nvs", [(1, [2048]), (5, [2055, 2054, 2053, 2052, 2051]), (32, [2048, 700, 31])])
def test_sparse_sdpa_key_split_tp1_geometry(device, S, nvs):
    """TP1 geometry (both K/V heads per row: K_DIM 1024, v_dim 512); S=32 is the MTP verify tile (fits 3 splits)."""
    k_dim, v_dim = 1024, 512
    q, kv, idx = _inputs(S, nvs, k_dim, seed=S)
    tensors = _upload(device, q, kv, idx)
    ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
    base = _run(device, tensors, v_dim, None)
    out = _run(device, tensors, v_dim, 16)
    _check(out, base, ref, f"tp1 S={S}")


@run_for_blackhole()
def test_sparse_sdpa_key_split_verify_tile(device):
    """The 32-row MTP verify tile at TP2 geometry: 32 rows x splits must fit the grid, so the cap applies."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(32, [2055, 2054, 2053, 2052, 2051, 1, 64, 1500], k_dim, seed=3)
    tensors = _upload(device, q, kv, idx)
    ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
    base = _run(device, tensors, v_dim, None)
    out = _run(device, tensors, v_dim, 16)
    _check(out, base, ref, "verify tile")


@run_for_blackhole()
def test_sparse_sdpa_key_split_default_unchanged(device):
    """No split, num_key_splits=1, and a split that cannot fit (S * 2 > cores) all run the unsplit program:
    bitwise equal outputs."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(5, [2048, 100, 33], k_dim, seed=11)
    tensors = _upload(device, q, kv, idx)
    base = _run(device, tensors, v_dim, None)
    assert torch.equal(_run(device, tensors, v_dim, 1), base)
    assert torch.equal(_run(device, tensors, v_dim, 0), base)
    grid = device.compute_with_storage_grid_size()
    S = grid.x * grid.y  # S * 2 > cores: falls back
    q, kv, idx = _inputs(S, [64, 33], k_dim, seed=12, topk=64, t=1024)
    tensors = _upload(device, q, kv, idx)
    assert torch.equal(_run(device, tensors, v_dim, 8), _run(device, tensors, v_dim, None))


@run_for_blackhole()
def test_sparse_sdpa_key_split_one_program_all_lengths(device):
    """The chunk deal is computed on device from the index row: every valid-key count reuses one program."""
    k_dim, v_dim = 512, 256
    device.clear_program_cache()
    for nv in (2048, 1, 33, 700, 2080, 96):
        q, kv, idx = _inputs(1, [nv], k_dim, seed=nv)
        tensors = _upload(device, q, kv, idx)
        ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
        out = _run(device, tensors, v_dim, 16)
        assert pcc(out, ref) >= 0.999, f"nv={nv}"
    n = device.num_program_cache_entries()
    assert n == 1, f"{n} program-cache entries across valid-key counts (expected 1)"


@run_for_blackhole()
@pytest.mark.parametrize("device_params", [{"trace_region_size": 4 << 20}], indirect=True)
def test_sparse_sdpa_key_split_trace(device):
    """One captured trace, replayed after rewriting the index row in place at several valid-key counts."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(1, [2048], k_dim, seed=5)
    q_dev, kv_dev, idx_dev = _upload(device, q, kv, idx)
    config = _hifi4_fp32(device)

    def call():
        return ttnn.transformer.sparse_sdpa(
            q_dev,
            kv_dev,
            idx_dev,
            v_dim,
            kv_format=BF16_KV,
            scale=k_dim**-0.5,
            k_chunk_size=KC,
            compute_kernel_config=config,
            num_key_splits=16,
        )

    ttnn.deallocate(call())  # compile outside the capture
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    out_dev = call()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        gen = torch.Generator().manual_seed(9)
        for nv in (2048, 1, 300, 2080, 64, 1023):
            idx = torch.full((1, 1, 1, TOPK), MASKED_INDEX, dtype=torch.int64)
            idx[0, 0, 0, :nv] = torch.randperm(T, generator=gen)[:nv]
            host = ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(host, idx_dev)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            out = ttnn.to_torch(out_dev).float()
            ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
            fresh = _run(device, (q_dev, kv_dev, idx_dev), v_dim, 16)
            assert torch.equal(out, fresh), f"replay at nv={nv} differs from an eager call"
            assert pcc(out, ref) >= 0.999, f"replay at nv={nv}"
    finally:
        ttnn.release_trace(device, trace_id)


@run_for_blackhole()
def test_sparse_sdpa_key_split_query_groups_and_default_config(device):
    """H = 128 under the op's default compute config (HiFi2, approx exp, bf16 DEST: 4 query tile-rows in one DST
    group) and H = 192 under fp32 DEST (qsb 3 -> 2 query groups): the merge runs per query group."""
    for heads, config in ((128, None), (192, "fp32")):
        k_dim, v_dim = 512, 256
        q, kv, idx = _inputs(2, [1500, 77], k_dim, seed=heads, heads=heads)
        tensors = _upload(device, q, kv, idx)
        ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
        cfg = _hifi4_fp32(device) if config == "fp32" else ttnn.init_device_compute_kernel_config(device.arch())
        base = _run(device, tensors, v_dim, None, config=cfg)
        out = _run(device, tensors, v_dim, 8, config=cfg)
        _check(out, base, ref, f"H={heads}")


@run_for_blackhole()
def test_sparse_sdpa_key_split_attention_sink(device):
    """The sink joins the denominator once, at split 0's normalize, against the merged max."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(3, [2048, 40, 900], k_dim, seed=21)
    scale = k_dim**-0.5
    sink = (torch.linspace(-4, 8, H) / scale).reshape(1, 1, 1, H).to(torch.bfloat16)
    sink_dev = to_dev(sink, device, ttnn.bfloat16)
    tensors = _upload(device, q, kv, idx)
    ref = golden(q.float(), kv.float(), idx, scale, v_dim, sink.float().reshape(1, H, 1, 1)).float()
    base = _run(device, tensors, v_dim, None, sink=sink_dev)
    out = _run(device, tensors, v_dim, 16, sink=sink_dev)
    _check(out, base, ref, "sink")


@run_for_blackhole()
def test_sparse_sdpa_key_split_larger_chunk(device):
    """k_chunk 128 (the op default) with a split: chunk deal over 16 chunks of a 2048-key row."""
    k_dim, v_dim = 512, 256
    q, kv, idx = _inputs(1, [2048], k_dim, seed=31, topk=2048)
    tensors = _upload(device, q, kv, idx)
    ref = golden(q.float(), kv.float(), idx, k_dim**-0.5, v_dim).float()
    base = _run(device, tensors, v_dim, None, kc=128)
    for splits in (3, 16):
        out = _run(device, tensors, v_dim, splits, kc=128)
        _check(out, base, ref, f"kc128 splits={splits}")
