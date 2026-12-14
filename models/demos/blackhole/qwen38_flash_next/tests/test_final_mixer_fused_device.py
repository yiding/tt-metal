# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""dm2: the fused final mixer (``QWEN38_FINAL_MIXER_FUSED``: ttnn/fused/gr_read's programs on the padded GR-layout
weights) against the chain, bitwise on every device, at TP2 (simulator x2 or the p150s).

Both namespaces, the production dense dtype and BF16, checkpoint weights and random weights in the same prepared
layout; the 1-row ``__call__`` and ``rows`` at 1 / 2 / 5 / 10 / 32 rows (flat views and the permute form), every real
row of the output. The same file serves the second model (``QWEN38_MODEL=qwen4-35b-a3b`` and its checkpoint).

    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_final_mixer_fused_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import final_mixer as FM
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1"
    or TP_SIZE not in FM.FUSED_TP
    or not os.environ.get("QWEN38_CHECKPOINT"),
    reason="requires a held TP2 mesh (simulator x2 or the p150s) and QWEN38_CHECKPOINT",
)

BRANCHES = FM.RESIDUAL_BRANCHES
ROW_COUNTS = tuple(int(r) for r in os.environ.get("DM2_ROWS", "1,2,5,10,32").split(","))
SCALES = (0.02, 1.0, 9.0)


def _bits(host: torch.Tensor) -> torch.Tensor:
    return host.to(torch.bfloat16).contiguous().view(torch.int16)


def _pair(harness, namespace, dtype, cache_root, synthetic_seed=None, monkeypatch=None):
    """(chain, fused) mixers on the same weights; ``synthetic_seed`` replaces the prepared weights by random ones."""

    if synthetic_seed is not None:
        original = FM._prepare

        def random_prepare(source):
            prepared = original(source)
            gen = torch.Generator().manual_seed(synthetic_seed)
            out = {}
            for name, value in prepared.items():
                noise = torch.randn(value.shape, generator=gen, dtype=torch.float32)
                if name == "norm_scale":
                    out[name] = (0.25 * (1.0 + 0.2 * noise)).to(value.dtype)
                else:
                    out[name] = (noise * value.float().std().clamp(min=1e-3) * 1.5).to(value.dtype)
            return out

        monkeypatch.setattr(FM, "_prepare", random_prepare)
    mixers = []
    for fused in (False, True):
        weights = FM.Qwen38TTNNFinalMixerWeights.from_checkpoint(
            harness.checkpoint,
            harness.placement,
            harness.mesh_device,
            harness.contract,
            cache_root / ("fused" if fused else "chain"),
            namespace=namespace,
            tt_metal_sha=harness.tt_metal_sha,
            weight_dtype=dtype,
            fused=fused,
        )
        assert weights.fused == fused
        mixers.append(
            FM.Qwen38TTNNFinalMixer(
                harness.mesh_device, harness.contract, weights, collective_topology=harness.topology
            )
        )
    return mixers


def _equal(got, want, rows, label):
    for d, (g, w) in enumerate(zip(ttnn.get_device_tensors(got), ttnn.get_device_tensors(want))):
        gt, wt = ttnn.to_torch(g), ttnn.to_torch(w)
        assert tuple(gt.shape) == tuple(wt.shape), f"{label} device {d}: {tuple(gt.shape)} vs {tuple(wt.shape)}"
        gt, wt = gt[..., :rows, :], wt[..., :rows, :]
        gb, wb = _bits(gt), _bits(wt)
        diff = int((gb != wb).sum())
        assert diff == 0, (
            f"{label} device {d}: {diff} of {gb.numel()} words differ, "
            f"max |d| {float((gt.float() - wt.float()).abs().max()):.3e}"
        )


def _check(harness, chain, fused, seed, label):
    gen = torch.Generator().manual_seed(seed)
    checked = 0
    for trial, scale in enumerate(SCALES):
        # The 1-row __call__ ([1,4,1,H] -> [1,1,1,H]).
        host = (torch.randn((1, BRANCHES, 1, HIDDEN_SIZE), generator=gen) * scale).to(torch.bfloat16)
        x = harness.upload_sharded(host)
        want, got = chain(x), fused(x)
        _equal(got, want, 1, f"{label} __call__ scale {scale}")
        ttnn.deallocate(want), ttnn.deallocate(got), ttnn.deallocate(x)
        checked += 1
        for rows in ROW_COUNTS:
            host = (torch.randn((1, BRANCHES, rows, HIDDEN_SIZE), generator=gen) * scale).to(torch.bfloat16)
            x = harness.upload_sharded(host)
            want = chain.rows(x, flat_views=True)
            for flat_views in (True, False):
                got = fused.rows(x, flat_views=flat_views)
                _equal(got, want, rows, f"{label} rows {rows} flat_views {flat_views} scale {scale}")
                ttnn.deallocate(got)
                checked += 1
            if trial == 0:
                # the chain's permute form is the flat-view form (the reference the fused path must match)
                plain = chain.rows(x, flat_views=False)
                _equal(plain, want, rows, f"{label} chain rows {rows} permute vs view")
                ttnn.deallocate(plain)
            ttnn.deallocate(want), ttnn.deallocate(x)
    return checked


def _dtypes():
    plan = default_dense_weight_plan().dtype("final_mixer")
    pick = os.environ.get("DM2_DTYPES")  # e.g. "bf16" (debug)
    if pick:
        return [{"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[p] for p in pick.split(",")]
    return [plan] if plan == ttnn.bfloat16 else [plan, ttnn.bfloat16]


def _debug_stages(harness, chain, fused, label):
    """The 1-row stages: normalized row and the down partial, chain vs fused, per device (DM2_DEBUG=1)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read

    gen = torch.Generator().manual_seed(1)
    x = harness.upload_sharded((torch.randn((1, BRANCHES, 1, HIDDEN_SIZE), generator=gen)).to(torch.bfloat16))
    norm_c = chain._normalize(x)
    partial_c = ttnn.linear(
        norm_c,
        chain.weights.down,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        program_config=chain.down_program_config,
        dtype=ttnn.float32,
        compute_kernel_config=chain.weight_compute_config,
    )
    st = gr_read.stats(x)
    gst = ttnn.all_gather(st, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    norm_f, partial_f = gr_read.normalize_down(
        x, gst, fused.weights.norm_scale_rows, fused.weights.gr_down, down_spill=gr_read.FLAT_TILES
    )
    partial_c_dram = ttnn.to_memory_config(partial_c, ttnn.DRAM_MEMORY_CONFIG)
    reduced_c = FM._tp.all_reduce(
        partial_c_dram, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=chain.collective_topology
    )
    host_partials = [ttnn.to_torch(t)[0, 0, 0, :].float() for t in ttnn.get_device_tensors(partial_f)]
    host_sum = host_partials[0] + host_partials[1]
    for d in range(len(ttnn.get_device_tensors(x))):
        rc = ttnn.to_torch(ttnn.get_device_tensors(reduced_c)[d]).reshape(-1)[: FM.RESIDUAL_RANK].float()
        print(
            f"{label} dev {d}: chain all_reduce vs host fp32 sum: {int((rc != host_sum[: FM.RESIDUAL_RANK]).sum())} differ, "
            f"max {float((rc - host_sum[: FM.RESIDUAL_RANK]).abs().max()):.3e}"
        )
    want, got = chain(x), fused(x)
    for d in range(len(ttnn.get_device_tensors(x))):
        w = ttnn.to_torch(ttnn.get_device_tensors(want)[d]).reshape(-1).float()
        g = ttnn.to_torch(ttnn.get_device_tensors(got)[d]).reshape(-1).float()
        bad = (w != g).nonzero().flatten()
        print(
            f"{label} dev {d}: output differ at {bad.tolist()[:40]} ... n={bad.numel()}; want {w[bad[:6]].tolist()} got {g[bad[:6]].tolist()}"
        )
    for d in range(len(ttnn.get_device_tensors(x))):
        nc = ttnn.to_torch(ttnn.get_device_tensors(norm_c)[d]).reshape(-1)[: FM.FLAT_LOCAL_WIDTH]
        nf = ttnn.to_torch(ttnn.get_device_tensors(norm_f)[d])[0, 0, 0, :]
        pc = ttnn.to_torch(ttnn.get_device_tensors(partial_c)[d]).reshape(-1)[: FM.RESIDUAL_RANK]
        pf = ttnn.to_torch(ttnn.get_device_tensors(partial_f)[d])[0, 0, 0, :]
        print(
            f"{label} dev {d}: normalized diff {int((_bits(nc) != _bits(nf)).sum())}/{nc.numel()} "
            f"max {float((nc.float() - nf.float()).abs().max()):.3e}; partial diff "
            f"{int((pc.float() != pf[: FM.RESIDUAL_RANK].float()).sum())}/{pc.numel()} "
            f"max {float((pc.float() - pf[: FM.RESIDUAL_RANK].float()).abs().max()):.3e} "
            f"pad max {float(pf[FM.RESIDUAL_RANK:].float().abs().max()):.3e}"
        )


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("weights_kind", ["checkpoint", "synthetic"])
@pytest.mark.parametrize("namespace", ["backbone", "mtp"])
def test_final_mixer_fused_bitwise(tp_harness, tmp_path, monkeypatch, namespace, weights_kind):
    harness = tp_harness
    total = 0
    for i, dtype in enumerate(_dtypes()):
        seed = 8200 + 10 * i + (0 if namespace == "backbone" else 5)
        chain, fused = _pair(
            harness,
            namespace,
            dtype,
            tmp_path / f"{namespace}-{weights_kind}-{i}",
            synthetic_seed=seed if weights_kind == "synthetic" else None,
            monkeypatch=monkeypatch,
        )
        if os.environ.get("DM2_DEBUG") == "1":
            _debug_stages(harness, chain, fused, f"{namespace} {weights_kind} {dtype}")
        total += _check(harness, chain, fused, seed + 1, f"{namespace} {weights_kind} {dtype}")
        chain.weights.deallocate()
        fused.weights.deallocate()
    print(f"\n{namespace} {weights_kind}: {total} bitwise comparisons")



@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_normalize_down_relay_bitwise(tp_harness, tmp_path, monkeypatch):
    """normalize_down's relayed down matmul (``relay``: the K quarters on four rectangles, the fp32 partial reloaded
    exactly from one to the next) against the one-rectangle program without spill: the normalized row and the fp32
    partial, every word of every row, on every device; the production dense dtype and BF16, random weights, 1 / 5 /
    32 rows."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read

    harness = tp_harness
    if not gr_read.relay_supported(harness.mesh_device):
        pytest.skip("normalize_down's relay is not supported on this mesh / TP")
    checked = 0
    for i, dtype in enumerate(_dtypes()):
        _, fused = _pair(
            harness, "backbone", dtype, tmp_path / f"relay-{i}", synthetic_seed=8300 + i, monkeypatch=monkeypatch
        )
        gen = torch.Generator().manual_seed(8310 + i)
        for rows in (1, 5, 32):
            x = harness.upload_sharded(
                (torch.randn((1, BRANCHES, rows, HIDDEN_SIZE), generator=gen) * 2.0).to(torch.bfloat16)
            )
            stats = gr_read.stats(x)
            gathered = ttnn.all_gather(stats, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            outs = [
                gr_read.normalize_down(
                    x,
                    gathered,
                    fused.weights.norm_scale_rows,
                    fused.weights.gr_down,
                    down_spill=gr_read.FLAT_TILES,
                    relay=relay,
                )
                for relay in (False, True)
            ]
            (want_n, want_p), (got_n, got_p) = outs
            for d, (wn, gn, wp, gp) in enumerate(
                zip(*(ttnn.get_device_tensors(t) for t in (want_n, got_n, want_p, got_p)))
            ):
                a, b = ttnn.to_torch(wn)[..., :rows, :], ttnn.to_torch(gn)[..., :rows, :]
                assert torch.equal(_bits(a), _bits(b)), f"{dtype} rows {rows} device {d}: normalized row differs"
                a, b = ttnn.to_torch(wp)[..., :rows, :], ttnn.to_torch(gp)[..., :rows, :]
                assert torch.equal(
                    a.float().contiguous().view(torch.int32), b.float().contiguous().view(torch.int32)
                ), f"{dtype} rows {rows} device {d}: fp32 partial differs, max {float((a - b).abs().max()):.3e}"
                checked += 1
            for t in (x, stats, gathered, want_n, want_p, got_n, got_p):
                ttnn.deallocate(t)
        fused.weights.deallocate()
    print(f"\nnormalize_down relay: {checked} bitwise device comparisons")
