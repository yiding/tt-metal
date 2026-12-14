# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D19: the MTP input mixer's fast forms (``mtp.MIXER_FAST``, default on) against the chain (False): the 1-row
``__call__`` and the rows form at 32 and 128 rows, bitwise on every device, with the production dense dtype of the fc
weights (``default_dense_weight_plan``) and bf16. ``D19_TIMING=1`` prints traced times.

D37 item 1a: the fast form with the DRAM-sharded fc (``mtp_mixer_ds``, default on at TP2 on a two-reader mesh) against
the D19 fast form (``QWEN38_FUSED_OFF=mtp_mixer_ds``) and the chain, the same inputs.

D45: the fused mixer programs (``mtp_mixer``, default on at TP2; fused/mtp_mixer) against the chain in the 1-row form and
the 32-row form (every row of the tile; the 128-row form keeps the op sequence).

MT1: P2's packed rows form (``mtp_mixer_packed``, default on with ``mtp_mixer``): the 1-row form (R = 1) and the 32-row
form with ``live_rows`` R <= 8 against the chain on the live rows, the padding rows exact zeros; R = 10 keeps the
unpacked P2 (every row); ``QWEN38_FUSED_OFF=mtp_mixer_packed`` gives the unpacked P2 at every R.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=... pytest tests/test_mtp_input_fast_device.py
"""

import os
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, assert_tensors_equal
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as M
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or not os.environ.get("QWEN38_CHECKPOINT"),
    reason="requires a held mesh and QWEN38_CHECKPOINT",
)


def _weights(mesh, projection_dtype):
    ckpt = Qwen38Checkpoint(os.environ["QWEN38_CHECKPOINT"])
    prepared = M._prepare_host_weights({name: ckpt.tensor(name) for name in M.MTP_INPUT_TENSOR_SPECS})
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3))

    def up(value, dtype):
        return ttnn.from_torch(value.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)

    return M.Qwen38TTNNMTPInputWeights(
        embedding_norm_scale=up(prepared["embedding_norm_scale"], ttnn.float32),
        hidden_norm_scale=up(prepared["hidden_norm_scale"], ttnn.float32),
        fc_embedding=up(prepared["fc_embedding"], projection_dtype),
        fc_hidden=up(prepared["fc_hidden"], projection_dtype),
        epsilon=M.RMS_NORM_EPS,
        cache_directory=None,
        projection_dtype=projection_dtype,
    )


def _mixers(mesh, monkeypatch, projection_dtype):
    contract = Qwen38MeshContract(tuple(int(i) for i in mesh.get_device_ids()))
    weights = _weights(mesh, projection_dtype)
    monkeypatch.setattr(M, "MIXER_FAST", False)
    chain = M.Qwen38TTNNMTPInput(mesh, contract, weights)
    monkeypatch.setattr(M, "MIXER_FAST", True)
    monkeypatch.setenv("QWEN38_FUSED_OFF", "mtp_mixer_ds,mtp_mixer")
    fast = M.Qwen38TTNNMTPInput(mesh, contract, weights)
    monkeypatch.setenv("QWEN38_FUSED_OFF", "mtp_mixer")
    ds = M.Qwen38TTNNMTPInput(mesh, contract, weights)
    monkeypatch.delenv("QWEN38_FUSED_OFF")
    fused = None
    if M.TP_SIZE == 2:
        fused = M.Qwen38TTNNMTPInput(mesh, contract, weights)  # D45: default on at TP2
        assert fused._fused_gamma is not None and fused._fused_split == 1
        assert fused._fused_gamma_packed is not None  # MT1: default on with mtp_mixer
    assert not chain.fast and fast.fast and fast._ds is None and fast._fused_gamma is None and ds._fused_gamma is None
    return chain, fast, ds, fused


def _up(mesh, host):
    return ttnn.from_torch(host.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)))


def _equal(got, want, label):
    for d, (g, w) in enumerate(zip(ttnn.get_device_tensors(got), ttnn.get_device_tensors(want))):
        assert_tensors_equal(ttnn.to_torch(g), ttnn.to_torch(w), f"{label} device {d}")


def _check_live_rows(fused, emb, hid, want):
    """MT1: the rows form with ``live_rows``: rows [0, R) bitwise the chain; R <= 8 (packed P2) zero padding rows."""

    for live in (1, 5, 8, 10):
        got = fused.rows(emb, hid, live_rows=live)
        for d, (g, w) in enumerate(zip(ttnn.get_device_tensors(got), ttnn.get_device_tensors(want))):
            g, w = ttnn.to_torch(g), ttnn.to_torch(w)
            assert_tensors_equal(g[..., :live, :], w[..., :live, :], f"MT1 live rows {live} device {d}")
            if live <= 8:
                assert not g[..., live:, :].any(), f"MT1 packed padding rows nonzero (live {live} device {d})"
            else:
                assert_tensors_equal(g, w, f"MT1 unpacked rows (live {live}) device {d}")
        ttnn.deallocate(got)


def _traced_us(mesh, fn, reps=8):
    fn()
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(reps):
        ttnn.deallocate(fn())
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t) * 1e6 / reps)
    ttnn.release_trace(mesh, tid)
    return sorted(ts)[len(ts) // 2]


def _dtypes():
    production = default_dense_weight_plan().dtype("mtp")
    return [production] + ([ttnn.bfloat16] if production != ttnn.bfloat16 else [])


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32_000_000}], indirect=True)
@pytest.mark.parametrize("dtype_index", [0, 1])
def test_mtp_input_fast_bitwise(mesh_device, monkeypatch, dtype_index):
    dtypes = _dtypes()
    if dtype_index >= len(dtypes):
        pytest.skip("the production dense dtype is bf16")
    mesh = mesh_device
    chain, fast, ds, fused = _mixers(mesh, monkeypatch, dtypes[dtype_index])
    print(f"\nD37 mixer DS form built: {ds._ds is not None}")
    gen = torch.Generator().manual_seed(1910 + dtype_index)
    for trial, scale in enumerate((0.02, 1.0, 9.0)):
        emb = _up(mesh, torch.randn(1, 1, 1, M.HIDDEN_SIZE, generator=gen) * 0.05)
        hid = _up(mesh, torch.randn(1, 4, 1, M.HIDDEN_SIZE, generator=gen) * scale)
        want = chain(emb, hid)
        _equal(fast(emb, hid), want, f"1-row trial {trial}")
        _equal(ds(emb, hid), want, f"D37 DS 1-row trial {trial}")
        if fused is not None:
            _equal(fused(emb, hid), want, f"D45 fused 1-row trial {trial}")
    for rows in (32, 128):
        emb = _up(mesh, torch.randn(1, 1, rows, M.HIDDEN_SIZE, generator=gen) * 0.05)
        hid = _up(mesh, torch.randn(1, 4, rows, M.HIDDEN_SIZE, generator=gen) * 2.0)
        want = chain.rows(emb, hid)
        _equal(fast.rows(emb, hid), want, f"rows {rows}")
        _equal(ds.rows(emb, hid), want, f"D37 DS rows {rows}")
        if fused is not None:
            _equal(fused.rows(emb, hid), want, f"D45 fused rows {rows}")
            if rows == 32:
                _check_live_rows(fused, emb, hid, want)
    if os.environ.get("D19_TIMING") == "1":
        emb = _up(mesh, torch.randn(1, 1, 1, M.HIDDEN_SIZE, generator=gen) * 0.05)
        hid = _up(mesh, torch.randn(1, 4, 1, M.HIDDEN_SIZE, generator=gen))
        embr = _up(mesh, torch.randn(1, 1, 32, M.HIDDEN_SIZE, generator=gen) * 0.05)
        hidr = _up(mesh, torch.randn(1, 4, 32, M.HIDDEN_SIZE, generator=gen))
        load = open("/proc/loadavg").read().split()[:3]
        timed = [("chain", chain), ("fast", fast), ("ds", ds)]
        if fused is not None:
            monkeypatch.setenv("QWEN38_FUSED", "mtp_mixer_fast")
            fused_fast = M.Qwen38TTNNMTPInput(mesh, fused.mesh_contract, fused.weights)
            monkeypatch.delenv("QWEN38_FUSED")
            assert fused_fast._fused_split > 1
            timed += [("fused", fused), ("fused_fast", fused_fast)]
        for name, mixer in timed:
            one = _traced_us(mesh, lambda: mixer(emb, hid))
            r32 = _traced_us(mesh, lambda: mixer.rows(embr, hidr))
            print(f"\nD19MIX {dtypes[dtype_index]} {name}: 1-row {one:.1f} us, rows32 {r32:.1f} us, load {load}")
