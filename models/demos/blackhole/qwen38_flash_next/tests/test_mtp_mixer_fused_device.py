# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D45: the fused MTP input mixer's programs (``ttnn/fused/mtp_mixer``) stage by stage against the chain's ops, bitwise
on every device, TP2 (simulator x2 or the p150s).  The whole mixer against the chain is in
``test_mtp_input_fast_device.py``.

    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest tests/test_mtp_mixer_fused_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, assert_tensors_equal
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_mixer as MX

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or TP_SIZE != 2,
    reason="requires a held TP2 mesh (simulator x2 or the p150s)",
)

HIDDEN = MX.HIDDEN


def _up(mesh, host, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        host.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )


def _bits16(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _tile_words(page_rows: torch.Tensor) -> torch.Tensor:
    """A bf16 ``[32, 32 * n]`` row block -> its n tiles' 1024 uint16 words each, in tile (face) order."""

    n = page_rows.shape[1] // 32
    tiles = page_rows.contiguous().view(torch.int16).reshape(32, n, 32).permute(1, 0, 2)
    faces = [tiles[:, :16, :16], tiles[:, :16, 16:], tiles[:, 16:, :16], tiles[:, 16:, 16:]]
    return torch.cat([f.reshape(n, 256) for f in faces], dim=1)


def _fp32_tile(words: torch.Tensor) -> torch.Tensor:
    """2048 uint16 words (two bf16 pages holding one fp32 tile's bytes) -> the fp32 tile ``[32, 32]``."""

    w = words.to(torch.int32) & 0xFFFF
    values = (w[0::2] | (w[1::2] << 16)).to(torch.int32).view(torch.float32)
    faces = values.reshape(4, 16, 16)
    top = torch.cat([faces[0], faces[1]], dim=1)
    bottom = torch.cat([faces[2], faces[3]], dim=1)
    return torch.cat([top, bottom], dim=0)


def _compute_config(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _reference_stats(mesh, emb, hid, rows):
    """The chain's three statistics tiles per device: embedding, hidden chunks 0 and 1 (mtp.py _normalize /
    _normalize_chunked)."""

    config = _compute_config(mesh)
    dram = ttnn.DRAM_MEMORY_CONFIG
    out = [ttnn.rms_norm_pre_all_gather(emb, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=config)]
    tokens = ttnn.permute(hid, (0, 2, 1, 3), memory_config=dram) if rows > 1 else hid  # mtp.py rows(): token-major
    flat = ttnn.reshape(tokens, (1, 1, rows, 4 * MX.LOCAL_HIDDEN))
    for chunk in range(MX.CHUNKS):
        start, end = chunk * HIDDEN, (chunk + 1) * HIDDEN
        piece = ttnn.slice(flat, (0, 0, 0, start), (1, 1, rows, end), memory_config=dram)
        out.append(ttnn.rms_norm_pre_all_gather(piece, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=config))
    return out


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 32])
def test_mtp_mixer_p1(mesh_device, rows):
    """P1: the staging tensor's raw tiles are the inputs' and its statistics tiles the chain's pre-all-gather outputs."""

    mesh = mesh_device
    gen = torch.Generator().manual_seed(4501 + rows)
    emb_host = torch.randn(1, 1, rows, HIDDEN, generator=gen) * 0.05
    hid_host = torch.randn(1, 4, rows, HIDDEN, generator=gen) * 3.0
    emb, hid = _up(mesh, emb_host), _up(mesh, hid_host)
    staging = MX.p1(emb, hid)
    want = _reference_stats(mesh, emb, hid, rows)
    for d, stage in enumerate(ttnn.get_device_tensors(staging)):
        got = ttnn.to_torch(stage).reshape(32, MX.STAGE_TILES * 32)
        emb_local = ttnn.to_torch(ttnn.get_device_tensors(emb)[d]).reshape(rows, MX.LOCAL_HIDDEN)
        hid_local = ttnn.to_torch(ttnn.get_device_tensors(hid)[d]).reshape(4, rows, MX.LOCAL_HIDDEN)
        assert_tensors_equal(_bits16(got[:rows, : MX.LOCAL_HIDDEN]), _bits16(emb_local), f"embedding copy device {d}")
        for b in range(4):
            lo = (MX.RESIDUAL_STAGE + b * MX.LOCAL_TILES) * 32
            assert_tensors_equal(
                _bits16(got[:rows, lo : lo + MX.LOCAL_HIDDEN]), _bits16(hid_local[b]), f"branch {b} copy device {d}"
            )
        words = _tile_words(got)
        for s in range(MX.STATS_TILES):
            page = MX.STATS_STAGE + 2 * s
            tile = _fp32_tile(torch.cat([words[page], words[page + 1]]))
            ref = ttnn.to_torch(ttnn.get_device_tensors(want[s])[d]).reshape(rows, 32)
            assert_tensors_equal(
                tile[:rows, :1].contiguous().view(torch.int32),
                ref[:, :1].contiguous().view(torch.int32),
                f"stats {s} device {d}",
            )


def _synthetic_mixer(mesh, monkeypatch, projection_dtype, seed):
    """A D19 fast / D37 DS mixer (bitwise the chain) on random weights in the checkpoint's prepared layout."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as M
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract

    gen = torch.Generator().manual_seed(seed)
    host = {
        "embedding_norm_scale": 1.0 + 0.1 * torch.randn(1, 1, 1, HIDDEN, generator=gen),
        "hidden_norm_scale": 1.0 + 0.1 * torch.randn(1, 1, 4, HIDDEN, generator=gen),
        "fc_embedding": torch.randn(1, 1, HIDDEN, HIDDEN, generator=gen) * 0.02,
        "fc_hidden": torch.randn(1, 1, HIDDEN, HIDDEN, generator=gen) * 0.02,
    }
    weights = M.Qwen38TTNNMTPInputWeights(
        embedding_norm_scale=_up(mesh, host["embedding_norm_scale"], ttnn.float32),
        hidden_norm_scale=_up(mesh, host["hidden_norm_scale"], ttnn.float32),
        fc_embedding=_up(mesh, host["fc_embedding"], projection_dtype),
        fc_hidden=_up(mesh, host["fc_hidden"], projection_dtype),
        epsilon=M.RMS_NORM_EPS,
        cache_directory=None,
        projection_dtype=projection_dtype,
    )
    contract = Qwen38MeshContract(tuple(int(i) for i in mesh.get_device_ids()))
    monkeypatch.setattr(M, "MIXER_FAST", True)
    mixer = M.Qwen38TTNNMTPInput(mesh, contract, weights)
    return M, mixer


def _equal_shards(got, want, label, rows=None):
    for d, (g, w) in enumerate(zip(ttnn.get_device_tensors(got), ttnn.get_device_tensors(want))):
        gt, wt = ttnn.to_torch(g), ttnn.to_torch(w)
        if rows is not None:
            gt, wt = gt[..., :rows, :], wt[..., :rows, :]
        assert_tensors_equal(_bits16(gt), _bits16(wt), f"{label} device {d}")


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 32])
def test_mtp_mixer_fused(mesh_device, monkeypatch, rows):
    """P1 + all-gather + P2 against the D19 / D37 mixer (bitwise the chain): 1-row ``__call__`` / 32-row ``rows``,
    every row of the padded tile in the rows form; for the 1-row form the normalised and projected stages too."""

    mesh = mesh_device
    grid = mesh.compute_with_storage_grid_size()
    print(f"\ngrid {grid.x}x{grid.y}")
    from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan

    dtype = default_dense_weight_plan().dtype("mtp")
    M, mixer = _synthetic_mixer(mesh, monkeypatch, dtype, 4510 + rows)
    w = mixer.weights
    gamma = MX.build_gamma(w.embedding_norm_scale, w.hidden_norm_scale, M._tp.all_gather)
    fidelity = mixer.projection_compute_config.math_fidelity
    gen = torch.Generator().manual_seed(4520 + rows)
    for trial, scale in enumerate((0.02, 1.0, 9.0)):
        emb = _up(mesh, torch.randn(1, 1, rows, HIDDEN, generator=gen) * 0.05)
        hid = _up(mesh, torch.randn(1, 4, rows, HIDDEN, generator=gen) * scale)
        debug = None
        if rows == 1:
            debug = (
                MX.fp.allocate((1, 5, 32, HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh),
                MX.fp.allocate((1, 5, 32, MX.LOCAL_HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh),
            )
        got = MX.mix(emb, hid, gamma, w.fc_embedding, w.fc_hidden, fidelity=fidelity, all_gather=M._tp.all_gather, debug=debug)
        if rows == 1:
            want = mixer(emb, hid)
            if debug is not None:
                _check_stages_1row(M, mixer, emb, hid, debug, trial)
            _equal_shards(got, want, f"1-row trial {trial}", rows=1)
        else:
            want = mixer.rows(emb, hid)
            _equal_shards(got, want, f"rows trial {trial}")


def _check_stages_1row(M, mixer, emb, hid, debug, trial):
    norm_dbg, proj_dbg = debug
    w = mixer.weights
    ne = mixer._normalize(emb, w.embedding_norm_scale, label="e", local_shape=(1, 1, 1, MX.LOCAL_HIDDEN))
    full_e = M._tp.all_gather(ne, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    flat = ttnn.reshape(hid, (1, 1, 1, 4 * MX.LOCAL_HIDDEN))
    nf = mixer._normalize_chunked(flat, None, label="h")
    full_rows = M._tp.all_gather(ttnn.reshape(nf, (1, 1, 4, MX.LOCAL_HIDDEN)), dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    proj_e = ttnn.linear(full_e, w.fc_embedding, dtype=ttnn.bfloat16, compute_kernel_config=mixer.projection_compute_config)
    proj_h = ttnn.linear(full_rows, w.fc_hidden, dtype=ttnn.bfloat16, compute_kernel_config=mixer.projection_compute_config)
    for d in range(2):
        n = ttnn.to_torch(ttnn.get_device_tensors(norm_dbg)[d]).reshape(5, 32, HIDDEN)
        e_ref = ttnn.to_torch(ttnn.get_device_tensors(full_e)[d]).reshape(1, HIDDEN)
        h_ref = ttnn.to_torch(ttnn.get_device_tensors(full_rows)[d]).reshape(4, HIDDEN)
        assert_tensors_equal(_bits16(n[0, :1]), _bits16(e_ref), f"normalised embedding trial {trial} device {d}")
        for b in range(4):
            assert_tensors_equal(_bits16(n[1 + b, :1]), _bits16(h_ref[b : b + 1]), f"normalised branch {b} trial {trial} device {d}")
        p = ttnn.to_torch(ttnn.get_device_tensors(proj_dbg)[d]).reshape(5, 32, MX.LOCAL_HIDDEN)
        pe = ttnn.to_torch(ttnn.get_device_tensors(proj_e)[d]).reshape(1, MX.LOCAL_HIDDEN)
        ph = ttnn.to_torch(ttnn.get_device_tensors(proj_h)[d]).reshape(4, MX.LOCAL_HIDDEN)
        assert_tensors_equal(_bits16(p[0, :1]), _bits16(pe), f"projected embedding trial {trial} device {d}")
        for b in range(4):
            assert_tensors_equal(_bits16(p[1 + b, :1]), _bits16(ph[b : b + 1]), f"projected branch {b} trial {trial} device {d}")


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows, live", [(1, 1), (32, 1), (32, 5), (32, 8)])
def test_mtp_mixer_packed(mesh_device, monkeypatch, rows, live):
    """MT1: P2's packed rows form (the branches' rows in one tile) against the unpacked P2, the same P1 and gathered
    staging: rows [0, live) bitwise on every device, the padding rows of a 32-row tile exact zeros."""

    mesh = mesh_device
    from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan

    M, mixer = _synthetic_mixer(mesh, monkeypatch, default_dense_weight_plan().dtype("mtp"), 4550 + rows + live)
    w = mixer.weights
    gamma = MX.build_gamma(w.embedding_norm_scale, w.hidden_norm_scale, M._tp.all_gather)
    packed_gamma = MX.build_packed_gamma(gamma)
    fidelity = mixer.projection_compute_config.math_fidelity
    gen = torch.Generator().manual_seed(4560 + rows + live)
    for trial, scale in enumerate((0.02, 1.0, 9.0)):
        emb = _up(mesh, torch.randn(1, 1, rows, HIDDEN, generator=gen) * 0.05)
        hid = _up(mesh, torch.randn(1, 4, rows, HIDDEN, generator=gen) * scale)
        staging = MX.p1(emb, hid)
        gathered = M._tp.all_gather(staging, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        want = MX.p2(gathered, gamma, w.fc_embedding, w.fc_hidden, rows, fidelity=fidelity)
        got = MX.p2(
            gathered, gamma, w.fc_embedding, w.fc_hidden, rows, fidelity=fidelity, gamma_packed=packed_gamma,
            live_rows=live,
        )
        _equal_shards(got, want, f"packed live {live} trial {trial}", rows=live)
        if rows == 32:
            for d, g in enumerate(ttnn.get_device_tensors(got)):
                assert not ttnn.to_torch(g)[..., live:, :].any(), f"packed padding rows trial {trial} device {d}"
        for t in (staging, gathered, want, got):
            ttnn.deallocate(t)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 32])
@pytest.mark.parametrize("split", [2, 4])
def test_mtp_mixer_fast_mode(mesh_device, monkeypatch, rows, split):
    """The fast mode (each RMS group's statistics as ``split`` partial sums, added by the post's row reduce): close to
    the chain (the reciprocal moves by an fp32 rounding or so), with the share of differing bf16 outputs reported."""

    mesh = mesh_device
    from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan

    M, mixer = _synthetic_mixer(mesh, monkeypatch, default_dense_weight_plan().dtype("mtp"), 4530 + rows)
    w = mixer.weights
    gamma = MX.build_gamma(w.embedding_norm_scale, w.hidden_norm_scale, M._tp.all_gather)
    fidelity = mixer.projection_compute_config.math_fidelity
    gen = torch.Generator().manual_seed(4540 + rows)
    for trial, scale in enumerate((0.02, 1.0, 9.0)):
        emb = _up(mesh, torch.randn(1, 1, rows, HIDDEN, generator=gen) * 0.05)
        hid = _up(mesh, torch.randn(1, 4, rows, HIDDEN, generator=gen) * scale)
        got = MX.mix(emb, hid, gamma, w.fc_embedding, w.fc_hidden, fidelity=fidelity, all_gather=M._tp.all_gather, split=split)
        want = mixer(emb, hid) if rows == 1 else mixer.rows(emb, hid)
        for d, (g, wt) in enumerate(zip(ttnn.get_device_tensors(got), ttnn.get_device_tensors(want))):
            g, wt = ttnn.to_torch(g).float(), ttnn.to_torch(wt).float()
            differ = float((g != wt).float().mean())
            rel = float((g - wt).abs().max() / wt.abs().max())
            print(f"\nD45FAST split {split} rows {rows} trial {trial} device {d}: differ {differ:.4f} max rel {rel:.2e}")
            assert rel < 2e-2, f"fast mode drifted: {rel}"
