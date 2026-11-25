# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_scan`` (T4b, P6: the fused chunk scan ported into the model dir, post_cast fused) against the core op's
``chunk_gdn_fused`` + ``gdn_post_rows.post_cast``, bitwise.

Synthetic chunk inputs at the device's head count (TP2: 24 value heads): l2-normalized q (scaled) / k head-major,
flat v, token-major log decays and betas, a random fp32 initial state. Both arms from the same tensors; the core op as
``gdn_slab_rows.chunk`` runs it (final state in place). Compared: o (bf16, after the cast), the final state. Also the
port with ``o_bf16=False`` against the core op's fp32 o (the plain port). ``QWEN38_GDN_SCAN_TIMING=1`` logs the
synchronized wall time of both arms (mean of 5 after a warm one).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_scan_device.py
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_tp import GDN_DEVICE_PARAMS, pytestmark  # noqa: F401
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_post_rows as post
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_scan
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_slab_rows as slab
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import chunk_constant_tiles

HEADS, DIM, TILE = slab.HEADS, slab.HEAD_DIM, 32


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32)


def _upload(mesh, host, dtype):
    return ttnn.from_torch(
        host.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _download(tensor):
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


def _inputs(mesh, rows: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    chunks = rows // TILE
    q = torch.randn(HEADS, rows, DIM, generator=gen)
    k = torch.randn(HEADS, rows, DIM, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True) * slab.QK_SCALE
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn(1, 1, rows, HEADS * DIM, generator=gen)
    g = -torch.nn.functional.softplus(torch.randn(1, rows, HEADS, generator=gen) * 2.0)
    beta = torch.sigmoid(torch.randn(1, rows, HEADS, generator=gen))
    s0 = torch.randn(1, HEADS, DIM, DIM, generator=gen) * 0.05
    tiles = chunk_constant_tiles()
    return dict(
        q_c=_upload(mesh, q.reshape(HEADS, chunks, TILE, DIM), ttnn.bfloat16),
        k_c=_upload(mesh, k.reshape(HEADS, chunks, TILE, DIM), ttnn.bfloat16),
        v=_upload(mesh, v, ttnn.bfloat16),
        g=_upload(mesh, g, ttnn.float32),
        beta=_upload(mesh, beta, ttnn.float32),
        s0=s0,
        constants=tuple(_upload(mesh, tiles[n], ttnn.float32) for n in ("eye", "tril", "ones", "masks")),
    )


def _core(mesh, x, rows):
    """The core op as the span body runs it (final state in place over a copy of s0) + post_cast."""

    state = _upload(mesh, x["s0"], ttnn.float32)
    output, final = slab.chunk(
        x["q_c"], x["k_c"], x["v"], x["g"], x["beta"], state, x["constants"], rows_total=rows, final_in_place=True
    )
    o16 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([HEADS, rows, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    post.post_cast(output, o16)
    return output, o16, final


def _port(mesh, x, rows, o_bf16):
    state = _upload(mesh, x["s0"], ttnn.float32)
    chunks = rows // TILE
    o = ttnn.allocate_tensor_on_device(
        ttnn.Shape([HEADS, chunks, TILE, DIM]),
        ttnn.bfloat16 if o_bf16 else ttnn.float32,
        ttnn.TILE_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    s0 = ttnn.reshape(state, (HEADS, DIM, DIM))
    v = ttnn.reshape(x["v"], (1, rows, HEADS * DIM))
    gdn_scan.run(
        x["q_c"], x["k_c"], v, x["g"], x["beta"], *x["constants"], s0, o, s0, scale=slab.QK_SCALE, o_bf16=o_bf16
    )
    return o, state


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [2048, 8192])
def test_gdn_scan_bitwise(mesh_device, rows, record_property):
    if TP_SIZE != 2 and TP_SIZE != 1:
        pytest.skip("gdn_scan serves TP1 / TP2 head counts")
    mesh = mesh_device
    x = _inputs(mesh, rows, 7300 + rows)
    o32, o16, final = _core(mesh, x, rows)
    ref = (_download(o32).reshape(HEADS, rows, DIM), _download(o16).reshape(HEADS, rows, DIM), _download(final))

    port32, state32 = _port(mesh, x, rows, o_bf16=False)
    port16, state16 = _port(mesh, x, rows, o_bf16=True)
    got32 = (_download(port32).reshape(HEADS, rows, DIM), _download(state32))
    got16 = (_download(port16).reshape(HEADS, rows, DIM), _download(state16))
    checks = {
        "fp32 o (plain port)": (got32[0], ref[0]),
        "final state (plain port)": (got32[1], ref[2]),
        "bf16 o (cast fused)": (got16[0], ref[1]),
        "final state (cast fused)": (got16[1], ref[2]),
    }
    ok = True
    for label, (a, b) in checks.items():
        same = a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))
        diff = (a.float() - b.float()).abs().max().item() if a.shape == b.shape else float("nan")
        logger.info(f"TP{TP_SIZE} gdn_scan rows {rows}: {label} bitwise {same} (max |d| {diff:.3e})")
        record_property(label.replace(" ", "_"), same)
        ok = ok and same
    assert ok

    if os.environ.get("QWEN38_GDN_SCAN_TIMING") == "1":
        for name, arm in (("core+post_cast", lambda: _core(mesh, x, rows)), ("gdn_scan", lambda: _port(mesh, x, rows, True))):
            times, host = [], []
            for _ in range(6):
                ttnn.synchronize_device(mesh)
                started = time.perf_counter()
                result = arm()
                host.append(time.perf_counter() - started)
                ttnn.synchronize_device(mesh)
                times.append(time.perf_counter() - started)
                for tensor in result:
                    if tensor.is_allocated():
                        ttnn.deallocate(tensor)
            per = 1e3 * sum(times[1:]) / 5 / (rows / 2048)
            logger.info(
                f"TP{TP_SIZE} gdn_scan rows {rows} {name}: {per:.3f} ms per 2048 rows "
                f"(host enqueue {1e3 * sum(host[1:]) / 5:.3f} ms per call)"
            )
            record_property(f"{name}_ms_per_2048", per)
