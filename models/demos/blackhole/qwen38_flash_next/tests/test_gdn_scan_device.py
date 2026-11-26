# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_scan`` (T4b, P6: the fused chunk scan ported into the model dir, post_cast fused) against the core op's
``chunk_gdn_fused`` + ``gdn_post_rows.post_cast``, bitwise.

Synthetic chunk inputs at the device's head count (TP2: 24 value heads): l2-normalized q (scaled) / k head-major,
flat v, token-major log decays and betas, a random fp32 initial state. Both arms from the same tensors; the core op as
``gdn_slab_rows.chunk`` runs it (final state in place). Compared: o (bf16, after the cast), the final state. Also the
port with ``o_bf16=False`` against the core op's fp32 o (the plain port). The bitwise arms pin ``split=False`` (the core op's ``(dl*I) @ S`` decay); ``test_gdn_scan_split_accuracy`` holds the
default split decay (W48) to an fp64 serial recurrence over a deep run. ``QWEN38_GDN_SCAN_TIMING=1`` logs the
time of 10 back-to-back launches of each arm (device-bound), twice, alternating.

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


def _port(mesh, x, rows, o_bf16, nv=0, split=False):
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
        x["q_c"], x["k_c"], v, x["g"], x["beta"], *x["constants"], s0, o, s0, scale=slab.QK_SCALE, o_bf16=o_bf16, nv=nv,
        split=split,
    )
    return o, state


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [2048, 8192, 16384])
def test_gdn_scan_bitwise(mesh_device, rows, record_property):
    if TP_SIZE != 2 and TP_SIZE != 1:
        pytest.skip("gdn_scan serves TP1 / TP2 head counts")
    mesh = mesh_device
    x = _inputs(mesh, rows, 7300 + rows)
    o32, o16, final = _core(mesh, x, rows)
    ref = (_download(o32).reshape(HEADS, rows, DIM), _download(o16).reshape(HEADS, rows, DIM), _download(final))

    port32, state32 = _port(mesh, x, rows, o_bf16=False)
    port16, state16 = _port(mesh, x, rows, o_bf16=True)
    pinned = {nv: _port(mesh, x, rows, o_bf16=True, nv=nv) for nv in (1, 2)}
    got32 = (_download(port32).reshape(HEADS, rows, DIM), _download(state32))
    got16 = (_download(port16).reshape(HEADS, rows, DIM), _download(state16))
    checks = {
        "fp32 o (plain port)": (got32[0], ref[0]),
        "final state (plain port)": (got32[1], ref[2]),
        "bf16 o (cast fused)": (got16[0], ref[1]),
        "final state (cast fused)": (got16[1], ref[2]),
    }
    for nv, (o_nv, s_nv) in pinned.items():
        checks[f"bf16 o (nv {nv})"] = (_download(o_nv).reshape(HEADS, rows, DIM), ref[1])
        checks[f"final state (nv {nv})"] = (_download(s_nv), ref[2])
    ok = True
    for label, (a, b) in checks.items():
        same = a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))
        diff = (a.float() - b.float()).abs().max().item() if a.shape == b.shape else float("nan")
        logger.info(f"TP{TP_SIZE} gdn_scan rows {rows}: {label} bitwise {same} (max |d| {diff:.3e})")
        record_property(label.replace(" ", "_"), same)
        ok = ok and same
    assert ok

    if os.environ.get("QWEN38_GDN_SCAN_TIMING") == "1":
        # device-bound: LAUNCHES back-to-back launches on preallocated tensors, one sync at the end (host enqueue of
        # either arm is well under its device time)
        launches = 10
        state = _upload(mesh, x["s0"], ttnn.float32)
        chunks = rows // TILE
        o16 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([HEADS, rows, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        o_c = ttnn.allocate_tensor_on_device(
            ttnn.Shape([HEADS, chunks, TILE, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        s0 = ttnn.reshape(state, (HEADS, DIM, DIM))
        v = ttnn.reshape(x["v"], (1, rows, HEADS * DIM))

        def core():
            output, _final = slab.chunk(
                x["q_c"], x["k_c"], x["v"], x["g"], x["beta"], state, x["constants"], rows_total=rows,
                final_in_place=True,
            )
            post.post_cast(output, o16)
            ttnn.deallocate(output)

        def port(nv=0, nbuf=0, split=False):
            return lambda: gdn_scan.run(
                x["q_c"], x["k_c"], v, x["g"], x["beta"], *x["constants"], s0, o_c, s0, scale=slab.QK_SCALE, nv=nv,
                nbuf=nbuf, split=split,
            )

        arms = [("core+post_cast", core), ("gdn_scan", port()), ("gdn_scan split decay", port(split=True))]
        arms += [(f"gdn_scan nv {nv} nbuf {nbuf}", port(nv, nbuf)) for nv in (1, 2) for nbuf in (2, 3, 4)]
        for name, arm in arms + arms[:2]:
            try:
                arm()
            except Exception as error:  # a pinned geometry that does not fit (L1 / grid)
                logger.info(f"TP{TP_SIZE} gdn_scan rows {rows} {name}: does not run ({error})")
                continue
            ttnn.synchronize_device(mesh)
            started = time.perf_counter()
            for _ in range(launches):
                arm()
            enqueued = time.perf_counter() - started
            ttnn.synchronize_device(mesh)
            total = time.perf_counter() - started
            per = 1e3 * total / launches / (rows / 2048)
            logger.info(
                f"TP{TP_SIZE} gdn_scan rows {rows} {name}: {per:.3f} ms per 2048 rows back-to-back "
                f"({1e3 * total / launches:.3f} ms per launch; host enqueue {1e3 * enqueued / launches:.3f} ms)"
            )
            record_property(f"{name}_ms_per_2048", per)


def _serial_fp64(q, k, v, g, beta, s0):
    """The exact serial recurrence (reference.gated_delta_recurrent's update) in fp64: q [H, T, D] (already scaled),
    k [H, T, D], v [H, T, D], g / beta [H, T], s0 [H, D, D]. Returns (o [H, T, D], final state)."""

    q, k, v, g, beta, S = (t.double() for t in (q, k, v, g, beta, s0))
    out = torch.empty_like(v)
    decay = g.exp()
    for t in range(q.shape[1]):
        S.mul_(decay[:, t, None, None])
        delta = (v[:, t] - torch.einsum("hk,hkv->hv", k[:, t], S)) * beta[:, t, None]
        S.add_(k[:, t, :, None] * delta[:, None, :])
        out[:, t] = torch.einsum("hk,hkv->hv", q[:, t], S)
    return out, S


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
def test_gdn_scan_split_accuracy(mesh_device, record_property):
    """W48: the split decay (default) against an fp64 serial recurrence over 4 x 8192 rows (the span size, the state
    carried between launches in place), with slowly decaying heads (per-row decay 1 - 1e-5 .. 1 - 1e-2: long memory,
    where the matmul decay's 10-bit operand truncation compounds). The split's relative error of o (the last 256 rows)
    and the final state must stay under 0.006 and at least 2x below the matmul decay's.  The split leaves a flat floor
    (~0.003-0.004 here: the other scan / prep matmul operands still go through the FPU's 10-bit truncation, which does
    not compound), so on these synthetic inputs the gap is ~3x (first run 2026-11-26: split o 0.00374 state 0.00306,
    matmul o 0.01068 state 0.01006); on the oracle's layer-4 inputs at 32k it is ~50x (0.0016 vs 0.0925)."""

    if TP_SIZE != 2 and TP_SIZE != 1:
        pytest.skip("gdn_scan serves TP1 / TP2 head counts")
    mesh = mesh_device
    rows, launches = 8192, 4
    gen = torch.Generator().manual_seed(4848)
    total = rows * launches
    q = torch.randn(HEADS, total, DIM, generator=gen)
    k = torch.randn(HEADS, total, DIM, generator=gen)
    q = (q / q.norm(dim=-1, keepdim=True)).bfloat16().float()
    q = (q * slab.QK_SCALE).bfloat16().float()
    k = (k / k.norm(dim=-1, keepdim=True)).bfloat16().float()
    v = torch.randn(HEADS, total, DIM, generator=gen).bfloat16().float()
    rate = torch.logspace(-5, -2, HEADS)[:, None] * torch.exp(0.5 * torch.randn(HEADS, total, generator=gen))
    g = -rate
    beta = torch.sigmoid(torch.randn(HEADS, total, generator=gen) - 1.0)
    ref_o, ref_s = _serial_fp64(q, k, v, g, beta, torch.zeros(HEADS, DIM, DIM))
    tiles = chunk_constant_tiles()
    constants = tuple(_upload(mesh, tiles[n], ttnn.float32) for n in ("eye", "tril", "ones", "masks"))
    chunks = rows // TILE
    errors = {}
    for split in (True, False):
        state = _upload(mesh, torch.zeros(HEADS, DIM, DIM), ttnn.float32)
        for launch in range(launches):
            span = slice(launch * rows, (launch + 1) * rows)
            q_c = _upload(mesh, q[:, span].reshape(HEADS, chunks, TILE, DIM), ttnn.bfloat16)
            k_c = _upload(mesh, k[:, span].reshape(HEADS, chunks, TILE, DIM), ttnn.bfloat16)
            v_flat = _upload(mesh, v[:, span].permute(1, 0, 2).reshape(1, rows, HEADS * DIM), ttnn.bfloat16)
            g_t = _upload(mesh, g[:, span].T.reshape(1, rows, HEADS).contiguous(), ttnn.float32)
            beta_t = _upload(mesh, beta[:, span].T.reshape(1, rows, HEADS).contiguous(), ttnn.float32)
            o = ttnn.allocate_tensor_on_device(
                ttnn.Shape([HEADS, chunks, TILE, DIM]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            gdn_scan.run(
                q_c, k_c, v_flat, g_t, beta_t, *constants, state, o, state, scale=slab.QK_SCALE, o_bf16=False,
                split=split,
            )
        got_o = _download(o).reshape(HEADS, rows, DIM)[:, -256:]
        got_s = _download(state)
        rel = lambda a, b: float((a.double() - b).norm() / b.norm())  # noqa: E731
        errors[split] = (rel(got_o, ref_o[:, -256:]), rel(got_s, ref_s))
        label = "split" if split else "matmul"
        logger.info(f"TP{TP_SIZE} gdn_scan {label} decay over {total} rows: o rel {errors[split][0]:.5f} "
                    f"state rel {errors[split][1]:.5f}")
        record_property(f"{label}_o_rel", errors[split][0])
        record_property(f"{label}_state_rel", errors[split][1])
    assert max(errors[True]) < 0.006
    assert errors[True][0] * 2 < errors[False][0] and errors[True][1] * 2 < errors[False][1]
