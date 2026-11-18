# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""GDN row SFPU calls versus their composed TTNN operations, including trace/address reuse.

``gdn_pre_rows`` / ``gdn_post_rows`` (the verify-rows wrap's two programs) against the chain op for op, bitwise, at the
process's width (``QWEN38_TP`` = 4, 2 or 1: the programs compiled for 12 / 24 / 48 value heads); TP1 opens one device
without fabric. Every device holds the same inputs (the programs are per-device).

The one exception is the log decay ``g``: the programs keep the model's own softplus (``kernels/source_softplus.h``,
the source model's polynomial), while tt-metal's ``ttnn.softplus`` has since been rewritten (a new fp32 polynomial in
``ckernel_sfpu_softplus.h``), so the chain's ``g`` now differs by ~3e-5 relative at every width, TP4 included (the
pre-change TP4 program gives the same values). ``g`` is held to ``G_RELATIVE``; every other output stays bitwise.

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_rows_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import upload as upload_to_mesh
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_post_rows as post
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_pre_rows as pre

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held 1 x QWEN38_TP mesh"
)
# The chain's softplus drifted from the programs' (see the module docstring): relative to the largest |g|.
G_RELATIVE = 1e-4
ROWS_DEVICE_PARAMS = {
    **DEVICE_PARAMS,
    **({"fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None} if TP_SIZE == 1 else {}),
    "trace_region_size": 2_000_000,
}


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [ROWS_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows,valid", [(32, 32), (32, 5), (128, 128)])
def test_gdn_rows_sfpu_and_reuse(mesh_device, rows, valid):
    cached = None
    for seed in (711, 712):
        rng = torch.Generator().manual_seed(seed)
        owned = []

        def upload(value, dtype=ttnn.bfloat16):
            tensor = upload_to_mesh(mesh_device, value, dtype)  # replicated (plain on one device)
            owned.append(tensor)
            return tensor

        def random(shape, scale=0.2):
            return torch.randn(shape, generator=rng) * scale

        try:
            projected = upload(random((1, 1, rows, pre.PROJECTION_WIDTH)))
            history = upload(random((1, 1, 32, pre.QKV_WIDTH)))
            taps = tuple(upload(random((1, 1, 1, pre.QKV_WIDTH))) for _ in range(4))
            dt = upload(random((1, 1, 1, pre.HEADS)), ttnn.float32)
            neg_a = upload(-torch.exp(random((1, 1, 1, pre.HEADS))), ttnn.float32)
            constants = pre.upload_constants(mesh_device, dt, neg_a)
            outputs = pre.allocate_outputs(mesh_device, rows)
            owned.extend((*constants, *outputs))
            reference = pre.chain_on_device(mesh_device, projected, history, taps, dt, neg_a, rows=valid)
            owned.extend(reference)
            o = upload(random((post.HEADS, rows, post.HEAD_DIM)), ttnn.float32)
            z = upload(random((1, 1, rows, post.VALUE_WIDTH)))
            norm = upload(torch.ones((1, 1, 1, post.HEAD_DIM)) + random((1, 1, 1, post.HEAD_DIM)))
            post_reference = post.chain_on_device(mesh_device, o, z, norm, projected)
            scalars = post.scalar_tensor(mesh_device)
            post_outputs = post.allocate_outputs(mesh_device, rows // 32)
            owned.extend((*post_reference, scalars, *post_outputs.values()))

            def execute():
                pre.run(projected, history, taps, *constants, *outputs, rows=valid)
                post.post_cast(o, post_outputs["o16"])
                post.post_norm(
                    post_outputs["o16"],
                    post_reference[2],
                    norm,
                    scalars,
                    projected,
                    post_outputs["gated"],
                    post_outputs["history_next"],
                    rows=valid,
                )

            def compare():
                for label, actual, expected in zip(("q", "k", "v", "beta", "g", "sig"), outputs, reference):
                    got, want = download_replica(actual), download_replica(expected)
                    if label == "g":
                        error = float((got.float() - want.float()).abs().max() / want.float().abs().max())
                        assert error <= G_RELATIVE, f"g, rows={rows}, valid={valid}, seed={seed}: relative {error:.2e}"
                        continue
                    assert torch.equal(got, want), f"{label}, rows={rows}, valid={valid}, seed={seed}"
                for label, expected in zip(("gated", "history_next"), post_reference[:2]):
                    want = download_replica(expected)
                    if label == "gated" and valid < rows:
                        want = want.clone()
                        want[..., valid:, :] = 0.0  # the chain's row mask: x * 0.0 = +0
                    assert torch.equal(
                        download_replica(post_outputs[label]), want
                    ), f"{label}, rows={rows}, valid={valid}, seed={seed}"

            execute()
            compare()
            count = mesh_device.num_program_cache_entries()
            if cached is not None:
                assert count == cached
            cached = count
            trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            try:
                execute()
            finally:
                ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
            try:
                for _ in range(3):
                    ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
                    compare()
                assert mesh_device.num_program_cache_entries() == cached
            finally:
                ttnn.release_trace(mesh_device, trace)
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
