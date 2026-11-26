# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_pre_rows``' fused group A compute (T11, ``QWEN38_GDN_PRE=fused``) against its chain form (``chain``:
compute_qkv.cpp, itself pinned to the chain op for op by ``test_gdn_rows_device``), bitwise, on all six outputs.

Row-group sizes as the prefill runs them (2048 / 8192 / 16384 rows, a pass at a ``row_base`` inside a larger projection,
a padded last pass), random projections at two scales (unit and x8, so the conv / silu / norm see large values too) and
sparse exact zeros / negative zeros in the projection (the SiLU -0 and the 0 * x = +0 clamps).

``QWEN38_GDN_PRE_TIMING=1`` also logs the device-bound time of both forms (10 back-to-back launches, one sync).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_pre_rows_device.py
"""

import os
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import upload as upload_to_mesh
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_pre_rows as pre

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held 1 x QWEN38_TP mesh"
)
PRE_DEVICE_PARAMS = {
    **DEVICE_PARAMS,
    **({"fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None} if TP_SIZE == 1 else {}),
}
LABELS = ("q_c", "k_c", "v", "beta_c", "g_c", "sig")


def _run(mode, projected, history, taps, constants, outputs, *, rows, row_base, tile_rows, group_b_cores=None):
    previous = os.environ.get("QWEN38_GDN_PRE")
    os.environ["QWEN38_GDN_PRE"] = mode
    try:
        pre.run(projected, history, taps, *constants, *outputs, rows=rows, row_base=row_base, tile_rows=tile_rows,
                group_b_cores=group_b_cores)
    finally:
        if previous is None:
            os.environ.pop("QWEN38_GDN_PRE", None)
        else:
            os.environ["QWEN38_GDN_PRE"] = previous


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PRE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "projected_rows,tile_rows,row_base,rows,scale",
    [
        (2048, 2048, 0, 2048, 1.0),
        (8192, 8192, 0, 8192, 8.0),
        (16384, 16384, 0, 16384, 1.0),
        (16384, 4096, 256, 4096, 1.0),  # a pass at tile row 256 of a row group
        (8192, 2048, 192, 1344, 1.0),  # a padded last pass
        (512, 512, 0, 480, 8.0),
    ],
)
def test_gdn_pre_fused_bitwise(mesh_device, projected_rows, tile_rows, row_base, rows, scale):
    rng = torch.Generator().manual_seed(1100 + projected_rows + row_base + rows)
    owned = []

    def upload(value, dtype=ttnn.bfloat16):
        tensor = upload_to_mesh(mesh_device, value, dtype)
        owned.append(tensor)
        return tensor

    try:
        host = torch.randn((1, 1, projected_rows, pre.PROJECTION_WIDTH), generator=rng) * scale
        # exact zeros and negative zeros (bf16 keeps the sign) in ~1 % of the elements each
        pick = torch.rand(host.shape, generator=rng)
        host[pick < 0.01] = 0.0
        host[(pick >= 0.01) & (pick < 0.02)] = -0.0
        projected = upload(host)
        history = upload(torch.randn((1, 1, 32, pre.QKV_WIDTH), generator=rng) * scale)
        taps = tuple(upload(torch.randn((1, 1, 1, pre.QKV_WIDTH), generator=rng) * 0.5) for _ in range(4))
        dt = upload(torch.randn((1, 1, 1, pre.HEADS), generator=rng) * 0.2, ttnn.float32)
        neg_a = upload(-torch.exp(torch.randn((1, 1, 1, pre.HEADS), generator=rng) * 0.2), ttnn.float32)
        constants = pre.upload_constants(mesh_device, dt, neg_a)
        owned.extend(constants)
        results = {}
        for mode in ("chain", "fused"):
            outputs = pre.allocate_outputs(mesh_device, tile_rows)
            owned.extend(outputs)
            # QWEN38_GDN_PRE_TEST_B_CORES: the fused run's group B core count (a work-split check; bits do not depend on it)
            b_cores = os.environ.get("QWEN38_GDN_PRE_TEST_B_CORES") if mode == "fused" else None
            _run(mode, projected, history, taps, constants, outputs, rows=rows, row_base=row_base, tile_rows=tile_rows,
                 group_b_cores=int(b_cores) if b_cores else None)
            if os.environ.get("QWEN38_GDN_PRE_DEFINES_DEV"):  # dev ablations: outputs are garbage, timing only
                ttnn.synchronize_device(mesh_device)
                results[mode] = None
                continue
            results[mode] = [download_replica(t) for t in outputs]
            if os.environ.get("QWEN38_GDN_PRE_TIMING") == "1":
                # QWEN38_GDN_PRE_B_CORES="20,30": also time these group B core counts (a work-split sweep)
                sweep = [None] + [int(c) for c in os.environ.get("QWEN38_GDN_PRE_B_CORES", "").split(",") if c]
                for b_cores in sweep:
                    launches = 10
                    _run(mode, projected, history, taps, constants, outputs, rows=rows, row_base=row_base,
                         tile_rows=tile_rows, group_b_cores=b_cores)
                    ttnn.synchronize_device(mesh_device)
                    started = time.perf_counter()
                    for _ in range(launches):
                        _run(mode, projected, history, taps, constants, outputs, rows=rows, row_base=row_base,
                             tile_rows=tile_rows, group_b_cores=b_cores)
                    ttnn.synchronize_device(mesh_device)
                    elapsed = (time.perf_counter() - started) / launches
                    print(
                        f"TIMING gdn_pre_rows {mode} rows {tile_rows} b_cores {b_cores}: {elapsed * 1e3:.3f} ms per "
                        f"launch, {elapsed * 1e3 * 2048 / tile_rows:.3f} ms per 2048 rows",
                        flush=True,
                    )
        if results["fused"] is None:
            return
        for label, chain, fused in zip(LABELS, results["chain"], results["fused"]):
            assert chain.shape == fused.shape, label
            same = torch.equal(chain.contiguous().view(torch.int16 if chain.dtype == torch.bfloat16 else torch.int32),
                               fused.contiguous().view(torch.int16 if fused.dtype == torch.bfloat16 else torch.int32))
            if not same:
                diff = (chain.float() - fused.float()).abs()
                bad = int((chain.contiguous().view(torch.int16 if chain.dtype == torch.bfloat16 else torch.int32)
                           != fused.contiguous().view(torch.int16 if fused.dtype == torch.bfloat16 else torch.int32)).sum())
                pytest.fail(f"{label}: {bad} elements differ, max |d| {float(diff.max()):.3e}")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
