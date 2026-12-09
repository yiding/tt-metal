# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""copy_host_to_device_tensor(..., blocking=False): pinned-path writes (> 32 MB per device) return once enqueued; the
device reads the host pages asynchronously and queue events order the data against other work."""

import time

import pytest
import torch
from loguru import logger

import ttnn
from ttnn import ConcatMeshToTensor, ShardTensorToMesh

DATA_CQ = 1
COMPUTE_CQ = 0
# 64 MiB per device in bfloat16: above the 32 MB pinned-write threshold
PINNED_SHAPE = (1, 1, 4096, 8192)
SMALL_SHAPE = (1, 1, 64, 64)


def _host(mesh_device, shape, seed):
    torch.manual_seed(seed)
    data = torch.randn((mesh_device.get_num_devices(), *shape[1:]), dtype=torch.bfloat16)
    tensor = ttnn.from_torch(data, layout=ttnn.TILE_LAYOUT, mesh_mapper=ShardTensorToMesh(mesh_device, dim=0))
    return data, tensor


def _read(mesh_device, tensor, cq_id=DATA_CQ):
    return ttnn.to_torch(tensor, mesh_composer=ConcatMeshToTensor(mesh_device, dim=0), device=mesh_device, cq_id=cq_id)


def _alloc(mesh_device, shape):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device)


@pytest.mark.parametrize("shape", [PINNED_SHAPE, SMALL_SHAPE], ids=["pinned", "small"])
@pytest.mark.parametrize("device_params", [{"num_command_queues": 2}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 2)], indirect=True)
def test_nonblocking_write_then_event_readback(mesh_device, shape):
    data, host = _host(mesh_device, shape, 0)
    device = _alloc(mesh_device, shape)
    started = time.perf_counter()
    ttnn.copy_host_to_device_tensor(host, device, cq_id=DATA_CQ, blocking=False)
    returned_ms = (time.perf_counter() - started) * 1e3
    written = ttnn.record_event(mesh_device, DATA_CQ)
    ttnn.event_synchronize(written)
    done_ms = (time.perf_counter() - started) * 1e3
    logger.info(f"{shape}: returned after {returned_ms:.2f} ms, written after {done_ms:.2f} ms")
    assert torch.equal(_read(mesh_device, device), data)


@pytest.mark.parametrize("device_params", [{"num_command_queues": 2}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 2)], indirect=True)
def test_blocking_default_unchanged(mesh_device):
    data, host = _host(mesh_device, PINNED_SHAPE, 1)
    device = _alloc(mesh_device, PINNED_SHAPE)
    ttnn.copy_host_to_device_tensor(host, device, cq_id=DATA_CQ)
    ttnn.copy_host_to_device_tensor(host, device, cq_id=DATA_CQ, blocking=True)
    assert torch.equal(_read(mesh_device, device), data)


@pytest.mark.parametrize("device_params", [{"num_command_queues": 2}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 2)], indirect=True)
def test_nonblocking_write_consumed_on_other_queue(mesh_device):
    """Write on the data queue, compute on the compute queue right after an event wait; then reuse the same device
    tensor for the next write only after the compute queue has read it (write-after-read through an event)."""

    device = _alloc(mesh_device, PINNED_SHAPE)
    outputs, expected, hosts = [], [], []
    consumed = None
    for i in range(4):
        data, host = _host(mesh_device, PINNED_SHAPE, 10 + i)
        hosts.append(host)  # kept alive until the queue has passed the write
        if consumed is not None:
            ttnn.wait_for_event(DATA_CQ, consumed)
        ttnn.copy_host_to_device_tensor(host, device, cq_id=DATA_CQ, blocking=False)
        written = ttnn.record_event(mesh_device, DATA_CQ)
        ttnn.wait_for_event(COMPUTE_CQ, written)
        outputs.append(ttnn.neg(device))
        consumed = ttnn.record_event(mesh_device, COMPUTE_CQ)
        expected.append(-data)
    ttnn.synchronize_device(mesh_device)
    for output, golden in zip(outputs, expected):
        assert torch.equal(_read(mesh_device, output, cq_id=COMPUTE_CQ), golden)
