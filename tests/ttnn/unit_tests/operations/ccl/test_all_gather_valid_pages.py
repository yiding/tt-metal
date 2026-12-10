# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.all_gather with a device-side length (``valid_pages_tensor``).

Each device contributes only its first L input pages (in the input buffer's page order); they land where a full gather
puts them, and every other output page is left as it was. The length is read by the kernels at run time, so a trace
captured once replays with a different value written into the tensor."""

import pytest
import torch

import ttnn

SENTINEL = -7.0
SIMULATOR = bool(__import__("os").environ.get("TT_METAL_SIMULATOR"))


def _supported():
    return "valid_pages_tensor" in (ttnn.all_gather.__doc__ or "")


pytestmark = pytest.mark.skipif(not _supported(), reason="this build's all_gather has no valid_pages_tensor")


def _devices(mesh_device):
    return mesh_device.get_num_devices()


def _length_tensor(mesh_device, value):
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _length_host(value):
    return ttnn.from_torch(torch.tensor([[[[value]]]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)


def _inputs(mesh_device, shape, dim, layout, seed):
    """Per-device distinct inputs: the global tensor sharded on ``dim``; returns (device tensor, per-device torch)."""

    devices = _devices(mesh_device)
    global_shape = list(shape)
    global_shape[dim] *= devices
    torch.manual_seed(seed)
    host = torch.randn(global_shape).to(torch.bfloat16)
    tensor = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=dim),
    )
    return tensor, list(torch.chunk(host, devices, dim=dim))


def _sentinel_output(mesh_device, shape, dim, layout):
    out_shape = list(shape)
    out_shape[dim] *= _devices(mesh_device)
    return ttnn.from_torch(
        torch.full(out_shape, SENTINEL, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _live_mask(shape, layout, pages):
    """Bool mask over one device's input ``shape``: the elements of its first ``pages`` input pages."""

    mask = torch.zeros(shape, dtype=torch.bool)
    rows, width = shape[-2], shape[-1]
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        flat = mask.reshape(-1, width)  # one page per row (interleaved RM)
        flat[: min(pages, flat.shape[0])] = True
        return flat.reshape(shape)
    tiles_w = width // 32
    tiles_per_matrix = (rows // 32) * tiles_w
    view = mask.reshape(-1, rows, width)
    for page in range(min(pages, view.shape[0] * tiles_per_matrix)):
        m, t = divmod(page, tiles_per_matrix)
        tr, tc = divmod(t, tiles_w)
        view[m, tr * 32 : (tr + 1) * 32, tc * 32 : (tc + 1) * 32] = True
    return view.reshape(shape)


def _expected(parts, dim, layout, pages):
    """The output a length-``pages`` gather leaves in a sentinel-filled output (every device's own copy)."""

    pieces = []
    for part in parts:
        live = _live_mask(part.shape, layout, pages)
        pieces.append(torch.where(live, part, torch.full_like(part, SENTINEL)))
    return torch.cat(pieces, dim=dim)


def _replicas(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


def _check(out, expected, label):
    for d, got in enumerate(_replicas(out)):
        assert torch.equal(got.to(torch.bfloat16), expected), f"{label}: device {d} differs"


CASES = [
    # (per-device shape, gather dim, layout)
    pytest.param((1, 1, 40, 1024), 2, ttnn.ROW_MAJOR_LAYOUT, id="rm-dim2-2KB-pages"),
    pytest.param((1, 1, 24, 256), 3, ttnn.ROW_MAJOR_LAYOUT, id="rm-dim3-concat"),
    pytest.param((1, 2, 64, 128), 2, ttnn.TILE_LAYOUT, id="tile-dim2"),
]


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 2)], indirect=True)
@pytest.mark.parametrize("shape, dim, layout", CASES)
def test_all_gather_valid_pages(mesh_device, device_params, shape, dim, layout):
    tensor, parts = _inputs(mesh_device, shape, dim, layout, seed=11)
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        total = shape[0] * shape[1] * shape[2]
    else:
        total = shape[0] * shape[1] * (shape[2] // 32) * (shape[3] // 32)
    full = ttnn.all_gather(tensor, dim=dim, cluster_axis=1)
    full_host = _replicas(full)
    for pages in sorted({0, 1, 3, total // 2 + 1, total - 1, total, total + 5}):
        length = _length_tensor(mesh_device, pages)
        out = _sentinel_output(mesh_device, shape, dim, layout)
        got = ttnn.all_gather(tensor, dim=dim, cluster_axis=1, output_tensor=out, valid_pages_tensor=length)
        expected = _expected(parts, dim, layout, pages)
        _check(got, expected, f"L={pages}")
        if pages >= total:
            for d, g in enumerate(_replicas(got)):
                assert torch.equal(g, full_host[d]), f"L={pages} (>= all pages) differs from the full gather"
        # a fresh output: the live pages are those of the full gather
        fresh = ttnn.all_gather(tensor, dim=dim, cluster_axis=1, valid_pages_tensor=length)
        live = torch.cat([_live_mask(p.shape, layout, pages) for p in parts], dim=dim)
        for d, g in enumerate(_replicas(fresh)):
            assert torch.equal(g[live], full_host[d][live]), f"L={pages} fresh output differs on the live pages"
        for t in (length, out, fresh):
            ttnn.deallocate(t)


@pytest.mark.skipif(SIMULATOR, reason="2 MB per device: too slow for the simulator")
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 2)], indirect=True)
def test_all_gather_valid_pages_large(mesh_device, device_params):
    """A size the heuristic sends to the unicast algorithm: with a length it runs the multicast one."""

    shape, dim, layout = (1, 1, 1024, 1024), 2, ttnn.ROW_MAJOR_LAYOUT
    tensor, parts = _inputs(mesh_device, shape, dim, layout, seed=12)
    full = _replicas(ttnn.all_gather(tensor, dim=dim, cluster_axis=1))
    for pages in (1, 333, 1024):
        length = _length_tensor(mesh_device, pages)
        out = _sentinel_output(mesh_device, shape, dim, layout)
        got = ttnn.all_gather(tensor, dim=dim, cluster_axis=1, output_tensor=out, valid_pages_tensor=length)
        _check(got, _expected(parts, dim, layout, pages), f"large L={pages}")
        if pages == 1024:
            for d, g in enumerate(_replicas(got)):
                assert torch.equal(g, full[d])
        ttnn.deallocate(length)
        ttnn.deallocate(out)


@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 200000}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(1, 2)], indirect=True)
def test_all_gather_valid_pages_trace(mesh_device, device_params):
    """One captured trace replayed with the length rewritten in place between replays."""

    shape, dim, layout = (1, 1, 40, 1024), 2, ttnn.ROW_MAJOR_LAYOUT
    tensor, parts = _inputs(mesh_device, shape, dim, layout, seed=13)
    length = _length_tensor(mesh_device, 40)
    out = _sentinel_output(mesh_device, shape, dim, layout)
    sentinel_host = ttnn.from_torch(
        torch.full([1, 1, 40 * _devices(mesh_device), 1024], SENTINEL, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    # compile outside the trace
    ttnn.all_gather(tensor, dim=dim, cluster_axis=1, output_tensor=out, valid_pages_tensor=length)
    ttnn.synchronize_device(mesh_device)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    ttnn.all_gather(tensor, dim=dim, cluster_axis=1, output_tensor=out, valid_pages_tensor=length)
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        for pages in (5, 1, 40, 0, 17, 39, 100):
            ttnn.copy_host_to_device_tensor(sentinel_host, out)
            ttnn.copy_host_to_device_tensor(_length_host(pages), length)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            _check(out, _expected(parts, dim, layout, pages), f"trace replay L={pages}")
    finally:
        ttnn.release_trace(mesh_device, trace)


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 2)], indirect=True)
def test_all_gather_valid_pages_rejects(mesh_device, device_params):
    tensor, _ = _inputs(mesh_device, (1, 1, 32, 1024), 2, ttnn.ROW_MAJOR_LAYOUT, seed=14)
    bad = ttnn.from_torch(
        torch.zeros([1, 1, 1, 2], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    with pytest.raises(Exception, match="exactly 1 element"):
        ttnn.all_gather(tensor, dim=2, cluster_axis=1, valid_pages_tensor=bad)
