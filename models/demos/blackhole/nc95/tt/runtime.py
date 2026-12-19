# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 device runtime: environment guards, mesh open/close, compute configs, small tensor helpers.

Guards (fail closed):
- importing ttnn outside a deliberate card run must use the simulator: `require_sim_or_card()` refuses unless
  TT_METAL_SIMULATOR is set, or TT_MESH_GRAPH_DESC_PATH is set (/data/tools/tt-hw sets it and unsets the simulator);
- kernel sources resolve from the CWD first, so the process must run from the workspace root that holds this
  package (a workspace's Python with another tree's kernels hung the cards before): `require_kernel_root()`.

The TP collectives are qwen38_flash_next's `TPCollectives` (reduce-scatter with L1_SMALL semaphores + all-gather).
Its module reads QWEN38_TP once at import, so `set_tp()` must run before the first `collectives()` call.
"""

from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
WS_ROOT = os.path.abspath(os.path.join(_HERE, "../../../../.."))


def require_sim_or_card() -> str:
    if os.environ.get("TT_METAL_SIMULATOR"):
        return "sim"
    if os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        return "card"
    raise SystemExit(
        "nc95: refusing to import ttnn: set TT_METAL_SIMULATOR (host-only / simulator) or run under /data/tools/tt-hw"
    )


def require_kernel_root() -> None:
    cwd = os.path.realpath(os.getcwd())
    if cwd != os.path.realpath(WS_ROOT):
        raise SystemExit(f"nc95: run from the workspace root {WS_ROOT} (kernel sources resolve from the CWD), not {cwd}")
    tm = os.environ.get("TT_METAL_HOME", "")
    if not tm:
        raise SystemExit("nc95: set TT_METAL_HOME=/data/tt-metal (shared ttnn build)")


_TP = None


def set_tp(tp: int) -> None:
    global _TP
    assert tp in (1, 2), tp
    if _TP is not None and _TP != tp:
        raise RuntimeError(f"TP already set to {_TP}")
    os.environ["QWEN38_TP"] = str(tp)
    _TP = tp


def tp() -> int:
    assert _TP is not None, "set_tp() first"
    return _TP


def collectives():
    """qwen38 TPCollectives bound to ttnn (imported after set_tp so its TP_SIZE matches)."""
    from models.demos.blackhole.qwen38_flash_next.ttnn import contracts

    assert contracts.TP_SIZE == tp(), (contracts.TP_SIZE, tp())
    return contracts.TPCollectives()


# N22: trace region per card for traced decode (MB). Measured peaks (resident traces of one key bucket): B=1 spec 10.3,
# B=2 spec 11.9, 2 x 131k 13.6, 262k 12.1 (depth 2 and 3, device-embedding step included); 64 leaves ~4.7x headroom
# (sampling traces will add some). Was 256 (B=1 tools) / 384 (B=2 tools).
TRACE_MB = int(os.environ.get("NC95_TRACE_MB", "64"))


def open_mesh(tp_size: int, l1_small_size: int = 24576, trace_region_size: int = 0):
    mode = require_sim_or_card()
    require_kernel_root()
    set_tp(tp_size)
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn import contracts

    assert contracts.TP_SIZE == tp_size
    ttnn.set_fabric_config(**contracts.FABRIC_CONFIG)
    try:
        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, tp_size), l1_small_size=l1_small_size, trace_region_size=trace_region_size
        )
    except Exception:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise
    mesh.enable_program_cache()
    mesh.nc95_mode = mode
    return mesh


def close_mesh(mesh) -> None:
    import ttnn

    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


# ------------------------------------------------------------------------------------------- compute configs
def compute_configs(mesh):
    import ttnn

    arch = mesh.arch()

    def ck(fid, fp32=True, approx=False):
        return ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=fid, fp32_dest_acc_en=fp32, packer_l1_acc=fp32, math_approx_mode=approx
        )

    return {
        "hifi4": ck(ttnn.MathFidelity.HiFi4),
        "hifi3": ck(ttnn.MathFidelity.HiFi3),  # N7: bf16 x bfp4_b products equal HiFi4's bit for bit (simulator)
        "hifi2": ck(ttnn.MathFidelity.HiFi2),
        "lofi": ck(ttnn.MathFidelity.LoFi),
    }


# ------------------------------------------------------------------------------------------- tensor helpers
def rep(mesh):
    import ttnn

    return ttnn.ReplicateTensorToMesh(mesh)


def shard(mesh, dim):
    import ttnn

    return ttnn.ShardTensorToMesh(mesh, dim=dim)


def upload(mesh, x, dtype=None, layout=None, mapper=None, mem=None):
    import ttnn

    return ttnn.from_torch(
        x.contiguous(),
        dtype=dtype or ttnn.float32,
        layout=layout or ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=mapper or rep(mesh),
        memory_config=mem or ttnn.DRAM_MEMORY_CONFIG,
    )


def to_host(t, mesh, dim=None):
    """Device tensor -> torch. dim=None: replicated, take card 0; else concat the cards along dim."""
    import ttnn

    if dim is None:
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=dim)).float()


def card_tensors(t):
    import ttnn

    return [ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(t)]


def dram_view(mesh) -> dict:
    """Per-card DRAM allocator view in GB (banks x per-bank bytes)."""
    import ttnn

    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    nb = int(v.num_banks)
    return {
        "banks": nb,
        "allocated_gb": nb * int(v.total_bytes_allocated_per_bank) / 1e9,
        "free_gb": nb * int(v.total_bytes_free_per_bank) / 1e9,
        "largest_free_gb": nb * int(v.largest_contiguous_bytes_free_per_bank) / 1e9,
    }


def trace_mb(mesh) -> float:
    """Trace region in use per card (MB)."""
    import ttnn

    v = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
    return int(v.num_banks) * int(v.total_bytes_allocated_per_bank) / 1e6
