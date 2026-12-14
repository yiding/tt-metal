# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Exact TP terminal hyper-connection mixer for backbone and MTP (TP4; TP2 and TP1 by the same chain)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import INDEX_SHA256, Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import DIMS, Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.ttnn import grids
from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38FinalMixerWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    TP_COLLECTIVES,
    TP_SIZE,
    Qwen38MeshContract,
    TPCollectives,
    TensorPlacement,
    mesh_cache_label,
    replicate_tensor_2d_mesh_mapper,
    require_lane_count,
    same_buffer,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dense_dtype_tag,
    dense_math_fidelity_name,
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
)

# The TP-axis collectives through this module's ttnn (TP1: identities; see contracts.TPCollectives).
_tp = TPCollectives(globals())
HIDDEN_SIZE = DIMS.hidden_size
LOCAL_HIDDEN_SIZE = HIDDEN_SIZE // TP_SIZE
RESIDUAL_BRANCHES = DIMS.residual_branches
RESIDUAL_RANK = DIMS.residual_rank
RMS_NORM_EPS = DIMS.rms_norm_eps
RESIDUAL_LOCAL_SHAPE = (1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE)
# The branch-major residual read as one (branch, local hidden) row; the tile
# pages coincide, so the view moves no data (see ttnn/gr.py).
FLAT_LOCAL_WIDTH = RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE
FLAT_LOCAL_SHAPE = (1, 1, 1, FLAT_LOCAL_WIDTH)
OUTPUT_LOCAL_SHAPE = (1, 1, 1, LOCAL_HIDDEN_SIZE)
# Resident weights: local shape, dtype, mesh shard dim.  The two matmul weights
# are DRAM width-sharded across the banks for the decode program.
DEVICE_WEIGHTS = {
    "norm_scale": (RESIDUAL_LOCAL_SHAPE, ttnn.float32, 3),
    "down": ((1, 1, FLAT_LOCAL_WIDTH, RESIDUAL_RANK), ttnn.bfloat16, 2),
    "up": ((1, 1, RESIDUAL_RANK, FLAT_LOCAL_WIDTH), ttnn.bfloat16, 3),
}
MATMUL_WEIGHTS = ("down", "up")

# dm2: the fused final mixer. The final mixer is the GR read without the injection: the same norm, the same down /
# all-reduce / typecast / SiLU / up / sigmoid / product / branch-sum chain. With the switch on (TP2), it runs
# ttnn/fused/gr_read's stats -> all_gather -> normalize_down -> all-reduce -> low_rank_gate programs (3 compute programs
# around the chain's collectives instead of ~13) on the GR weight layout: the down / up weights padded by two zero tiles
# to the GR partial width (rank + 64; the extra partial columns are exact zeros, SiLU(0) = 0 meets zero up rows, so
# every output bit is the chain's), and gamma/4 repeated over the tile rows. The partial is summed by the chain's
# all-reduce (reduce-scatter + all-gather, whose sum is not the exact fp32 a + b) and low_rank_gate takes the reduced
# row as its one part; ``exact`` instead gathers the partials and sums them exactly as the GR read does (one collective
# less, not bitwise the chain). The injection low_rank_gate also writes is dropped. QWEN38_FINAL_MIXER_FUSED=0 keeps the
# chain (and its unpadded weights).
FUSED_ENV = "QWEN38_FINAL_MIXER_FUSED"
FUSED_TP = frozenset({2})
FUSED_PARTIAL_WIDTH = RESIDUAL_RANK + 2 * 32


def fused_mode_from_env() -> str:
    """The switch, parsed strictly: ``"chain_sum"`` (default; ``1``: the partial summed by the chain's all-reduce,
    bitwise the chain), ``"exact_sum"`` (the GR read's gather + exact fp32 sum: one collective less, not bitwise the
    chain; see the dm2 note) or ``"off"`` (``0``: the chain). Off wherever the TP width is not in ``FUSED_TP``."""

    import os

    value = os.environ.get(FUSED_ENV, "").strip().lower()
    if value in ("", "1", "on", "true", "yes"):
        mode = "chain_sum"
    elif value in ("0", "off", "false", "no"):
        mode = "off"
    elif value == "exact":
        mode = "exact_sum"
    else:
        raise ValueError(f"{FUSED_ENV} must be 0, 1 or exact, got {value!r}")
    return mode if TP_SIZE in FUSED_TP else "off"


def fused_from_env() -> bool:
    """Whether the final mixer loads the fused form (``fused_mode_from_env`` not off)."""

    return fused_mode_from_env() != "off"


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.shape)


def _padded_shape(tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.padded_shape)


def _tensor_key(tensor) -> tuple[str, int]:
    return (str(tensor.device()), int(tensor.tensor_id))


def _deallocate(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None:
            ttnn.deallocate(tensor)


def _padded_shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.padded_shape)


def _tensor_key(tensor) -> tuple[str, int]:
    tensor_id = getattr(tensor, "tensor_id", None)
    if callable(tensor_id):
        tensor_id = tensor_id()
    return ("ttnn", int(tensor_id)) if tensor_id is not None else ("python", id(tensor))


def _cache_directory(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    namespace: str,
    tt_metal_sha: str,
) -> Path:
    if namespace not in {"backbone", "mtp"}:
        raise ValueError(f"unsupported final-mixer namespace {namespace!r}")
    if len(tt_metal_sha) != 40 or any(character not in "0123456789abcdef" for character in tt_metal_sha):
        raise ValueError(f"tt_metal_sha must be a lowercase 40-hex revision, got {tt_metal_sha!r}")
    path = (
        Path(root).resolve()
        / "final-mixer"
        / namespace
        / f"index-{INDEX_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / mesh_cache_label(mesh_contract.physical_ids)
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _prepare(source: Qwen38FinalMixerWeights) -> dict[str, torch.Tensor]:
    """Put every weight in its device-local decode layout before mesh sharding.

    As in ttnn/gr.py, each matmul weight's sharded axis is ordered (device, branch, local hidden), so each projection
    is one matmul on the flat residual row.
    """

    config = source.config
    exact = {
        "hidden_size": HIDDEN_SIZE,
        "residual_branches": RESIDUAL_BRANCHES,
        "residual_rank": RESIDUAL_RANK,
        "rms_norm_eps": RMS_NORM_EPS,
    }
    for name, expected in exact.items():
        actual = getattr(config, name)
        if actual != expected:
            raise ValueError(f"pinned final mixer requires {name}={expected!r}, got {actual!r}")
    mesh_ranges = tuple((index * LOCAL_HIDDEN_SIZE, (index + 1) * LOCAL_HIDDEN_SIZE) for index in range(TP_SIZE))
    if tuple(source.placement.hidden_ranges) != mesh_ranges:
        raise ValueError(
            f"pinned final mixer requires hidden ranges {mesh_ranges}, got {source.placement.hidden_ranges}"
        )
    norm = source.norm.reshape(RESIDUAL_BRANCHES, HIDDEN_SIZE)
    shards = [source.device_shard(device) for device in range(TP_SIZE)]
    return {
        # Branch-major to match the persistent residual layout; the 1/4 branch
        # mean is folded in (exact exponent shift), as in ttnn/gr.py.
        "norm_scale": ((1.0 + norm.float()) / RESIDUAL_BRANCHES)
        .reshape(1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE)
        .contiguous(),
        # [rank, input_branch, local hidden] -> [(input_branch, local hidden), rank]
        "down": torch.cat(
            [shard.down.permute(1, 2, 0).reshape(FLAT_LOCAL_WIDTH, RESIDUAL_RANK) for shard in shards],
            dim=0,
        ).reshape(1, 1, TP_SIZE * FLAT_LOCAL_WIDTH, RESIDUAL_RANK),
        # [output_branch, local hidden, rank] -> [rank, (output_branch, local hidden)]
        "up": torch.cat(
            [shard.up.permute(2, 0, 1).reshape(RESIDUAL_RANK, FLAT_LOCAL_WIDTH) for shard in shards],
            dim=1,
        ).reshape(1, 1, RESIDUAL_RANK, TP_SIZE * FLAT_LOCAL_WIDTH),
    }


def _prepare_fused(prepared: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The GR read layout of the prepared weights: gamma/4 over the 32 tile rows, the down columns and up rows padded
    with zeros to ``FUSED_PARTIAL_WIDTH`` (whole zero tiles: the real tiles' bytes, BF8 / BF4 shared exponents
    included, are the unpadded tensor's)."""

    pad = FUSED_PARTIAL_WIDTH - RESIDUAL_RANK
    down, up = prepared["down"], prepared["up"]
    return {
        "norm_scale_rows": prepared["norm_scale"].expand(-1, -1, ttnn.TILE_SIZE, -1).contiguous(),
        "gr_down": torch.cat([down, torch.zeros(*down.shape[:3], pad, dtype=down.dtype)], dim=3),
        "gr_up": torch.cat([up, torch.zeros(1, 1, pad, up.shape[3], dtype=up.dtype)], dim=2),
    }


@dataclass(frozen=True)
class Qwen38TTNNFinalMixerWeights:
    norm_scale: Any
    down: Any
    up: Any
    replicated_anchor: Any
    namespace: Literal["backbone", "mtp"]
    weight_dtype: Any = ttnn.bfloat16  # the down / up matmul weights' dtype (QWEN38_DENSE_WEIGHT_DTYPE)
    # dm2 fused form (fused_from_env at load): the GR-layout weights instead of norm_scale / down / up (None then)
    norm_scale_rows: Any = None
    gr_down: Any = None
    gr_up: Any = None

    @property
    def fused(self) -> bool:
        return self.gr_down is not None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        namespace: Literal["backbone", "mtp"] = "backbone",
        tt_metal_sha: str,
        weight_dtype=None,
        fused: bool | None = None,
    ) -> "Qwen38TTNNFinalMixerWeights":
        mesh_contract.validate_mesh(mesh_device)
        if weight_dtype is None:
            weight_dtype = ttnn.bfloat16  # the production path
        if fused is None:
            fused = fused_from_env()
        weight_tag = dense_dtype_tag(weight_dtype)
        source = (
            Qwen38FinalMixerWeights.from_checkpoint(checkpoint, placement)
            if namespace == "backbone"
            else Qwen38FinalMixerWeights.from_mtp_checkpoint(checkpoint, placement)
        )
        prepared = _prepare(source)
        cache = _cache_directory(cache_root, checkpoint, mesh_contract, namespace, tt_metal_sha)
        hidden_output_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        hidden_input_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 2))

        def upload(value: torch.Tensor, name: str, dtype, mapper, memory_config):
            return ttnn.as_tensor(
                value.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=cache / name,
            )

        if fused:
            fused_prepared = _prepare_fused(prepared)
            result = cls(
                norm_scale=None,
                down=None,
                up=None,
                replicated_anchor=ttnn.from_torch(
                    torch.zeros((1, 1, 1, 1), dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
                ),
                namespace=namespace,
                weight_dtype=weight_dtype,
                norm_scale_rows=upload(
                    fused_prepared["norm_scale_rows"],
                    "norm-scale-rows-q-bm.fp32",
                    ttnn.float32,
                    hidden_output_mapper,
                    ttnn.DRAM_MEMORY_CONFIG,
                ),
                gr_down=upload(
                    fused_prepared["gr_down"],
                    f"gr-down-w{FUSED_PARTIAL_WIDTH}-dram-sharded.{weight_tag}",
                    weight_dtype,
                    hidden_input_mapper,
                    dram_sharded_weight_memory_config(mesh_device, FLAT_LOCAL_WIDTH, FUSED_PARTIAL_WIDTH),
                ),
                gr_up=upload(
                    fused_prepared["gr_up"],
                    f"gr-up-k{FUSED_PARTIAL_WIDTH}-dram-sharded.{weight_tag}",
                    weight_dtype,
                    hidden_output_mapper,
                    dram_sharded_weight_memory_config(mesh_device, FUSED_PARTIAL_WIDTH, FLAT_LOCAL_WIDTH),
                ),
            )
            result.validate(mesh_contract)
            return result
        result = cls(
            # "-q-bm": the quarter-scaled branch-major gamma must never load a
            # stale cache written by the unscaled or [1,1,4,H] row layouts.
            norm_scale=upload(
                prepared["norm_scale"],
                "norm-scale-q-bm.fp32",
                ttnn.float32,
                hidden_output_mapper,
                ttnn.DRAM_MEMORY_CONFIG,
            ),
            # DRAM width-sharded for the decode program, under tensorbin names the interleaved layout never used.
            down=upload(
                prepared["down"],
                "down-dram-sharded.bf16" if weight_dtype == ttnn.bfloat16 else f"down-dram-sharded.{weight_tag}",
                weight_dtype,
                hidden_input_mapper,
                dram_sharded_weight_memory_config(mesh_device, FLAT_LOCAL_WIDTH, RESIDUAL_RANK),
            ),
            up=upload(
                prepared["up"],
                "up-dram-sharded.bf16" if weight_dtype == ttnn.bfloat16 else f"up-dram-sharded.{weight_tag}",
                weight_dtype,
                hidden_output_mapper,
                dram_sharded_weight_memory_config(mesh_device, RESIDUAL_RANK, FLAT_LOCAL_WIDTH),
            ),
            replicated_anchor=ttnn.from_torch(
                torch.zeros((1, 1, 1, 1), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            ),
            namespace=namespace,
            weight_dtype=weight_dtype,
        )
        result.validate(mesh_contract)
        return result

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        if self.fused:
            if TP_SIZE not in FUSED_TP:
                raise RuntimeError(f"the fused final mixer serves at TP {sorted(FUSED_TP)}, not TP{TP_SIZE}")
            fused_weights = {
                "norm_scale_rows": ((1, RESIDUAL_BRANCHES, 32, LOCAL_HIDDEN_SIZE), ttnn.float32, 3, False),
                "gr_down": ((1, 1, FLAT_LOCAL_WIDTH, FUSED_PARTIAL_WIDTH), self.weight_dtype, 2, True),
                "gr_up": ((1, 1, FUSED_PARTIAL_WIDTH, FLAT_LOCAL_WIDTH), self.weight_dtype, 3, True),
            }
            for name, (shape, dtype, shard_dim, sharded) in fused_weights.items():
                tensor = getattr(self, name)
                if _shape(tensor) != shape or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
                    raise RuntimeError(
                        f"fused final mixer {name} must be TILE {dtype} {shape}, got {tensor.dtype} {_shape(tensor)}"
                    )
                if sharded != (tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED):
                    raise RuntimeError(f"fused final mixer {name} has memory layout {tensor.memory_config()}")
                mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=shard_dim)
            mesh_contract.validate_tensor(self.replicated_anchor, placement=TensorPlacement.REPLICATED)
            return
        for name, (shape, dtype, shard_dim) in DEVICE_WEIGHTS.items():
            tensor = getattr(self, name)
            if name in MATMUL_WEIGHTS:
                dtype = self.weight_dtype
            if _shape(tensor) != shape or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(
                    f"final mixer {name} must be TILE {dtype} {shape}, got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
                )
            if (name in MATMUL_WEIGHTS) != (
                tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
            ):
                raise RuntimeError(f"final mixer {name} has memory layout {tensor.memory_config().memory_layout}")
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=shard_dim)
        mesh_contract.validate_tensor(self.replicated_anchor, placement=TensorPlacement.REPLICATED)

    def deallocate(self) -> None:
        _deallocate(
            self.norm_scale, self.down, self.up, self.replicated_anchor, self.norm_scale_rows, self.gr_down, self.gr_up
        )


class Qwen38TTNNFinalMixer:
    """Read the final four-branch residual into one hidden-width shard."""

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNFinalMixerWeights,
        *,
        collective_topology=None,
        tt_ccl=None,
    ) -> None:
        mesh_contract.validate_mesh(mesh_device)
        weights.validate(mesh_contract)
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.weights = weights
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # The down / up linears run the fidelity of their weight format (decode_matmul: HiFi4 for bf16, HiFi2 for
        # bf8, LoFi for bf4); the norms keep compute_config.
        self.weight_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, dense_math_fidelity_name(weights.weight_dtype)),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # Decode matmul configs, the GR read pattern: K=2560 over five cores
        # (eight-tile K blocks), K=320 over two cores (five-tile K blocks).
        self.down_act_memory_config, self.down_program_config = dram_sharded_matmul_configs(
            mesh_device, FLAT_LOCAL_WIDTH, RESIDUAL_RANK, num_cores=grids.FLAT_STORAGE_CORES  # 5: first model
        )
        self.up_act_memory_config, self.up_program_config = dram_sharded_matmul_configs(
            mesh_device, RESIDUAL_RANK, FLAT_LOCAL_WIDTH, num_cores=2
        )
        # D37 item 4 (post half; QWEN38_FUSED_OFF=mtp_final_post_2d turns it off): the MTP (drafter) final mixer's RMS
        # post runs on the 2D core grid, bitwise the default grid; the backbone's keeps its programs.
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches

        self.post_extra = (
            {"use_2d_core_grid": True}
            if weights.namespace == "mtp" and drafter_switches.switch_on(drafter_switches.MTP_FINAL_POST_2D)
            else {}
        )
        # dm2: the fused form (weights loaded with the GR layout) gathers its partials on the TT-CCL manager's AG
        # semaphores (the builder's shared one; a module of its own otherwise).
        self.tt_ccl = tt_ccl
        if getattr(weights, "fused", False):
            if self.collective_topology != ttnn.Topology.Linear:
                raise RuntimeError("the fused final mixer's partial gather is qualified only for the Linear topology")
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read

            if (gr_read.EPS, gr_read.RANK, gr_read.LOCAL_HIDDEN, gr_read.BRANCHES, gr_read.PARTIAL_WIDTH) != (
                RMS_NORM_EPS,
                RESIDUAL_RANK,
                LOCAL_HIDDEN_SIZE,
                RESIDUAL_BRANCHES,
                FUSED_PARTIAL_WIDTH,
            ):
                raise RuntimeError("the fused final mixer needs gr_read's eps / rank / local hidden / branches")
            if self.tt_ccl is None and TP_COLLECTIVES:
                from models.demos.blackhole.qwen38_flash_next.ttnn.builder import _Qwen38LazyTTCCL

                self.tt_ccl = _Qwen38LazyTTCCL(mesh_device)
            mode = fused_mode_from_env()
            # a fused-form weight set loaded explicitly (tests) under an off switch runs the bitwise default
            self.fused_sum = "chain_sum" if mode == "off" else mode
            self.norm_scale_flat = None
            return
        # The gamma multiply runs on the flat row (the GR pattern); this view
        # shares the resident weight's buffer.
        self.norm_scale_flat = ttnn.experimental.view(weights.norm_scale, FLAT_LOCAL_SHAPE)

    def _normalize(self, residual):
        stats = ttnn.rms_norm_pre_all_gather(
            residual,
            # BF16 statistics: the two-page transfer the GR and PLE paths use, avoiding the standard all-gather's
            # one-page fabric scatter-state initializer defect.
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        stats = ttnn.reshape(stats, (1, RESIDUAL_BRANCHES, 1, 32))
        self.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gathered = _tp.all_gather(stats, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG, consume=True)
        self.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
        # The fused post kernel broadcasts one gamma row-block over every branch block, so the per-branch scale (which
        # carries the 1/4 branch mean) is applied elementwise after the unscaled RMS unit, through the flat views,
        # straight into the down matmul's five-core activation shard.
        unit = ttnn.rms_norm_post_all_gather(
            residual,
            gathered,
            epsilon=RMS_NORM_EPS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            dtype=ttnn.bfloat16,
            **getattr(self, "post_extra", {}),  # D37 item 4 (an instance built without __init__: the default grid)
        )
        _deallocate(gathered)
        normalized_ws = ttnn.multiply(
            ttnn.experimental.view(unit, FLAT_LOCAL_SHAPE),
            self.norm_scale_flat,
            dtype=ttnn.bfloat16,
            memory_config=self.down_act_memory_config,
        )
        _deallocate(unit)
        self.mesh_contract.validate_tensor(normalized_ws, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(normalized_ws) != FLAT_LOCAL_SHAPE or normalized_ws.memory_config() != self.down_act_memory_config:
            raise RuntimeError(
                f"final mixer normalization produced {_shape(normalized_ws)} {normalized_ws.memory_config()}"
            )
        return normalized_ws

    def _fused_rows(self, residual_rows, rows: int):
        """dm2: the chain on ttnn/fused/gr_read's programs -> ``[1, 1, rows, 640]`` (bitwise the chain; see FUSED_ENV)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read

        dram = ttnn.DRAM_MEMORY_CONFIG
        stats_local = gr_read.stats(residual_rows)
        self.mesh_contract.validate_tensor(stats_local, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gathered_stats = _tp.all_gather(stats_local, dim=3, memory_config=dram, consume=True)
        self.mesh_contract.validate_tensor(gathered_stats, placement=TensorPlacement.REPLICATED)
        normalized, partial = gr_read.normalize_down(
            residual_rows,
            gathered_stats,
            self.weights.norm_scale_rows,
            self.weights.gr_down,
            down_spill=gr_read.FLAT_TILES,
            relay=gr_read.FINAL_MIXER_RELAY and gr_read.relay_supported(residual_rows.device()),
        )
        _deallocate(gathered_stats)
        self.mesh_contract.mark_local_partial(
            partial,
            replicated_reference=self.weights.replicated_anchor,
            expected_shape=(1, 1, rows, FUSED_PARTIAL_WIDTH),
        )
        if not TP_COLLECTIVES:
            gathered_partials = partial  # one device: its partial is the sum
        elif getattr(self, "fused_sum", "chain_sum") == "chain_sum":
            # The chain's all-reduce (reduce-scatter + all-gather): its sum is not the exact fp32 a + b, so the
            # gate program takes the reduced row (one part, copied exactly) and the result is the chain's bit for bit.
            gathered_partials = _tp.all_reduce(
                partial, memory_config=dram, topology=self.collective_topology, consume=True
            )
            self.mesh_contract.validate_tensor(gathered_partials, placement=TensorPlacement.REPLICATED)
        else:
            gathered_partials = _tp.all_gather_async(
                partial,
                dim=0,
                tt_ccl=self.tt_ccl,
                memory_config=dram,
                consume=True,
                chunks_per_sync=1,
                num_workers_per_link=1,
                num_buffers_per_channel=2,
            )
        block, injection = gr_read.low_rank_gate(
            gathered_partials, normalized, self.weights.gr_up, up_spill=gr_read.PARTIAL_TILES
        )
        _deallocate(gathered_partials, normalized, injection)
        return block

    def __call__(self, residual):
        if _shape(residual) != RESIDUAL_LOCAL_SHAPE or residual.dtype != ttnn.bfloat16:
            raise ValueError(f"final mixer input must be TILE BF16 {RESIDUAL_LOCAL_SHAPE}")
        self.mesh_contract.validate_tensor(residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if getattr(self.weights, "fused", False):
            output = self._fused_rows(residual, 1)
            self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            if _shape(output) != OUTPUT_LOCAL_SHAPE or output.dtype != ttnn.bfloat16:
                raise RuntimeError(f"final mixer output must be BF16 {OUTPUT_LOCAL_SHAPE}, got {_shape(output)}")
            return output
        # The flat row in the down matmul's activation layout; the gate
        # multiply reads the same shard at the end.
        normalized_ws = self._normalize(residual)
        # One K=2560 matmul on the flat row sums the branches.
        partial_ws = ttnn.linear(
            normalized_ws,
            self.weights.down,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.down_program_config,
            dtype=ttnn.float32,
            compute_kernel_config=self.weight_compute_config,
        )
        partial = ttnn.to_memory_config(partial_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(partial_ws)
        self.mesh_contract.mark_local_partial(
            partial,
            replicated_reference=self.weights.replicated_anchor,
            expected_shape=(1, 1, 1, RESIDUAL_RANK),
        )
        down = _tp.all_reduce(
            partial, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=self.collective_topology, consume=True
        )
        self.mesh_contract.validate_tensor(down, placement=TensorPlacement.REPLICATED)
        # One BF16 rounding of the TP sum; the row already carries the 1/4
        # branch mean through the folded gamma.
        down_bf16 = ttnn.typecast(down, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(down)
        # The SiLU writes the up matmul's two-core activation shard directly.
        low_rank_ws = ttnn.silu(down_bf16, memory_config=self.up_act_memory_config)
        _deallocate(down_bf16)
        if low_rank_ws.memory_config() != self.up_act_memory_config:
            raise RuntimeError(f"final mixer low-rank row has memory config {low_rank_ws.memory_config()}")
        self.mesh_contract.validate_tensor(low_rank_ws, placement=TensorPlacement.REPLICATED)
        # The up weight stacks its output branches along N: one matmul yields
        # the flat branch-major gate.
        up_ws = ttnn.linear(
            low_rank_ws,
            self.weights.up,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.up_program_config,
            compute_kernel_config=self.weight_compute_config,
        )
        _deallocate(low_rank_ws)
        up_flat = ttnn.to_memory_config(up_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(up_ws)
        self.mesh_contract.validate_tensor(up_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(up_flat) != FLAT_LOCAL_SHAPE:
            raise RuntimeError(f"final mixer up projection has unexpected shape {_shape(up_flat)}")
        # The gate multiplies the normalized shard in place: sharded lhs,
        # interleaved rhs, interleaved product.  The branch-major view owns
        # gated_flat's buffer from here on.
        gate_flat = ttnn.sigmoid(up_flat, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(up_flat)
        gated_flat = ttnn.multiply(normalized_ws, gate_flat, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(gate_flat, normalized_ws)
        gated = ttnn.experimental.view(gated_flat, RESIDUAL_LOCAL_SHAPE)
        # Branch mean without a permute: fast_reduce_nc sums the four branch row-blocks (the 1/4 is already in
        # normalized_ws). It reports the 32-row tile padding as its row count; restore the logical shape without
        # moving data.
        gated_sum = ttnn.experimental.fast_reduce_nc(
            gated,
            dims=[1],
            output=None,
            compute_kernel_config=self.compute_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        output = ttnn.reshape(gated_sum, OUTPUT_LOCAL_SHAPE, gated_sum.padded_shape)
        _deallocate(gated)
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(output) != OUTPUT_LOCAL_SHAPE or output.dtype != ttnn.bfloat16:
            raise RuntimeError(f"final mixer output must be BF16 {OUTPUT_LOCAL_SHAPE}, got {_shape(output)}")
        return output

    # ------------------------------------------------------------------ rows path (batched lanes)

    def _validate_rows(self, tensor, expected: tuple[int, ...], *, label: str) -> None:
        if _shape(tensor) != expected or tensor.layout != ttnn.TILE_LAYOUT or tensor.dtype != ttnn.bfloat16:
            raise ValueError(
                f"{label} must be TILE BF16 {expected}, got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
            )
        self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)

    def rows(self, residual_rows, *, flat_views: bool = False):
        """``__call__`` over ``rows`` branch-major residual rows ``[1,4,rows,640]`` (1..32, row u = lane u) ->
        ``[1,1,rows,640]``, row for row; the zero-copy views become real permutes unless ``flat_views``."""

        shape = _shape(residual_rows)
        if len(shape) != 4:
            raise ValueError(f"final mixer residual rows must be rank 4 [1,4,rows,640], got {list(shape)}")
        rows = require_lane_count(shape[2], label="final mixer residual rows")
        residual_shape = (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE)
        flat_shape = (1, 1, rows, FLAT_LOCAL_WIDTH)
        flat_padded = (1, 1, ttnn.TILE_SIZE, FLAT_LOCAL_WIDTH)
        block_shape = (1, 1, rows, LOCAL_HIDDEN_SIZE)
        self._validate_rows(residual_rows, residual_shape, label="final mixer residual rows")
        if getattr(self.weights, "fused", False):
            # The fused programs read the branch-major rows directly (the flat view's tile order): both forms.
            output = self._fused_rows(residual_rows, rows)
            self._validate_rows(output, block_shape, label="final mixer rows output")
            return output
        dram = ttnn.DRAM_MEMORY_CONFIG
        stats = ttnn.rms_norm_pre_all_gather(
            residual_rows, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=self.compute_config
        )
        stats = ttnn.reshape(stats, (1, RESIDUAL_BRANCHES, rows, 32))
        self.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gathered = _tp.all_gather(stats, dim=3, memory_config=dram, consume=True)
        self.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
        unit = ttnn.rms_norm_post_all_gather(
            residual_rows,
            gathered,
            epsilon=RMS_NORM_EPS,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
            dtype=ttnn.bfloat16,
            **getattr(self, "post_extra", {}),  # D37 item 4 (an instance built without __init__: the default grid)
        )
        _deallocate(gathered)
        self._validate_rows(unit, residual_shape, label="final mixer rows RMS unit")
        # Branch-major -> token-major -> one flat (branch, local hidden) row per lane.
        if flat_views:
            unit_flat = ttnn.experimental.view(unit, flat_shape)  # the view owns unit's buffer
        else:
            unit_tokens = ttnn.permute(unit, (0, 2, 1, 3), memory_config=dram)
            _deallocate(unit)
            unit_flat = ttnn.reshape(unit_tokens, flat_shape)
            if not same_buffer(
                unit_flat, unit_tokens
            ):  # the reshape copies when the last dim changes; never free a view's source
                _deallocate(unit_tokens)
        if _shape(unit_flat) != flat_shape or _padded_shape(unit_flat) != flat_padded:
            raise RuntimeError(
                f"final mixer rows flat unit must be {flat_shape} backed by {flat_padded}, "
                f"got {_shape(unit_flat)}/{_padded_shape(unit_flat)}"
            )
        normalized_ws = ttnn.multiply(
            unit_flat, self.norm_scale_flat, dtype=ttnn.bfloat16, memory_config=self.down_act_memory_config
        )
        _deallocate(unit_flat)
        self.mesh_contract.validate_tensor(normalized_ws, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(normalized_ws) != flat_shape or normalized_ws.memory_config() != self.down_act_memory_config:
            raise RuntimeError(
                f"final mixer rows normalization produced {_shape(normalized_ws)} {normalized_ws.memory_config()}"
            )
        partial_ws = ttnn.linear(
            normalized_ws,
            self.weights.down,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.down_program_config,
            dtype=ttnn.float32,
            compute_kernel_config=self.weight_compute_config,
        )
        partial = ttnn.to_memory_config(partial_ws, dram)
        _deallocate(partial_ws)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=self.weights.replicated_anchor, expected_shape=(1, 1, rows, RESIDUAL_RANK)
        )
        down = _tp.all_reduce(partial, memory_config=dram, topology=self.collective_topology, consume=True)
        self.mesh_contract.validate_tensor(down, placement=TensorPlacement.REPLICATED)
        down_bf16 = ttnn.typecast(down, ttnn.bfloat16, memory_config=dram)
        _deallocate(down)
        low_rank_ws = ttnn.silu(down_bf16, memory_config=self.up_act_memory_config)
        _deallocate(down_bf16)
        if low_rank_ws.memory_config() != self.up_act_memory_config:
            raise RuntimeError(f"final mixer rows low-rank rows have memory config {low_rank_ws.memory_config()}")
        self.mesh_contract.validate_tensor(low_rank_ws, placement=TensorPlacement.REPLICATED)
        up_ws = ttnn.linear(
            low_rank_ws,
            self.weights.up,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.up_program_config,
            compute_kernel_config=self.weight_compute_config,
        )
        _deallocate(low_rank_ws)
        up_flat = ttnn.to_memory_config(up_ws, dram)
        _deallocate(up_ws)
        self.mesh_contract.validate_tensor(up_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(up_flat) != flat_shape:
            raise RuntimeError(f"final mixer rows up projection has shape {_shape(up_flat)}, expected {flat_shape}")
        gate_flat = ttnn.sigmoid(up_flat, memory_config=dram)
        _deallocate(up_flat)
        gated_flat = ttnn.multiply(normalized_ws, gate_flat, memory_config=dram)
        _deallocate(gate_flat, normalized_ws)
        # Flat rows -> token-major -> branch-major, then the branch mean (the 1/4 is in norm_scale).
        if flat_views:
            gated = ttnn.experimental.view(gated_flat, residual_shape)  # owns gated_flat's buffer
        else:
            gated_tokens = ttnn.reshape(gated_flat, (1, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE))
            if not same_buffer(gated_tokens, gated_flat):
                _deallocate(gated_flat)
            gated = ttnn.permute(gated_tokens, (0, 2, 1, 3), memory_config=dram)
            _deallocate(gated_tokens)
        self._validate_rows(gated, residual_shape, label="final mixer rows gated unit")
        gated_sum = ttnn.experimental.fast_reduce_nc(
            gated, dims=[1], output=None, compute_kernel_config=self.compute_config, memory_config=dram
        )
        _deallocate(gated)
        # fast_reduce_nc may report the tile padding as its row count (the 1-row body's reshape); restore the rows.
        output = (
            gated_sum
            if _shape(gated_sum) == block_shape
            else ttnn.reshape(gated_sum, block_shape, gated_sum.padded_shape)
        )
        self._validate_rows(output, block_shape, label="final mixer rows output")
        return output


__all__ = ["Qwen38TTNNFinalMixer", "Qwen38TTNNFinalMixerWeights"]
