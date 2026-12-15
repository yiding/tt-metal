# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Exact Qwen3.8-Flash-Next MTP input mixer::

    e = fc_embedding(zero_centered_rms_norm(embedding))
    h = fc_hidden(zero_centered_rms_norm(residual.reshape(4, H)))
    output = h + e[:, None, :, :]

Inputs and output are hidden-sharded over the ``1 x TP`` mesh (``contracts.TP_SIZE``: 4, 2 or 1); the projections are
column-parallel, so the normalized activation is all-gathered before each linear. Every collective goes through
``contracts.TPCollectives`` (TP1: identities, no CCL); TP4 runs the same ``ttnn.all_gather`` calls as before.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, NoReturn, Sequence

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import (
    CHECKPOINT_FILE_MANIFEST_SHA256,
    CHECKPOINT_TENSOR_MANIFEST_SHA256,
    INDEX_SHA256,
    PINNED_CHECKPOINT_REVISION,
    Qwen38Checkpoint,
)
from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256, DIMS, Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROW_COUNTS,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    TPCollectives,
    is_slab_rows,
    mesh_cache_label,
    same_buffer,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dense_dtype_tag,
    dense_math_fidelity_name,
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
    tp_decode_program,
)

# The TP-axis collectives through this module's ttnn (TP1: identities; see contracts.TPCollectives).
_tp = TPCollectives(globals())

HIDDEN_SIZE = DIMS.hidden_size
LOCAL_HIDDEN_SIZE = HIDDEN_SIZE // TP_SIZE
RESIDUAL_BRANCHES = DIMS.residual_branches
RESIDUAL_WIDTH = RESIDUAL_BRANCHES * HIDDEN_SIZE
RMS_NORM_EPS = DIMS.rms_norm_eps
RMS_STATS_WIDTH_PER_DEVICE = 32
RMS_STATS_GLOBAL_WIDTH = RMS_STATS_WIDTH_PER_DEVICE * TP_SIZE
# The widest row one rms_norm_post_all_gather program holds in L1 (TP4's flattened 4 x 640 hidden row). At TP2 / TP1
# the flattened hidden row is 5120 / 10240 wide (the 1-row program would need 2.1 MB of circular buffers): it is
# normalized in 2560-wide column chunks, each chunk's statistics gathered as a device's would be (4 / TP chunks per
# device, 4 x 32 gathered statistics lanes at every TP), so every chunk divides by the RMS of the whole 10240 row.
RMS_CHUNK_WIDTH = RESIDUAL_BRANCHES * (HIDDEN_SIZE // 4)  # TP4's flattened row (first model: 2560)
MTP_INPUT_CACHE_FORMAT_VERSION = 1
# D19 ([[2026-11-28 - q38fn d19 mtp draft tt]]): the mixer's faster forms, bitwise the chain (tests/test_mtp_input_fast
# _device.py). Every rms_norm_post_all_gather runs on the 2D core grid (each core its slice of the row's tiles, the same
# recip and per-tile math: bitwise); the hidden scale is cut into its chunks once at construction; the 1-row form keeps
# its norm temporaries in L1 and projects the four branches as four rows of one tile ([1,1,4,H] x fc_hidden, one
# M-tile, bitwise the [1,4,1,H] batch form). Mixers built while MIXER_FAST is False (tests set the attribute) keep the
# op chain.
MIXER_FAST = True

# D37 item 1a: the mixer fc's activation storage cores (2560 / 8 = 10 K tiles each; TP_DECODE_PROGRAMS (2560, 1280, 8))
DS_CORES = 8


def mtp_mixer_ds_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """D37 item 1a's switch (``QWEN38_FUSED_OFF=mtp_mixer_ds`` turns it off; admitted at TP2 only)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches

    return drafter_switches.switch_on(drafter_switches.MTP_MIXER_DS, environ)


def mtp_mixer_fused_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """D45's switch: the fused mixer programs (``fused/mtp_mixer``; ``QWEN38_FUSED_OFF=mtp_mixer`` keeps the op
    sequence; admitted at TP2 only)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import fused

    return fused.enabled("mtp_mixer", os.environ if environ is None else environ)


@dataclass(frozen=True)
class _MixerDS:
    fc_embedding: Any
    fc_hidden: Any
    activation_config: Any
    program_config: Any


EMBEDDING_LOCAL_SHAPE = (1, 1, 1, LOCAL_HIDDEN_SIZE)
RESIDUAL_LOCAL_SHAPE = (1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE)
EMBEDDING_GLOBAL_SHAPE = (1, 1, 1, HIDDEN_SIZE)
RESIDUAL_GLOBAL_SHAPE = (1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE)
PROJECTION_LOCAL_SHAPE = (1, 1, HIDDEN_SIZE, LOCAL_HIDDEN_SIZE)
# Stored as [1,1,4,H] but only consumed through the flattened 10,240-wide reshape, which is layout-invariant.
HIDDEN_NORM_SCALE_LOCAL_SHAPE = (1, 1, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)
HIDDEN_NORM_SCALE_GLOBAL_SHAPE = (1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE)

MTP_INPUT_TENSOR_SPECS: Mapping[str, tuple[str, tuple[int, ...]]] = {
    "mtp.pre_fc_norm_embedding.weight": ("BF16", (HIDDEN_SIZE,)),
    "mtp.pre_fc_norm_hidden.weight": ("BF16", (RESIDUAL_WIDTH,)),
    "mtp.fc_embedding.weight": ("BF16", (HIDDEN_SIZE, HIDDEN_SIZE)),
    "mtp.fc_hidden.weight": ("BF16", (HIDDEN_SIZE, HIDDEN_SIZE)),
}


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.shape)


def _require_lower_hex(value: str, length: int, *, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be lowercase {length}-hex, got {value!r}")


def _tensor_key(tensor) -> tuple[str, int]:
    tensor_id = getattr(tensor, "tensor_id", None)
    if callable(tensor_id):
        tensor_id = tensor_id()
    return ("ttnn", int(tensor_id)) if tensor_id is not None else ("python", id(tensor))


class Qwen38TTNNMTPInputCleanupError(RuntimeError):
    """One or more independent mixer-owned tensor releases failed."""

    def __init__(self, label: str, errors: Sequence[BaseException], *, primary: BaseException | None = None) -> None:
        self.label = label
        self.errors = tuple(errors)
        self.primary = primary
        detail = "; ".join(f"{type(error).__name__}: {error}" for error in errors)
        super().__init__(f"{label} cleanup failed for {len(errors)} resource(s): {detail}")


def _release_slots(
    slots: list[Any | None],
    *,
    label: str,
    primary: BaseException | None = None,
) -> None:
    """Release every unique tensor and preserve failed slots for one retry."""

    groups: dict[tuple[str, int], list[int]] = {}
    for index, tensor in enumerate(slots):
        if tensor is not None:
            groups.setdefault(_tensor_key(tensor), []).append(index)
    errors: list[BaseException] = []
    for indices in groups.values():
        tensor = slots[indices[0]]
        try:
            ttnn.deallocate(tensor)
        except BaseException as error:
            errors.append(error)
        else:
            for index in indices:
                slots[index] = None
    if errors:
        raise Qwen38TTNNMTPInputCleanupError(label, errors, primary=primary) from primary


def _cleanup_after_failure(slots: list[Any | None], *, label: str, primary: BaseException) -> NoReturn:
    try:
        _release_slots(slots, label=label, primary=primary)
    except BaseException as cleanup_error:
        raise cleanup_error
    raise primary


def _cache_directory(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    *,
    tt_metal_sha: str,
    ttnn_runtime_sha256: str,
) -> Path:
    root = Path(root)
    if not root.is_absolute():
        raise ValueError(f"MTP input cache root must be absolute, got {root}")
    root = root.resolve()
    if root == Path(root.anchor):
        raise ValueError("MTP input cache root cannot be a filesystem root")
    _require_lower_hex(tt_metal_sha, 40, label="tt_metal_sha")
    _require_lower_hex(ttnn_runtime_sha256, 64, label="ttnn_runtime_sha256")
    path = (
        root
        / "mtp-input"
        / f"format-{MTP_INPUT_CACHE_FORMAT_VERSION}"
        / f"revision-{PINNED_CHECKPOINT_REVISION}"
        / f"index-{INDEX_SHA256}"
        / f"files-{CHECKPOINT_FILE_MANIFEST_SHA256}"
        / f"tensors-{CHECKPOINT_TENSOR_MANIFEST_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / f"ttnn-runtime-{ttnn_runtime_sha256}"
        / mesh_cache_label(mesh_contract.physical_ids)
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _validate_checkpoint_contract(
    checkpoint: Qwen38Checkpoint,
    placement: Qwen38Placement,
    mesh_contract: Qwen38MeshContract,
) -> None:
    config = checkpoint.config
    if placement.config != config:
        raise ValueError("MTP input checkpoint and placement configurations differ")
    if tuple(placement.mesh_shape) != MESH_SHAPE:
        raise ValueError(f"MTP input placement must use mesh {MESH_SHAPE}, got {placement.mesh_shape}")
    if tuple(placement.physical_ids) != mesh_contract.physical_ids:
        raise ValueError(
            f"MTP input placement physical order {placement.physical_ids} differs from admitted "
            f"{mesh_contract.physical_ids}"
        )
    exact = {
        "config_sha256": CONFIG_SHA256,
        "hidden_size": HIDDEN_SIZE,
        "residual_branches": RESIDUAL_BRANCHES,
        "residual_width": RESIDUAL_WIDTH,
        "rms_norm_eps": RMS_NORM_EPS,
        "mtp_layers": 1,
        "mtp_uses_shared_embeddings": True,
    }
    for name, expected in exact.items():
        actual = getattr(config, name)
        if actual != expected:
            raise ValueError(f"pinned MTP input requires {name}={expected!r}, got {actual!r}")
    expected_hidden_ranges = tuple(
        (device_index * LOCAL_HIDDEN_SIZE, (device_index + 1) * LOCAL_HIDDEN_SIZE) for device_index in range(TP_SIZE)
    )
    if tuple(placement.hidden_ranges) != expected_hidden_ranges:
        raise ValueError(f"MTP input hidden placement must be contiguous TP{TP_SIZE}, got {placement.hidden_ranges}")
    for tensor_name, (expected_dtype, expected_shape) in MTP_INPUT_TENSOR_SPECS.items():
        metadata = checkpoint.metadata(tensor_name)
        if metadata.dtype != expected_dtype or metadata.shape != expected_shape:
            raise ValueError(
                f"MTP input tensor {tensor_name} must be {expected_dtype} {expected_shape}, "
                f"got {metadata.dtype} {metadata.shape}"
            )


def _prepare_host_weights(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Transpose the two checkpoint ``[out,in]`` matrices for TTNN linear."""

    loaded: dict[str, torch.Tensor] = {}
    for tensor_name, (_, expected_shape) in MTP_INPUT_TENSOR_SPECS.items():
        try:
            value = tensors[tensor_name]
        except KeyError as error:
            raise KeyError(f"missing exact MTP input tensor {tensor_name}") from error
        if value.dtype != torch.bfloat16 or tuple(value.shape) != expected_shape:
            raise ValueError(
                f"loaded MTP input tensor {tensor_name} must be BF16 {expected_shape}, "
                f"got {value.dtype} {tuple(value.shape)}"
            )
        loaded[tensor_name] = value

    prepared = {
        # Qwen4Exp GemmaRMSNorm stores delta-gamma, hence the FP32 unit offset.
        "embedding_norm_scale": (1.0 + loaded["mtp.pre_fc_norm_embedding.weight"].float())
        .reshape(EMBEDDING_GLOBAL_SHAPE)
        .contiguous(),
        "hidden_norm_scale": (1.0 + loaded["mtp.pre_fc_norm_hidden.weight"].float())
        .reshape(HIDDEN_NORM_SCALE_GLOBAL_SHAPE)
        .contiguous(),
        "fc_embedding": loaded["mtp.fc_embedding.weight"]
        .transpose(0, 1)
        .reshape(1, 1, HIDDEN_SIZE, HIDDEN_SIZE)
        .contiguous(),
        "fc_hidden": loaded["mtp.fc_hidden.weight"]
        .transpose(0, 1)
        .reshape(1, 1, HIDDEN_SIZE, HIDDEN_SIZE)
        .contiguous(),
    }
    expected = {
        "embedding_norm_scale": (EMBEDDING_GLOBAL_SHAPE, torch.float32),
        "hidden_norm_scale": (HIDDEN_NORM_SCALE_GLOBAL_SHAPE, torch.float32),
        "fc_embedding": ((1, 1, HIDDEN_SIZE, HIDDEN_SIZE), torch.bfloat16),
        "fc_hidden": ((1, 1, HIDDEN_SIZE, HIDDEN_SIZE), torch.bfloat16),
    }
    for name, value in prepared.items():
        expected_shape, expected_dtype = expected[name]
        if tuple(value.shape) != expected_shape or value.dtype != expected_dtype:
            raise RuntimeError(
                f"prepared MTP input {name} must be {expected_dtype} {expected_shape}, "
                f"got {value.dtype} {tuple(value.shape)}"
            )
    return prepared


# The per-device geometry at each admitted TP width (hidden-sharded H / TP; first model H = 2560).
_H, _B = DIMS.hidden_size, DIMS.residual_branches
MTP_INPUT_STATIC_CONTRACTS = {
    tp: (
        tp,
        _H,
        _H // tp,
        _B,
        _B * _H,
        DIMS.rms_norm_eps,
        (1, 1, 1, _H // tp),
        (1, _B, 1, _H // tp),
        (1, 1, _B, _H // tp),
        (1, 1, _H, _H // tp),
    )
    for tp in (1, 2, 4)
}


def validate_mtp_input_static_contract() -> None:
    """No-device proof of the released MTP input geometry and tensor names (TP4's pinned target unchanged)."""

    expected_specs = {
        "mtp.pre_fc_norm_embedding.weight": ("BF16", (_H,)),
        "mtp.pre_fc_norm_hidden.weight": ("BF16", (_B * _H,)),
        "mtp.fc_embedding.weight": ("BF16", (_H, _H)),
        "mtp.fc_hidden.weight": ("BF16", (_H, _H)),
    }
    if dict(MTP_INPUT_TENSOR_SPECS) != expected_specs:
        raise RuntimeError("MTP input checkpoint tensor contract drifted")
    if (
        TP_SIZE,
        HIDDEN_SIZE,
        LOCAL_HIDDEN_SIZE,
        RESIDUAL_BRANCHES,
        RESIDUAL_WIDTH,
        RMS_NORM_EPS,
        EMBEDDING_LOCAL_SHAPE,
        RESIDUAL_LOCAL_SHAPE,
        HIDDEN_NORM_SCALE_LOCAL_SHAPE,
        PROJECTION_LOCAL_SHAPE,
    ) != MTP_INPUT_STATIC_CONTRACTS[TP_SIZE]:
        raise RuntimeError(f"MTP input TP{TP_SIZE} geometry drifted from the pinned target")
    if MTP_INPUT_STATIC_CONTRACTS[4] != (
        4,
        _H,
        _H // 4,
        _B,
        _B * _H,
        DIMS.rms_norm_eps,
        (1, 1, 1, _H // 4),
        (1, _B, 1, _H // 4),
        (1, 1, _B, _H // 4),
        (1, 1, _H, _H // 4),
    ):
        raise RuntimeError("MTP input TP4 geometry drifted from the pinned target")


@dataclass
class Qwen38TTNNMTPInputWeights:
    """Resident output-hidden-sharded MTP input weights owned by one mixer."""

    embedding_norm_scale: Any | None
    hidden_norm_scale: Any | None
    fc_embedding: Any | None
    fc_hidden: Any | None
    epsilon: float
    cache_directory: Path
    projection_dtype: Any = ttnn.bfloat16  # fc_embedding / fc_hidden dtype (QWEN38_DENSE_WEIGHT_DTYPE)
    _released: bool = field(default=False, init=False, repr=False)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        tt_metal_sha: str,
        ttnn_runtime_sha256: str,
        projection_dtype=None,
    ) -> "Qwen38TTNNMTPInputWeights":
        mesh_contract.validate_mesh(mesh_device)
        if projection_dtype is None:
            projection_dtype = ttnn.bfloat16  # the production path
        projection_tag = dense_dtype_tag(projection_dtype)
        _validate_checkpoint_contract(checkpoint, placement, mesh_contract)
        prepared = _prepare_host_weights({name: checkpoint.tensor(name) for name in MTP_INPUT_TENSOR_SPECS})
        cache = _cache_directory(
            cache_root,
            checkpoint,
            mesh_contract,
            tt_metal_sha=tt_metal_sha,
            ttnn_runtime_sha256=ttnn_runtime_sha256,
        )
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        uploads: list[Any | None] = []

        def upload(value: torch.Tensor, name: str, dtype):
            tensor = ttnn.as_tensor(
                value.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
                cache_file_name=cache / name,
            )
            uploads.append(tensor)
            return tensor

        try:
            result = cls(
                embedding_norm_scale=upload(
                    prepared["embedding_norm_scale"], "embedding-norm-scale.fp32", ttnn.float32
                ),
                hidden_norm_scale=upload(prepared["hidden_norm_scale"], "hidden-norm-scale.fp32", ttnn.float32),
                fc_embedding=upload(prepared["fc_embedding"], f"fc-embedding.{projection_tag}", projection_dtype),
                fc_hidden=upload(prepared["fc_hidden"], f"fc-hidden.{projection_tag}", projection_dtype),
                epsilon=RMS_NORM_EPS,
                cache_directory=cache,
                projection_dtype=projection_dtype,
            )
            result.validate(mesh_contract)
        except BaseException as error:
            _cleanup_after_failure(uploads, label="partially uploaded MTP input weights", primary=error)
        return result

    @property
    def released(self) -> bool:
        return self._released

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        if self._released:
            raise RuntimeError("MTP input weights were already deallocated")
        expected = {
            "embedding_norm_scale": (EMBEDDING_LOCAL_SHAPE, ttnn.float32),
            "hidden_norm_scale": (HIDDEN_NORM_SCALE_LOCAL_SHAPE, ttnn.float32),
            "fc_embedding": (PROJECTION_LOCAL_SHAPE, self.projection_dtype),
            "fc_hidden": (PROJECTION_LOCAL_SHAPE, self.projection_dtype),
        }
        for name, (shape, dtype) in expected.items():
            tensor = getattr(self, name)
            if tensor is None:
                raise RuntimeError(f"MTP input {name} is not resident")
            if _shape(tensor) != shape or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(
                    f"MTP input {name} must be TILE {dtype} {shape}, "
                    f"got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
                )
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if float(self.epsilon) != RMS_NORM_EPS:
            raise RuntimeError(f"MTP input RMS epsilon must be {RMS_NORM_EPS}, got {self.epsilon}")

    def deallocate(self) -> None:
        if self._released:
            raise RuntimeError("MTP input weights are already deallocated")
        slots = [self.embedding_norm_scale, self.hidden_norm_scale, self.fc_embedding, self.fc_hidden]
        try:
            _release_slots(slots, label="MTP input weights")
        finally:
            self.embedding_norm_scale, self.hidden_norm_scale, self.fc_embedding, self.fc_hidden = slots
            self._released = all(tensor is None for tensor in slots)


class Qwen38TTNNMTPInput:
    """One exact global-B1 MTP embedding/residual input fusion on the ``1 x TP`` mesh.

    Stateless; owns the resident weights until :meth:`deallocate`.
    """

    # D19 fast forms (set in __init__; these class defaults keep an instance built without it on the chain)
    fast: bool = False
    _hidden_scale_chunks: Sequence[Any] = ()
    # D37 item 1a (QWEN38_FUSED_OFF=mtp_mixer_ds keeps the interleaved linears): the fc weights' DRAM-sharded copies and
    # the program of TP_DECODE_PROGRAMS (2560, 1280, 8); None: the interleaved linears
    _ds: Any = None
    # D45 (QWEN38_FUSED_OFF=mtp_mixer keeps the op sequence): the fused programs' replicated [1,5,1,2560] fp32 gamma;
    # None: the op sequence serves
    _fused_gamma: Any = None
    # MT1: the hidden gamma as packed tiles (fused/mtp_mixer build_packed_gamma) for P2's packed rows form (<= 8 live
    # token rows: the four branches' rows share one tile); None keeps the unpacked P2 (QWEN38_FUSED_OFF=mtp_mixer_packed)
    _fused_gamma_packed: Any = None
    _fused_split: int = 1  # D45: 1 bitwise; QWEN38_FUSED=mtp_mixer_fast: mtp_mixer.FAST_SPLIT partial statistics

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNMTPInputWeights,
        *,
        collective_topology=None,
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
        # The fc linears run the fidelity of their weight format (decode_matmul: HiFi4 for bf16, HiFi2 for bf8, LoFi
        # for bf4); the norms keep compute_config.
        self.projection_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, dense_math_fidelity_name(weights.projection_dtype)),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.fast = MIXER_FAST
        self._hidden_scale_chunks: list[Any] = []
        if self.fast:
            self._precut_hidden_scale()
        self._ds = None
        self._fused_gamma = None
        if self.fast and mtp_mixer_fused_enabled():
            # D45: the 1-row and 32-row forms run fused (P1, one all-gather, P2 on the interleaved fc weights); the
            # DRAM-sharded fc copies serve only those forms, so they are not built.
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_mixer

            if weights.epsilon != mtp_mixer.EPS:
                raise RuntimeError(f"fused MTP mixer is built for eps {mtp_mixer.EPS}, weights carry {weights.epsilon}")
            self._fused_gamma = mtp_mixer.build_gamma(
                weights.embedding_norm_scale, weights.hidden_norm_scale, _tp.all_gather
            )
            from models.demos.blackhole.qwen38_flash_next.ttnn import fused

            self._fused_split = mtp_mixer.FAST_SPLIT if fused.enabled(mtp_mixer.FAST_NAME) else 1
            if self._fused_split == 1 and fused.enabled(mtp_mixer.PACKED_NAME):
                self._fused_gamma_packed = mtp_mixer.build_packed_gamma(self._fused_gamma)
        elif self.fast and mtp_mixer_ds_enabled() and tp_decode_program(
            mesh_device, HIDDEN_SIZE, LOCAL_HIDDEN_SIZE, DS_CORES
        ):
            self._build_ds()

    def _build_ds(self) -> None:
        """D37 item 1a: the fc weights moved on device into the DRAM-sharded bank layout (the same tiles, 6-tile banks of
        two readers) and the program / activation configs of the 2560 x 1280 TP2 decode linear."""

        mesh, k, n = self.mesh_device, HIDDEN_SIZE, LOCAL_HIDDEN_SIZE
        weight_config = dram_sharded_weight_memory_config(mesh, k, n)
        activation_config, program_config = dram_sharded_matmul_configs(mesh, k, n, num_cores=DS_CORES)
        made: list[Any] = []
        try:
            for weight in (self.weights.fc_embedding, self.weights.fc_hidden):
                moved = ttnn.to_memory_config(weight, weight_config)
                moved.update_tensor_topology(weight.tensor_topology())
                made.append(moved)
        except BaseException as error:
            _cleanup_after_failure(made, label="MTP input DRAM-sharded fc", primary=error)
        self._ds = _MixerDS(made[0], made[1], activation_config, program_config)

    def _ds_linear(self, activation, weight, *, memory_config):
        """One 32-row tile ``[1,1,rows<=32,2560]`` through the DRAM-sharded fc: bitwise the interleaved ``ttnn.linear``
        (every output tile sums its K tiles in order through fp32 Dest), returned interleaved in ``memory_config``."""

        ds = self._ds
        sharded = ttnn.to_memory_config(activation, ds.activation_config)
        try:
            out = ttnn.linear(
                sharded,
                weight,
                program_config=ds.program_config,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.projection_compute_config,
            )
        finally:
            ttnn.deallocate(sharded)
        result = ttnn.to_memory_config(out, memory_config)  # the linear's output topology (the weight's shards)
        ttnn.deallocate(out)
        return result

    def _precut_hidden_scale(self) -> None:
        """The flattened hidden scale cut into its RMS_CHUNK_WIDTH chunks once (the chain reshapes and slices the
        resident [1,1,4,H/TP] scale on every call; same values, so bitwise). TP4's row is one chunk: nothing to cut."""

        weights = self.weights
        flat_width = RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE
        if flat_width <= RMS_CHUNK_WIDTH:
            return
        chunks: list[Any] = []
        flat = ttnn.reshape(weights.hidden_norm_scale, (1, 1, 1, flat_width))
        try:
            for chunk in range(flat_width // RMS_CHUNK_WIDTH):
                start, end = chunk * RMS_CHUNK_WIDTH, (chunk + 1) * RMS_CHUNK_WIDTH
                piece = ttnn.slice(flat, (0, 0, 0, start), (1, 1, 1, end), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                piece.update_tensor_topology(weights.hidden_norm_scale.tensor_topology())
                chunks.append(piece)
        except BaseException as error:
            _cleanup_after_failure(chunks, label="MTP hidden scale chunks", primary=error)
        if not same_buffer(flat, weights.hidden_norm_scale):
            ttnn.deallocate(flat)
        self._hidden_scale_chunks = chunks

    def deallocate(self) -> None:
        """Release the four mixer-owned resident tensors (and the fast form's scale chunks)."""

        chunks, self._hidden_scale_chunks = list(self._hidden_scale_chunks), []
        if self._fused_gamma is not None:
            chunks.append(self._fused_gamma)
            self._fused_gamma = None
        if self._fused_gamma_packed is not None:
            chunks.append(self._fused_gamma_packed)
            self._fused_gamma_packed = None
        if self._ds is not None:
            chunks += [self._ds.fc_embedding, self._ds.fc_hidden]
            self._ds = None
        _release_slots(chunks, label="MTP hidden scale chunks")
        self.weights.deallocate()

    def _post(self, tensor, gathered, weight, *, memory_config):
        """``rms_norm_post_all_gather`` as the chain calls it; the fast form on the 2D core grid (bitwise)."""

        extra = {"use_2d_core_grid": True} if self.fast else {}
        return ttnn.rms_norm_post_all_gather(
            tensor,
            gathered,
            epsilon=self.weights.epsilon,
            weight=weight,
            memory_config=memory_config,
            compute_kernel_config=self.compute_config,
            dtype=ttnn.bfloat16,
            **extra,
        )

    def _validate_input(self, tensor, *, label: str, shape: tuple[int, ...]) -> None:
        if _shape(tensor) != shape or tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
            raise ValueError(
                f"MTP {label} must be TILE BFLOAT16 with local shape {shape}, "
                f"got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
            )
        self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)

    def _normalize(
        self,
        tensor,
        weight,
        *,
        label: str,
        local_shape: tuple[int, ...],
        flatten_residual_branches: bool = False,
    ):
        # pre_fc_norm_hidden is 10,240 wide (all four branches, applied before the [4,H] view): flatten each device's
        # four H/4 slices into one 2,560-wide shard so the TP RMS statistics cover every branch. A per-branch RMS is
        # shape-compatible but numerically wrong.
        operation_tensor = tensor
        operation_weight = weight
        operation_shape = local_shape
        if flatten_residual_branches:
            if local_shape != RESIDUAL_LOCAL_SHAPE:
                raise ValueError("only the four-branch hidden residual may use the flattened MTP RMS path")
            operation_shape = (1, 1, 1, RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE)
            operation_tensor = ttnn.reshape(tensor, operation_shape)
            if self._hidden_scale_chunks and operation_shape[-1] > RMS_CHUNK_WIDTH:
                normalized = self._normalize_chunked(operation_tensor, None, label=label)
                normalized = ttnn.reshape(normalized, local_shape)
                self.mesh_contract.validate_tensor(normalized, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
                return normalized
            operation_weight = ttnn.reshape(weight, operation_shape)
            self.mesh_contract.validate_tensor(
                operation_tensor,
                placement=TensorPlacement.HIDDEN_SHARDED,
                shard_dim=3,
            )
            self.mesh_contract.validate_tensor(
                operation_weight,
                placement=TensorPlacement.HIDDEN_SHARDED,
                shard_dim=3,
            )
            if _shape(operation_tensor) != operation_shape or _shape(operation_weight) != operation_shape:
                raise RuntimeError(
                    "flattened MTP hidden RMS inputs must both have local shape "
                    f"{operation_shape}, got activation={_shape(operation_tensor)} weight={_shape(operation_weight)}"
                )

        if operation_shape[-1] > RMS_CHUNK_WIDTH:
            normalized = self._normalize_chunked(operation_tensor, operation_weight, label=label)
            if flatten_residual_branches:
                normalized = ttnn.reshape(normalized, local_shape)
            self.mesh_contract.validate_tensor(normalized, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            if _shape(normalized) != local_shape or normalized.dtype != ttnn.bfloat16:
                raise RuntimeError(
                    f"MTP {label} chunked normalization must produce BF16 {local_shape}, "
                    f"got {normalized.dtype} {_shape(normalized)}"
                )
            return normalized

        stats = None
        gathered = None
        normalized = None
        try:
            stats = ttnn.rms_norm_pre_all_gather(
                operation_tensor,
                dtype=ttnn.float32,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            stats_shape = (*operation_shape[:-1], RMS_STATS_WIDTH_PER_DEVICE)
            stats = ttnn.reshape(stats, stats_shape)
            self.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            if _shape(stats) != stats_shape:
                raise RuntimeError(
                    f"MTP {label} local RMS statistics have shape {_shape(stats)}, expected {stats_shape}"
                )
            gathered = _tp.all_gather(stats, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            gathered_shape = (*operation_shape[:-1], RMS_STATS_GLOBAL_WIDTH)
            self.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
            if _shape(gathered) != gathered_shape:
                raise RuntimeError(
                    f"MTP {label} gathered RMS statistics have shape {_shape(gathered)}, expected {gathered_shape}"
                )
            normalized = self._post(
                operation_tensor, gathered, operation_weight, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            if flatten_residual_branches:
                normalized = ttnn.reshape(normalized, local_shape)
            self.mesh_contract.validate_tensor(
                normalized,
                placement=TensorPlacement.HIDDEN_SHARDED,
                shard_dim=3,
            )
            if _shape(normalized) != local_shape or normalized.dtype != ttnn.bfloat16:
                raise RuntimeError(
                    f"MTP {label} normalization must produce BF16 {local_shape}, "
                    f"got {normalized.dtype} {_shape(normalized)}"
                )
        except BaseException as error:
            _cleanup_after_failure(
                [stats, gathered, normalized],
                label=f"failed MTP {label} normalization",
                primary=error,
            )
        cleanup = [stats, gathered]
        try:
            _release_slots(cleanup, label=f"MTP {label} normalization temporaries")
        except BaseException as error:
            _cleanup_after_failure([normalized], label=f"MTP {label} normalization result", primary=error)
        return normalized

    def _normalize_chunked(self, tensor, weight, *, label: str, memory_config=None):
        """The RMS norm of rows wider than :data:`RMS_CHUNK_WIDTH` (TP2 / TP1's flattened hidden): per 2560-wide column
        chunk its pre-all-gather statistics, the chunks' statistics side by side gathered over the TP axis (as 4 / TP
        devices each), then each chunk normalized against all of them and the chunks concatenated."""

        shape = _shape(tensor)
        width = shape[-1]
        if width % RMS_CHUNK_WIDTH:
            raise RuntimeError(f"MTP {label} RMS row of {width} columns is not a multiple of {RMS_CHUNK_WIDTH}")
        dram = ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config
        owned: list[Any] = []
        precut = self._hidden_scale_chunks if weight is None else None
        if precut is not None and len(precut) != width // RMS_CHUNK_WIDTH:
            raise RuntimeError(f"MTP {label}: {len(precut)} precut scale chunks for a {width}-wide row")
        try:
            pieces, scales, stats = [], [], []
            for chunk in range(width // RMS_CHUNK_WIDTH):
                start, end = chunk * RMS_CHUNK_WIDTH, (chunk + 1) * RMS_CHUNK_WIDTH
                piece = ttnn.slice(tensor, (0, 0, 0, start), (*shape[:-1], end), memory_config=dram)
                piece.update_tensor_topology(tensor.tensor_topology())
                pieces.append(piece)
                owned.append(piece)
                if precut is not None:
                    scales.append(precut[chunk])  # resident: never released here
                else:
                    scale_shape = _shape(weight)
                    scale = ttnn.slice(weight, (0, 0, 0, start), (*scale_shape[:-1], end), memory_config=dram)
                    scale.update_tensor_topology(weight.tensor_topology())
                    scales.append(scale)
                    owned.append(scale)
                part = ttnn.rms_norm_pre_all_gather(
                    piece, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.compute_config
                )
                owned.append(part)
                stats.append(part)
            local = ttnn.concat(stats, dim=3, memory_config=dram)
            owned.append(local)
            gathered = _tp.all_gather(local, dim=3, memory_config=dram)
            owned.append(gathered)
            expected = (*shape[:-1], 4 * RMS_STATS_WIDTH_PER_DEVICE)
            if _shape(gathered) != expected:
                raise RuntimeError(f"MTP {label} gathered chunk statistics are {_shape(gathered)}, expected {expected}")
            normalized = []
            for piece, scale in zip(pieces, scales):
                out = self._post(piece, gathered, scale, memory_config=dram)
                owned.append(out)
                normalized.append(out)
            result = ttnn.concat(normalized, dim=3, memory_config=dram)
            result.update_tensor_topology(tensor.tensor_topology())
        except BaseException as error:
            _cleanup_after_failure(owned, label=f"failed MTP {label} chunked normalization", primary=error)
        _release_slots(owned, label=f"MTP {label} chunked normalization temporaries")
        return result

    def _all_gather(self, tensor, *, label: str, global_shape: tuple[int, ...]):
        gathered = None
        try:
            gathered = _tp.all_gather(tensor, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
            if _shape(gathered) != global_shape:
                raise RuntimeError(f"MTP {label} all-gather produced {_shape(gathered)}, expected {global_shape}")
        except BaseException as error:
            _cleanup_after_failure([gathered], label=f"invalid MTP {label} all-gather", primary=error)
        return gathered

    def _call_fused(self, input_embedding, hidden_residual, residual_shape, live_rows=None):
        """D45: the 1-row / 32-row form as the fused programs (bitwise the op sequence; fused/mtp_mixer).  MT1: with
        ``live_rows`` (the 32-row form's live token rows, the rest padding) at most 8, P2 runs its packed rows form:
        rows [0, live_rows) are bitwise the same, the padding rows of the output are zero."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_mixer

        output = mtp_mixer.mix(
            input_embedding,
            hidden_residual,
            self._fused_gamma,
            self.weights.fc_embedding,
            self.weights.fc_hidden,
            fidelity=self.projection_compute_config.math_fidelity,
            all_gather=_tp.all_gather,
            split=self._fused_split,
            gamma_packed=self._fused_gamma_packed,
            live_rows=live_rows,
        )
        output.update_tensor_topology(hidden_residual.tensor_topology())
        self._validate_input(output, label="fused output", shape=residual_shape)
        return output

    def _call_fast(self, input_embedding, hidden_residual):
        """D19's 1-row form (bitwise :meth:`__call__`'s chain): the hidden norm's temporaries in L1, the four branch
        rows projected as rows of one tile and the projected embedding added by a row broadcast."""

        dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
        flat_shape = (1, 1, 1, RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE)
        rows_shape = (1, 1, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)
        owned: list[Any] = []
        output = None
        try:
            normalized_embedding = self._normalize(
                input_embedding, self.weights.embedding_norm_scale, label="embedding", local_shape=EMBEDDING_LOCAL_SHAPE
            )
            owned.append(normalized_embedding)
            flat = ttnn.reshape(hidden_residual, flat_shape)
            if not same_buffer(flat, hidden_residual):
                owned.append(flat)
            self.mesh_contract.validate_tensor(flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            normalized_flat = self._normalize_chunked(flat, None, label="hidden residual", memory_config=l1)
            owned.append(normalized_flat)
            normalized_rows = ttnn.reshape(normalized_flat, rows_shape)
            if not same_buffer(normalized_rows, normalized_flat):
                owned.append(normalized_rows)
            full_embedding = _tp.all_gather(normalized_embedding, dim=3, memory_config=dram)
            owned.append(full_embedding)
            full_rows = _tp.all_gather(normalized_rows, dim=3, memory_config=l1)
            owned.append(full_rows)
            if _shape(full_embedding) != EMBEDDING_GLOBAL_SHAPE or _shape(full_rows) != (1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE):
                raise RuntimeError(
                    f"MTP fast all-gathers produced {_shape(full_embedding)} / {_shape(full_rows)}"
                )
            if self._ds is not None:  # D37 item 1a: the DRAM-sharded fc (bitwise the interleaved linear)
                projected_embedding = self._ds_linear(full_embedding, self._ds.fc_embedding, memory_config=dram)
                owned.append(projected_embedding)
                projected_rows = self._ds_linear(full_rows, self._ds.fc_hidden, memory_config=l1)
                owned.append(projected_rows)
            else:
                projected_embedding = ttnn.linear(
                    full_embedding,
                    self.weights.fc_embedding,
                    memory_config=dram,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.projection_compute_config,
                )
                owned.append(projected_embedding)
                projected_rows = ttnn.linear(
                    full_rows,
                    self.weights.fc_hidden,
                    memory_config=l1,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.projection_compute_config,
                )
                owned.append(projected_rows)
            fused_rows = ttnn.add(projected_rows, projected_embedding, memory_config=dram)  # row broadcast
            owned.append(fused_rows)
            output = ttnn.reshape(fused_rows, RESIDUAL_LOCAL_SHAPE)
            if same_buffer(output, fused_rows):
                owned.remove(fused_rows)
            output.update_tensor_topology(hidden_residual.tensor_topology())
            self._validate_input(output, label="fused output", shape=RESIDUAL_LOCAL_SHAPE)
        except BaseException as error:
            if output is not None:
                owned.append(output)
            _cleanup_after_failure(owned, label="failed MTP fast input fusion", primary=error)
        try:
            _release_slots(owned, label="MTP fast input fusion temporaries")
        except BaseException as error:
            _cleanup_after_failure([output], label="MTP fast input fusion output", primary=error)
        return output

    def __call__(self, input_embedding, hidden_residual):
        if self.weights.released:
            raise RuntimeError("cannot run MTP input fusion after its weights were deallocated")
        self._validate_input(input_embedding, label="embedding", shape=EMBEDDING_LOCAL_SHAPE)
        self._validate_input(hidden_residual, label="hidden residual", shape=RESIDUAL_LOCAL_SHAPE)
        if self._fused_gamma is not None:
            return self._call_fused(input_embedding, hidden_residual, RESIDUAL_LOCAL_SHAPE)
        if self._hidden_scale_chunks:
            return self._call_fast(input_embedding, hidden_residual)

        temporaries: list[Any | None] = []
        output = None
        try:
            normalized_embedding = self._normalize(
                input_embedding,
                self.weights.embedding_norm_scale,
                label="embedding",
                local_shape=EMBEDDING_LOCAL_SHAPE,
            )
            temporaries.append(normalized_embedding)
            normalized_hidden = self._normalize(
                hidden_residual,
                self.weights.hidden_norm_scale,
                label="hidden residual",
                local_shape=RESIDUAL_LOCAL_SHAPE,
                flatten_residual_branches=True,
            )
            temporaries.append(normalized_hidden)

            full_embedding = self._all_gather(
                normalized_embedding,
                label="embedding",
                global_shape=EMBEDDING_GLOBAL_SHAPE,
            )
            temporaries.append(full_embedding)
            full_hidden = self._all_gather(
                normalized_hidden,
                label="hidden residual",
                global_shape=RESIDUAL_GLOBAL_SHAPE,
            )
            temporaries.append(full_hidden)

            projected_embedding = ttnn.linear(
                full_embedding,
                self.weights.fc_embedding,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.projection_compute_config,
            )
            temporaries.append(projected_embedding)
            projected_hidden = ttnn.linear(
                full_hidden,
                self.weights.fc_hidden,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.projection_compute_config,
            )
            temporaries.append(projected_hidden)
            self._validate_input(projected_embedding, label="projected embedding", shape=EMBEDDING_LOCAL_SHAPE)
            self._validate_input(projected_hidden, label="projected hidden", shape=RESIDUAL_LOCAL_SHAPE)

            broadcast_embedding = ttnn.repeat(
                projected_embedding,
                (1, RESIDUAL_BRANCHES, 1, 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            temporaries.append(broadcast_embedding)
            self._validate_input(
                broadcast_embedding,
                label="broadcast projected embedding",
                shape=RESIDUAL_LOCAL_SHAPE,
            )
            output = ttnn.add(projected_hidden, broadcast_embedding, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._validate_input(output, label="fused output", shape=RESIDUAL_LOCAL_SHAPE)
            if _tensor_key(output) in {_tensor_key(tensor) for tensor in temporaries if tensor is not None}:
                raise RuntimeError("MTP fusion output unexpectedly aliases a temporary tensor")
        except BaseException as error:
            if output is not None:
                temporaries.append(output)
            _cleanup_after_failure(temporaries, label="failed MTP input fusion", primary=error)

        try:
            _release_slots(temporaries, label="MTP input fusion temporaries")
        except BaseException as error:
            _cleanup_after_failure([output], label="MTP input fusion output", primary=error)
        return output

    def rows(self, input_embedding_rows, hidden_residual_rows, live_rows=None):
        """Chunked :meth:`__call__` over 32 or 128 token rows (:data:`CHUNK_ROW_COUNTS`) or a slab's rows.

        ``input_embedding_rows`` ``[1,1,rows,640]`` and branch-major ``hidden_residual_rows`` ``[1,4,rows,640]`` give
        ``[1,4,rows,640]``. Row j depends only on row j, so every row matches the 32-row form bitwise.
        ``live_rows`` (optional): rows [live_rows, 32) of a 32-row call are padding the caller never reads; the fused
        form may then return them as zeros (MT1 packed rows).
        """

        if self.weights.released:
            raise RuntimeError("cannot run MTP input fusion after its weights were deallocated")
        rows = _shape(input_embedding_rows)[2]
        if rows not in CHUNK_ROW_COUNTS and not is_slab_rows(rows):
            raise ValueError(
                f"MTP input rows take {CHUNK_ROW_COUNTS} token rows or a slab's, got embedding rows "
                f"{_shape(input_embedding_rows)}"
            )
        embedding_shape = (1, 1, rows, LOCAL_HIDDEN_SIZE)
        residual_shape = (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE)
        flat_shape = (1, 1, rows, RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE)
        self._validate_input(input_embedding_rows, label="embedding rows", shape=embedding_shape)
        self._validate_input(hidden_residual_rows, label="hidden residual rows", shape=residual_shape)
        if self._fused_gamma is not None and rows == ttnn.TILE_SIZE:
            return self._call_fused(input_embedding_rows, hidden_residual_rows, residual_shape, live_rows=live_rows)
        dram = ttnn.DRAM_MEMORY_CONFIG

        normalized_embedding = self._normalize(
            input_embedding_rows, self.weights.embedding_norm_scale, label="embedding rows", local_shape=embedding_shape
        )
        token_rows = ttnn.permute(hidden_residual_rows, (0, 2, 1, 3), memory_config=dram)
        flat_rows = ttnn.reshape(token_rows, flat_shape)
        if not same_buffer(flat_rows, token_rows):  # never free a view's source
            ttnn.deallocate(token_rows)
        self.mesh_contract.validate_tensor(flat_rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # The flattened scale broadcasts over the token rows (one [1,1,1,2560] row).
        normalized_flat = self._normalize(
            flat_rows,
            # the fast form's precut chunks (None) or the chain's per-call reshape of the resident scale
            None
            if self._hidden_scale_chunks
            else ttnn.reshape(self.weights.hidden_norm_scale, (1, 1, 1, RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE)),
            label="hidden residual rows",
            local_shape=flat_shape,
        )
        ttnn.deallocate(flat_rows)
        normalized_tokens = ttnn.reshape(normalized_flat, (1, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE))
        if not same_buffer(normalized_tokens, normalized_flat):
            ttnn.deallocate(normalized_flat)
        normalized_hidden = ttnn.permute(normalized_tokens, (0, 2, 1, 3), memory_config=dram)
        ttnn.deallocate(normalized_tokens)
        self._validate_input(normalized_hidden, label="normalized hidden rows", shape=residual_shape)

        full_embedding = self._all_gather(
            normalized_embedding, label="embedding rows", global_shape=(1, 1, rows, HIDDEN_SIZE)
        )
        full_hidden = self._all_gather(
            normalized_hidden, label="hidden residual rows", global_shape=(1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE)
        )
        ttnn.deallocate(normalized_embedding)
        ttnn.deallocate(normalized_hidden)
        if self._ds is not None and rows == ttnn.TILE_SIZE:
            return self._rows_ds_tail(full_embedding, full_hidden, embedding_shape, residual_shape)
        projected_embedding = self._project_rows(full_embedding, self.weights.fc_embedding, rows=rows)
        projected_hidden = self._project_rows(full_hidden, self.weights.fc_hidden, rows=rows)
        ttnn.deallocate(full_embedding)
        ttnn.deallocate(full_hidden)
        self._validate_input(projected_embedding, label="projected embedding rows", shape=embedding_shape)
        self._validate_input(projected_hidden, label="projected hidden rows", shape=residual_shape)
        broadcast_embedding = ttnn.repeat(projected_embedding, (1, RESIDUAL_BRANCHES, 1, 1), memory_config=dram)
        ttnn.deallocate(projected_embedding)
        self._validate_input(broadcast_embedding, label="broadcast projected embedding rows", shape=residual_shape)
        output = ttnn.add(projected_hidden, broadcast_embedding, memory_config=dram)
        ttnn.deallocate(projected_hidden)
        ttnn.deallocate(broadcast_embedding)
        self._validate_input(output, label="fused output rows", shape=residual_shape)
        return output

    def _rows_ds_tail(self, full_embedding, full_hidden, embedding_shape, residual_shape):
        """D37 item 1a, the 32-row form's projections and add: the embedding tile and each branch's tile (the batch
        ``[1,4,32,2560]`` viewed as ``[1,1,128,2560]``) through the DRAM-sharded fc, the branch tiles concatenated back
        and the projected embedding added by a branch broadcast (no ``repeat``). Every row is the 4-batch interleaved
        linear's (rows independent, the same K order), and the add the same elementwise bf16 adds: bitwise."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        tile, width = ttnn.TILE_SIZE, HIDDEN_SIZE
        projected_embedding = self._ds_linear(full_embedding, self._ds.fc_embedding, memory_config=dram)
        ttnn.deallocate(full_embedding)
        stacked = ttnn.reshape(full_hidden, (1, 1, RESIDUAL_BRANCHES * tile, width))
        branches = []
        for branch in range(RESIDUAL_BRANCHES):
            rows_tile = ttnn.slice(
                stacked, (0, 0, branch * tile, 0), (1, 1, (branch + 1) * tile, width), memory_config=dram
            )
            rows_tile.update_tensor_topology(full_hidden.tensor_topology())
            branches.append(self._ds_linear(rows_tile, self._ds.fc_hidden, memory_config=dram))
            ttnn.deallocate(rows_tile)
        if not same_buffer(stacked, full_hidden):
            ttnn.deallocate(stacked)
        ttnn.deallocate(full_hidden)
        joined = ttnn.concat(branches, dim=2, memory_config=dram)
        for branch in branches:
            ttnn.deallocate(branch)
        projected_hidden = ttnn.reshape(joined, residual_shape)
        if not same_buffer(projected_hidden, joined):
            ttnn.deallocate(joined)
        projected_hidden.update_tensor_topology(projected_embedding.tensor_topology())
        self._validate_input(projected_embedding, label="projected embedding rows", shape=embedding_shape)
        self._validate_input(projected_hidden, label="projected hidden rows", shape=residual_shape)
        output = ttnn.add(projected_hidden, projected_embedding, memory_config=dram)  # branch broadcast
        ttnn.deallocate(projected_hidden)
        ttnn.deallocate(projected_embedding)
        self._validate_input(output, label="fused output rows", shape=residual_shape)
        return output

    def _project_rows(self, gathered, weight, *, rows: int):
        """``ttnn.linear`` of ``[1,B,rows,2560]`` rows by ``weight``: one call on the ``[1,1,B*rows,2560]`` view.

        Bitwise the 32-row form per tile (PR1): the projection runs HiFi2 (bf8 weights) with fp32 Dest accumulation and
        no packer L1 accumulation, so every output tile sums its K tiles in order in fp32 whatever M / N split the
        auto-picked matmul program takes; rows are independent. Measured equal (``torch.equal``) to the former per-tile
        calls at 256 and 2048 rows on the TP2 mesh, and 11.2 ms less device time per 2048-row slab
        ([[2026-12-15 - q38fn pr1 mtp prefill input fusion probe]]).

        Rows > 32 reach it from the prefill only: the 128-row chunk twin (``mtp_v2`` ``forward_chunk_rows``) and the
        whole-slab form (``mtp_v2.forward_slab``), for both models built on this mixer (``builder``). The decode rows
        forms (verify / lanes / batch) pass one 32-row token tile and take the fused 32-row form in :meth:`rows`."""

        dram = ttnn.DRAM_MEMORY_CONFIG

        def project(tensor):
            return ttnn.linear(
                tensor,
                weight,
                memory_config=dram,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.projection_compute_config,
            )

        if rows == ttnn.TILE_SIZE:
            return project(gathered)
        shape = _shape(gathered)
        flat = ttnn.reshape(gathered, (1, 1, shape[0] * shape[1] * shape[2], shape[3]))
        try:
            projected = project(flat)
        finally:
            if not same_buffer(flat, gathered):  # never free a view's source
                ttnn.deallocate(flat)
        output = ttnn.reshape(projected, (shape[0], shape[1], shape[2], _shape(projected)[3]))
        if not same_buffer(output, projected):
            ttnn.deallocate(projected)
        return output


validate_mtp_input_static_contract()


__all__ = [
    "MTP_INPUT_TENSOR_SPECS",
    "Qwen38TTNNMTPInput",
    "Qwen38TTNNMTPInputCleanupError",
    "Qwen38TTNNMTPInputWeights",
    "validate_mtp_input_static_contract",
]
