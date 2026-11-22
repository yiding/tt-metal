# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The vision tower on a host torch device (CPU or CUDA): the serving encoder (VS2) and its benchmark (VS1).

The tower is Transformers' ``Qwen4ExpVisionModel`` (SDPA attention, per-image segments) with the checkpoint's 333
``model.visual.*`` tensors. Its input is the port's preprocessing (``vision_reference.preprocess_image``: the
processor's resize, normalization and patch order) and its output the ``[N, 2560]`` BF16 feature rows the chain's
splice takes (``vision_splice.Qwen38VisionPrompt.features``), so it can stand in for the TP4 device tower.

Serving (:class:`Qwen38VisionEncoder`, used by the vLLM adapter at TP1 / TP2): the device is chosen by a setting
``auto | cuda | cpu | off`` (``auto``: CUDA when ``torch.cuda.is_available()``, else the CPU), the tower runs in BF16,
is loaded on the first image (lazy: a text-only server never reads the 333 tensors or touches CUDA), runs one image
per call on the CPU with ``threads`` intra-op threads (24) and restores the caller's thread count after, and keeps an
LRU of features by the image's identifier (vLLM's ``mm_identifier``) bounded in bytes.

Benchmark::

    python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_vision_host \
        --device cpu --dtype bf16 --threads 24 --sizes 448 1024 1792 --multi 4x448 --repeats 3 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from models.demos.blackhole.qwen38_flash_next import vision_reference as ref

CHECKPOINT = os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next")
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}


def vision_state_dict(root: str | Path = CHECKPOINT) -> dict[str, torch.Tensor]:
    """The tower's tensors keyed without ``model.visual.`` (BF16, as stored), read via the safetensors index."""

    from safetensors import safe_open

    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    names = [name for name in index if name.startswith(ref.VISION_TENSOR_PREFIX)]
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(index[name], []).append(name)
    tensors = {}
    for file, file_names in by_file.items():
        with safe_open(root / file, framework="pt", device="cpu") as handle:
            for name in file_names:
                tensors[name[len(ref.VISION_TENSOR_PREFIX) :]] = handle.get_tensor(name)
    if len(tensors) != ref.VISION_TENSOR_COUNT:
        raise ValueError(f"expected {ref.VISION_TENSOR_COUNT} vision tensors, found {len(tensors)}")
    return tensors


def hf_vision_config(config: ref.VisionTowerConfig) -> Any:
    """Transformers' ``Qwen4ExpVisionConfig`` for a reference configuration (tests build tiny towers with it)."""

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig

    return Qwen4ExpVisionConfig(
        depth=config.depth,
        hidden_size=config.hidden_size,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=config.intermediate_size,
        num_heads=config.num_heads,
        in_channels=config.in_channels,
        patch_size=config.patch_size,
        spatial_merge_size=config.spatial_merge_size,
        temporal_patch_size=config.temporal_patch_size,
        out_hidden_size=config.out_hidden_size,
        num_position_embeddings=config.num_position_embeddings,
    )


class Qwen38HostVisionTower:
    """Transformers' vision tower on ``device`` in ``dtype``: patches + grid -> ``[N/4, 2560]`` BF16 on the CPU.

    ``vision_config`` / ``state_dict`` (both or neither) replace the checkpoint's: a Transformers
    ``Qwen4ExpVisionConfig`` and its tensors keyed without ``model.visual.`` (no-device tests)."""

    def __init__(
        self,
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        root: str | Path = CHECKPOINT,
        *,
        vision_config: Any = None,
        state_dict: Mapping[str, torch.Tensor] | None = None,
    ):
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

        if (vision_config is None) != (state_dict is None):
            raise ValueError("vision_config and state_dict come together")
        self.config = None  # the reference configuration (checkpoint towers)
        if vision_config is None:
            from transformers import AutoConfig

            vision_config = AutoConfig.from_pretrained(str(root)).vision_config
            self.config = ref.VisionTowerConfig.from_checkpoint(root)
            state_dict = vision_state_dict(root)
        vision_config._attn_implementation = "sdpa"
        self.device = torch.device(device)
        self.dtype = dtype
        model = Qwen4ExpVisionModel(vision_config)  # on the CPU: its rotary buffer is computed in __init__
        model.load_state_dict(dict(state_dict), strict=True)
        self.model = model.to(device=self.device, dtype=dtype).eval()

    @torch.inference_mode()
    def features(self, patches: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """``[N, 1536]`` FP32 host patches, ``[images, 3]`` grids -> ``[N/4, 2560]`` BF16 host features."""

        hidden = patches.to(device=self.device, dtype=self.dtype, non_blocking=True)
        out = self.model(hidden, grid_thw.to(self.device)).pooler_output
        return out.to(torch.bfloat16).cpu()


# -- serving ----------------------------------------------------------------------------------------------------------

VISION_DEVICES = ("auto", "cuda", "cpu", "off")
SERVING_DTYPE = torch.bfloat16
DEFAULT_CPU_THREADS = 24  # the VS1 sweep's best (48 SMT threads never helped); restored to the caller's after a call
DEFAULT_CACHE_BYTES = 256 << 20  # ~16 images of 1792^2 (16 MB of BF16 features each)


class Qwen38VisionEncoderError(ValueError):
    """A vision setting or input the serving encoder refuses."""


def parse_vision_device(value: str | None, *, name: str = "vision device") -> str:
    """``auto`` (also for unset / empty), ``cuda``, ``cuda:<n>``, ``cpu`` or ``off``."""

    raw = (value or "").strip().lower() or "auto"
    if raw in VISION_DEVICES or (raw.startswith("cuda:") and raw[5:].isdigit()):
        return raw
    raise Qwen38VisionEncoderError(f"{name} must be one of {'|'.join(VISION_DEVICES)} (or cuda:<n>), got {value!r}")


def resolve_vision_device(setting: str, *, cuda_available: Callable[[], bool] | None = None) -> str | None:
    """The torch device a setting serves on: None for ``off``; ``auto`` is ``cuda`` when CUDA is available, else
    ``cpu``; an explicit ``cuda`` without CUDA is refused (no silent CPU fallback: 20-50x slower)."""

    setting = parse_vision_device(setting)
    if setting == "off":
        return None
    available = torch.cuda.is_available if cuda_available is None else cuda_available
    if setting == "auto":
        return "cuda" if available() else "cpu"
    if setting.startswith("cuda") and not available():
        raise Qwen38VisionEncoderError(
            f"vision device {setting}: torch reports no CUDA device (torch {torch.__version__})"
        )
    return setting


@dataclass
class Qwen38VisionEncoderStats:
    """Counters of a serving encoder (logged by its owner)."""

    images: int = 0  # images asked for
    hits: int = 0  # served from the LRU
    tower_calls: int = 0
    tower_s: float = 0.0
    load_s: float = 0.0


class Qwen38VisionEncoder:
    """The serving tower: device setting, lazy BF16 load, per-call CPU threads, an LRU of features by identifier.

    ``features(identifier, patches, grid_thw)`` returns one image's ``[tokens, 2560]`` BF16 host features (``patches``
    FP32 ``[N, 1536]`` as the processor emits them, ``grid_thw`` ``[1, 3]`` or ``[3]``). ``identifier`` None skips
    the cache. ``tower_factory(device, dtype)`` builds the tower (default :class:`Qwen38HostVisionTower` on the
    checkpoint ``root``); tests pass a tiny one."""

    def __init__(
        self,
        setting: str = "auto",
        *,
        root: str | Path = CHECKPOINT,
        threads: int = DEFAULT_CPU_THREADS,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
        tower_factory: Callable[[str, torch.dtype], Any] | None = None,
        cuda_available: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.setting = parse_vision_device(setting)
        if isinstance(threads, bool) or type(threads) is not int or threads <= 0:
            raise Qwen38VisionEncoderError(f"vision threads must be a positive int, got {threads!r}")
        if isinstance(cache_bytes, bool) or type(cache_bytes) is not int or cache_bytes < 0:
            raise Qwen38VisionEncoderError(f"vision cache bytes must be a non-negative int, got {cache_bytes!r}")
        self.root = root
        self.threads = threads
        self.cache_bytes = cache_bytes
        self.tower_factory = tower_factory
        self.cuda_available = cuda_available
        self.clock = clock
        self.device: str | None = None  # resolved at the first image
        self.tower: Any = None
        self.cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.cached_bytes = 0
        self.stats = Qwen38VisionEncoderStats()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.setting != "off"

    @property
    def loaded(self) -> bool:
        return self.tower is not None

    def load(self) -> Any:
        """Build the tower on its device once (the first image's call does it)."""

        if self.tower is not None:
            return self.tower
        device = resolve_vision_device(self.setting, cuda_available=self.cuda_available)
        if device is None:
            raise Qwen38VisionEncoderError("image input is off (vision device setting off)")
        started = self.clock()
        if self.tower_factory is not None:
            tower = self.tower_factory(device, SERVING_DTYPE)
        else:
            tower = Qwen38HostVisionTower(device, SERVING_DTYPE, self.root)
        self.stats.load_s = self.clock() - started
        self.device, self.tower = device, tower
        return tower

    def cached(self, identifier: str | None) -> torch.Tensor | None:
        if identifier is None:
            return None
        with self._lock:
            features = self.cache.get(identifier)
            if features is not None:
                self.cache.move_to_end(identifier)
            return features

    def _remember(self, identifier: str | None, features: torch.Tensor) -> None:
        size = features.numel() * features.element_size()
        if identifier is None or size > self.cache_bytes:
            return
        with self._lock:
            previous = self.cache.pop(identifier, None)
            if previous is not None:
                self.cached_bytes -= previous.numel() * previous.element_size()
            self.cache[identifier] = features
            self.cached_bytes += size
            while self.cached_bytes > self.cache_bytes:
                _, evicted = self.cache.popitem(last=False)
                self.cached_bytes -= evicted.numel() * evicted.element_size()

    def features(self, identifier: str | None, patches: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """One image's ``[tokens, 2560]`` BF16 host features (the LRU's, else the tower's)."""

        self.stats.images += 1
        hit = self.cached(identifier)
        if hit is not None:
            self.stats.hits += 1
            return hit
        grid = torch.as_tensor(grid_thw, dtype=torch.long).reshape(-1, 3)
        if grid.shape[0] != 1:
            raise Qwen38VisionEncoderError(f"one image per call: grid_thw {tuple(grid.shape)}")
        patches = torch.as_tensor(patches)
        expected = int(grid.prod().item())
        if patches.ndim != 2 or int(patches.shape[0]) != expected:
            raise Qwen38VisionEncoderError(
                f"pixel patches {tuple(patches.shape)} for grid {grid.reshape(-1).tolist()} ({expected} patches)"
            )
        tower = self.load()
        previous_threads = torch.get_num_threads()
        on_cpu = self.device == "cpu"
        started = self.clock()
        try:
            if on_cpu and previous_threads != self.threads:
                torch.set_num_threads(self.threads)
            features = tower.features(patches.to(torch.float32), grid)
        finally:
            if on_cpu and torch.get_num_threads() != previous_threads:
                torch.set_num_threads(previous_threads)
        self.stats.tower_calls += 1
        self.stats.tower_s += self.clock() - started
        features = features.to(torch.bfloat16).contiguous()
        self._remember(identifier, features)
        return features

    def encode(self, images: Sequence[tuple[str | None, torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        """``features`` per ``(identifier, patches, grid_thw)``, in order."""

        return [self.features(identifier, patches, grid) for identifier, patches, grid in images]


def synthetic_image(side_h: int, side_w: int, seed: int = 0) -> torch.Tensor:
    """A smooth uint8 ``[3, H, W]`` test image (gradients plus noise): content does not change the tower's cost."""

    generator = torch.Generator().manual_seed(seed)
    ys = torch.linspace(0, 1, side_h)[:, None]
    xs = torch.linspace(0, 1, side_w)[None, :]
    base = torch.stack([ys * xs, ys.expand(-1, side_w), xs.expand(side_h, -1)]) * 200
    noise = torch.rand((3, side_h, side_w), generator=generator) * 55
    return (base + noise).clamp(0, 255).to(torch.uint8)


def request_inputs(sides: list[int]) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Preprocess one request's images (square sides) with the port's processor: patches, grids, seconds."""

    started = time.perf_counter()
    patches, grids = [], []
    for index, side in enumerate(sides):
        image_patches, grid = ref.preprocess_image(synthetic_image(side, side, index), ref.VisionTowerConfig())
        patches.append(image_patches)
        grids.append(grid)
    return torch.cat(patches), torch.cat(grids), time.perf_counter() - started


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench(tower: Qwen38HostVisionTower, sides: list[int], repeats: int) -> dict:
    patches, grids, prep_seconds = request_inputs(sides)
    tower.features(patches, grids)  # warm (allocator, oneDNN / cuBLAS plans)
    _sync(tower.device)
    times, h2d, d2h = [], [], []
    for _ in range(repeats):
        _sync(tower.device)
        started = time.perf_counter()
        features = tower.features(patches, grids)
        _sync(tower.device)
        times.append(time.perf_counter() - started)
    if tower.device.type == "cuda":
        # Transfer costs alone: pixel patches in (FP32 pinned-less copy), features out (BF16).
        for _ in range(repeats):
            _sync(tower.device)
            started = time.perf_counter()
            on_device = patches.to(tower.device)
            _sync(tower.device)
            h2d.append(time.perf_counter() - started)
            started = time.perf_counter()
            on_device = torch.empty(features.shape, dtype=torch.bfloat16, device=tower.device)
            on_device.cpu()
            d2h.append(time.perf_counter() - started)
    record = {
        "sides": sides,
        "patches": int(patches.shape[0]),
        "tokens": int(features.shape[0]),
        "preprocess_s": round(prep_seconds, 4),
        "median_s": round(statistics.median(times), 4),
        "min_s": round(min(times), 4),
        "times_s": [round(value, 4) for value in times],
        "feature_bytes": features.numel() * 2,
    }
    if h2d:
        record["h2d_patches_ms"] = round(1000 * statistics.median(h2d), 3)
        record["d2h_features_ms"] = round(1000 * statistics.median(d2h), 3)
    if tower.device.type == "cuda":
        record["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated(tower.device) / 2**20, 1)
        torch.cuda.reset_peak_memory_stats(tower.device)
    return record


def accuracy(tower: Qwen38HostVisionTower, side: int = 448) -> dict:
    """The tower's features vs the port's FP32 reference at one image: max abs error, relative L2, min row cosine."""

    patches, grids, _ = request_inputs([side])
    reference = ref.VisionTowerReference(vision_state_dict()).forward(patches, grids)
    got = tower.features(patches, grids).to(torch.float32)
    diff = got - reference
    cosine = torch.nn.functional.cosine_similarity(got, reference, dim=-1)
    return {
        "side": side,
        "max_abs": round(diff.abs().max().item(), 5),
        "ref_max_abs": round(reference.abs().max().item(), 5),
        "rel_l2": round((diff.norm() / reference.norm()).item(), 6),
        "min_row_cosine": round(cosine.min().item(), 6),
        "pcc": round(torch.corrcoef(torch.stack([got.flatten(), reference.flatten()]))[0, 1].item(), 6),
    }


def parse_multi(spec: str) -> list[int]:
    """``4x448`` -> four 448 images; ``448,1024`` -> one of each."""

    if "x" in spec:
        count, side = spec.split("x")
        return [int(side)] * int(count)
    return [int(value) for value in spec.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bf16", choices=sorted(DTYPES))
    parser.add_argument("--threads", type=int, default=0, help="torch intra-op threads (0 = leave torch's default)")
    parser.add_argument("--sizes", type=int, nargs="*", default=[448, 1024, 1792])
    parser.add_argument("--multi", nargs="*", default=[], help="multi-image requests, e.g. 4x448 or 448,1024")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--accuracy", action="store_true", help="compare against the FP32 reference at 448")
    parser.add_argument("--loop-seconds", type=float, default=0.0, help="repeat the first size for this long")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    started = time.perf_counter()
    tower = Qwen38HostVisionTower(args.device, DTYPES[args.dtype])
    load_s = time.perf_counter() - started
    result = {
        "device": args.device,
        "dtype": args.dtype,
        "threads": torch.get_num_threads(),
        "load_s": round(load_s, 2),
        "loadavg_start": os.getloadavg(),
        "runs": [],
    }
    if args.device.startswith("cuda"):
        result["gpu"] = torch.cuda.get_device_name(tower.device)
    if args.accuracy:
        result["accuracy"] = accuracy(tower)
        print(json.dumps(result["accuracy"]), flush=True)
    if args.loop_seconds:
        patches, grids, _ = request_inputs([args.sizes[0]])
        tower.features(patches, grids)
        loop = []
        deadline = time.perf_counter() + args.loop_seconds
        while time.perf_counter() < deadline:
            t0 = time.perf_counter()
            tower.features(patches, grids)
            loop.append((round(time.time(), 3), round(time.perf_counter() - t0, 4)))
            print(json.dumps({"loop": loop[-1]}), flush=True)
        result["loop"] = {"side": args.sizes[0], "samples": loop}
    else:
        for sides in [[side] for side in args.sizes] + [parse_multi(spec) for spec in args.multi]:
            record = bench(tower, sides, args.repeats)
            print(json.dumps(record), flush=True)
            result["runs"].append(record)
    result["loadavg_end"] = os.getloadavg()
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
