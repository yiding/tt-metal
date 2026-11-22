# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The vision tower on a host torch device (CPU or CUDA) and its benchmark (VS1 survey prototype).

The tower is Transformers' ``Qwen4ExpVisionModel`` (SDPA attention, per-image segments) with the checkpoint's 333
``model.visual.*`` tensors. Its input is the port's preprocessing (``vision_reference.preprocess_image``: the
processor's resize, normalization and patch order) and its output the ``[N, 2560]`` BF16 feature rows the chain's
splice takes (``vision_splice.Qwen38VisionPrompt.features``), so it can stand in for the TP4 device tower.

Benchmark::

    python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_vision_host \
        --device cpu --dtype bf16 --threads 24 --sizes 448 1024 1792 --multi 4x448 --repeats 3 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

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


class Qwen38HostVisionTower:
    """Transformers' vision tower on ``device`` in ``dtype``: patches + grid -> ``[N/4, 2560]`` BF16 on the CPU."""

    def __init__(self, device: str = "cpu", dtype: torch.dtype = torch.bfloat16, root: str | Path = CHECKPOINT):
        from transformers import AutoConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

        config = AutoConfig.from_pretrained(str(root)).vision_config
        config._attn_implementation = "sdpa"
        self.config = ref.VisionTowerConfig.from_checkpoint(root)
        self.device = torch.device(device)
        self.dtype = dtype
        model = Qwen4ExpVisionModel(config)  # on the CPU: its rotary buffer is computed in __init__
        model.load_state_dict(vision_state_dict(root), strict=True)
        self.model = model.to(device=self.device, dtype=dtype).eval()

    @torch.inference_mode()
    def features(self, patches: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """``[N, 1536]`` FP32 host patches, ``[images, 3]`` grids -> ``[N/4, 2560]`` BF16 host features."""

        hidden = patches.to(device=self.device, dtype=self.dtype, non_blocking=True)
        out = self.model(hidden, grid_thw.to(self.device)).pooler_output
        return out.to(torch.bfloat16).cpu()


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
