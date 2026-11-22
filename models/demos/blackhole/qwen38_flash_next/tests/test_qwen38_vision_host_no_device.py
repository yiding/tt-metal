# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The serving host tower (VS2, ``tools/qwen38_vision_host.py``) without a device: the device setting, the lazy
load, the per-call CPU threads, the feature LRU, and a tiny random-weight Transformers tower against the FP32
reference (``vision_reference.VisionTowerReference``). The tower comparison needs Transformers with ``qwen4_exp``
(the vLLM venvs' 5.16.1; python_env's 5.12.1 skips it)."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next import vision_reference as ref
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vision_host as host

HAS_QWEN4_EXP = importlib.util.find_spec("transformers.models.qwen4_exp") is not None
needs_qwen4_exp = pytest.mark.skipif(not HAS_QWEN4_EXP, reason="Transformers without qwen4_exp (python_env 5.12.1)")

# Tiny but every structural choice of the release: 2 merge, 2 frames, 16-px patches, a square position table.
TINY = ref.VisionTowerConfig(
    depth=2,
    hidden_size=64,
    num_heads=4,
    intermediate_size=96,
    num_position_embeddings=16,
    out_hidden_size=40,
)


def tiny_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, shape in ref.vision_tensor_shapes(TINY).items():
        scale = 1.0 if name.endswith("norm1.weight") or name.endswith("norm2.weight") or "norm.weight" in name else 0.1
        tensor = torch.randn(shape, generator=generator) * scale
        if "norm" in name and name.endswith(".weight"):
            tensor = 1.0 + 0.1 * torch.randn(shape, generator=generator)
        state[name] = tensor
    return state


def tiny_inputs(grids: list[tuple[int, int, int]], seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    count = sum(t * h * w for t, h, w in grids)
    return torch.rand((count, TINY.patch_dim), generator=generator) * 2 - 1, torch.tensor(grids, dtype=torch.long)


# -- device setting --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, parsed",
    [
        (None, "auto"),
        ("", "auto"),
        ("AUTO", "auto"),
        ("cuda", "cuda"),
        ("cuda:1", "cuda:1"),
        ("cpu", "cpu"),
        ("off", "off"),
    ],
)
def test_parse_vision_device_no_device(value, parsed):
    assert host.parse_vision_device(value) == parsed


@pytest.mark.parametrize("value", ["gpu", "cuda:x", "tt", "1"])
def test_parse_vision_device_refuses_no_device(value):
    with pytest.raises(host.Qwen38VisionEncoderError, match="auto|cuda|cpu|off"):
        host.parse_vision_device(value)


def test_resolve_vision_device_no_device():
    yes, no = (lambda: True), (lambda: False)
    assert host.resolve_vision_device("auto", cuda_available=yes) == "cuda"
    assert host.resolve_vision_device("auto", cuda_available=no) == "cpu"
    assert host.resolve_vision_device("cpu", cuda_available=yes) == "cpu"
    assert host.resolve_vision_device("cuda:0", cuda_available=yes) == "cuda:0"
    assert host.resolve_vision_device("off", cuda_available=yes) is None
    with pytest.raises(host.Qwen38VisionEncoderError, match="no CUDA device"):
        host.resolve_vision_device("cuda", cuda_available=no)


# -- the serving encoder with a fake tower ---------------------------------------------------------------------------


class FakeTower:
    """Features = the first ``2560`` patch columns of each merge group's first patch (deterministic), records the
    torch thread count seen during each call."""

    def __init__(self, device, dtype):
        self.device, self.dtype = device, dtype
        self.calls = 0
        self.threads_seen = []

    def features(self, patches, grid_thw):
        self.calls += 1
        self.threads_seen.append(torch.get_num_threads())
        tokens = int(grid_thw.prod().item()) // 4
        return patches[::4, :1].repeat(1, 2560)[:tokens].to(torch.bfloat16)


def make_encoder(setting="cpu", **kwargs):
    built = []

    def factory(device, dtype):
        built.append(FakeTower(device, dtype))
        return built[-1]

    encoder = host.Qwen38VisionEncoder(
        setting, tower_factory=factory, cuda_available=kwargs.pop("cuda_available", lambda: False), **kwargs
    )
    return encoder, built


def image(grid=(1, 4, 4), seed=0):
    patches, grids = tiny_inputs([grid], seed)
    return patches, grids


def test_encoder_loads_lazily_and_caches_by_identifier_no_device():
    encoder, built = make_encoder("auto")
    assert not encoder.loaded and built == []
    patches, grid = image()
    first = encoder.features("img-a", patches, grid)
    assert encoder.loaded and encoder.device == "cpu" and len(built) == 1
    assert built[0].dtype == torch.bfloat16
    assert first.dtype == torch.bfloat16 and tuple(first.shape) == (4, 2560)
    again = encoder.features("img-a", patches, grid)
    assert again is first and built[0].calls == 1
    encoder.features(None, patches, grid)  # no identifier: never cached
    encoder.features(None, patches, grid)
    assert built[0].calls == 3 and len(built) == 1
    assert (encoder.stats.images, encoder.stats.hits, encoder.stats.tower_calls) == (4, 1, 3)


def test_encoder_auto_prefers_cuda_no_device():
    encoder, built = make_encoder("auto", cuda_available=lambda: True)
    encoder.features("a", *image())
    assert encoder.device == "cuda" and built[0].device == "cuda"


def test_encoder_lru_is_bounded_in_bytes_no_device():
    per_image = 4 * 2560 * 2
    encoder, built = make_encoder("cpu", cache_bytes=2 * per_image)
    patches, grid = image()
    for name in ("a", "b", "c"):
        encoder.features(name, patches, grid)
    assert list(encoder.cache) == ["b", "c"] and encoder.cached_bytes == 2 * per_image
    encoder.features("b", patches, grid)  # a hit refreshes b
    encoder.features("d", patches, grid)
    assert list(encoder.cache) == ["b", "d"]
    assert built[0].calls == 4
    small, _ = make_encoder("cpu", cache_bytes=per_image - 1)  # an item larger than the cache is not kept
    small.features("a", patches, grid)
    assert small.cached("a") is None and small.cached_bytes == 0


def test_encoder_sets_cpu_threads_for_the_call_and_restores_no_device():
    before = torch.get_num_threads()
    wanted = 3 if before != 3 else 2
    encoder, built = make_encoder("cpu", threads=wanted)
    encoder.features(None, *image())
    assert built[0].threads_seen == [wanted] and torch.get_num_threads() == before


def test_encoder_restores_threads_after_a_failing_call_no_device():
    before = torch.get_num_threads()

    class Failing(FakeTower):
        def features(self, patches, grid_thw):
            raise RuntimeError("tower failed")

    encoder = host.Qwen38VisionEncoder("cpu", threads=before + 1, tower_factory=Failing)
    with pytest.raises(RuntimeError, match="tower failed"):
        encoder.features(None, *image())
    assert torch.get_num_threads() == before


def test_encoder_leaves_threads_alone_on_cuda_no_device():
    before = torch.get_num_threads()
    encoder, built = make_encoder("cuda", threads=before + 5, cuda_available=lambda: True)
    encoder.features(None, *image())
    assert built[0].threads_seen == [before]


def test_encoder_refusals_no_device():
    encoder, _ = make_encoder("off")
    assert not encoder.enabled
    with pytest.raises(host.Qwen38VisionEncoderError, match="off"):
        encoder.features("a", *image())
    encoder, _ = make_encoder("cpu")
    patches, grid = image()
    with pytest.raises(host.Qwen38VisionEncoderError, match="pixel patches"):
        encoder.features("a", patches[:-1], grid)
    with pytest.raises(host.Qwen38VisionEncoderError, match="one image per call"):
        encoder.features("a", torch.cat([patches, patches]), torch.cat([grid, grid]))
    with pytest.raises(host.Qwen38VisionEncoderError, match="threads"):
        host.Qwen38VisionEncoder("cpu", threads=0)
    with pytest.raises(host.Qwen38VisionEncoderError, match="cuda"):
        make_encoder("cuda", cuda_available=lambda: False)[0].features("a", *image())


# -- a tiny random-weight Transformers tower against the FP32 reference ------------------------------------------------


def tiny_tower(dtype):
    state = tiny_state_dict()
    return host.Qwen38HostVisionTower(
        "cpu", dtype, vision_config=host.hf_vision_config(TINY), state_dict=state
    ), ref.VisionTowerReference(state, TINY)


def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()


@needs_qwen4_exp
@pytest.mark.parametrize("grids", [[(1, 4, 6)], [(1, 4, 4), (1, 2, 6)], [(2, 4, 4)]], ids=["one", "two", "frames"])
def test_tiny_tower_fp32_matches_the_reference_no_device(grids):
    tower, reference = tiny_tower(torch.float32)
    patches, grid = tiny_inputs(grids)
    expected = reference.forward(patches, grid)
    got = tower.model(patches, grid).pooler_output  # the FP32 output before the serving BF16 cast
    assert tuple(got.shape) == tuple(expected.shape) == (ref.merged_token_count(grid, TINY), TINY.out_hidden_size)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


@needs_qwen4_exp
def test_tiny_tower_bf16_through_the_encoder_no_device():
    state = tiny_state_dict()
    reference = ref.VisionTowerReference(state, TINY)

    def factory(device, dtype):
        return host.Qwen38HostVisionTower(device, dtype, vision_config=host.hf_vision_config(TINY), state_dict=state)

    encoder = host.Qwen38VisionEncoder("cpu", threads=2, tower_factory=factory)
    grids = [(1, 4, 6), (1, 2, 4)]
    patches, grid = tiny_inputs(grids)
    split = grids[0][0] * grids[0][1] * grids[0][2]
    per_image = encoder.encode([("a", patches[:split], grid[:1]), ("b", patches[split:], grid[1:])])
    expected = reference.forward(patches, grid)
    got = torch.cat(per_image)
    assert got.dtype == torch.bfloat16 and tuple(got.shape) == tuple(expected.shape)
    assert pcc(got, expected) > 0.999
    # one image at a time is the batched forward's per-image rows (attention is segmented per image)
    batched = reference.forward(patches[:split], grid[:1])
    assert pcc(per_image[0], batched) > 0.999
