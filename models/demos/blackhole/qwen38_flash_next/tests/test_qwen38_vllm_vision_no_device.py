# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""VS5: image input through the vLLM adapter on the scripted chain (no device; vLLM only for the registration tests).

The plugin passes an image request's multimodal kwargs to ``prefill_forward`` as per-request lists of per-item
values (``pixel_values``, ``image_grid_thw``, ``mm_placeholder_offsets`` / ``_lengths``, ``mm_identifiers``); the fake
chain records the positions and features its chunk prefill receives; the encoder is a scripted stand-in that counts
tower calls.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next import mrope, vision_splice
from models.demos.blackhole.qwen38_flash_next.tests import test_qwen38_vllm_mtp_no_device as mtp_tests
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    FakeChain,
    decode,
    greedy_params,
    next_token,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vision_host as vision_host
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_vision as vllm_vision
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession

HAS_VLLM = importlib.util.find_spec("vllm") is not None
needs_vllm = pytest.mark.skipif(not HAS_VLLM, reason="vLLM is not installed (python_env)")

PAD = mrope.IMAGE_TOKEN_ID
START, END = mrope.VISION_START_TOKEN_ID, mrope.VISION_END_TOKEN_ID


class RecordingChain(FakeChain):
    """The fake chain, recording each chunk prefill's vision hooks (positions, feature rows)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.vision_calls: list[tuple[int, int, object, object]] = []

    def chunk_prefill(self, token_ids, *, start_position, **hooks):
        features = hooks.get("features")
        positions = hooks.get("positions")
        self.vision_calls.append((start_position, len(token_ids), positions, features))
        if features is not None:
            # the splice's contract: one feature row per pad of the chunk's ids
            pads = len(vision_splice.image_lanes(token_ids))
            assert int(features.shape[0]) == pads, (int(features.shape[0]), pads)
        return super().chunk_prefill(token_ids, start_position=start_position, **hooks)


class FakeEncoder:
    """The serving encoder's surface: features per image (a function of the patches), an identifier LRU."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.cache: dict[str, torch.Tensor] = {}
        self.device = "cpu"
        self.stats = SimpleNamespace(hits=0)

    def cached(self, identifier):
        return self.cache.get(identifier)

    def features(self, identifier, patches, grid_thw):
        self.calls.append(identifier)
        tokens = int(torch.as_tensor(grid_thw).prod().item()) // 4
        rows = patches[::4, :1].repeat(1, vllm_vision.FEATURE_DIM)[:tokens].to(torch.bfloat16)
        self.cache[identifier] = rows
        return rows


def text(length: int, seed: int = 0) -> list[int]:
    return [100 + (seed * 131 + index * 17) % 5000 for index in range(length)]


def image_item(grid=(1, 4, 6), seed=0):
    t, h, w = grid
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((t * h * w, vllm_vision.PATCH_DIM), generator=generator), torch.tensor(grid)


def image_prompt(grids, *, before=24, between=8, after=20, seed=0):
    """``text, <vs> pads <ve>, text ...`` with one run of merged-token pads per grid; the item kwargs."""

    ids = text(before, seed)
    items = []
    for index, grid in enumerate(grids):
        ids.append(START)
        start = len(ids)
        tokens = mrope.Qwen38ImageGrid(*grid).merged_tokens
        ids.extend([PAD] * tokens)
        ids.append(END)
        items.append((start, tokens, grid))
        if index + 1 < len(grids):
            ids.extend(text(between, seed + index + 1))
    ids.extend(text(after, seed + 7))
    return ids, items


def mm_kwargs(items, *, identifiers=None, seeds=None):
    pixels, grids, offsets, lengths = [], [], [], []
    for index, (start, tokens, grid) in enumerate(items):
        patches, grid_thw = image_item(grid, seed=(seeds or {}).get(index, index))
        pixels.append(patches)
        grids.append(grid_thw)
        offsets.append(start)
        lengths.append(tokens)
    names = identifiers or [f"img-{index}" for index in range(len(items))]
    return {
        "pixel_values": [pixels],
        "image_grid_thw": [grids],
        "mm_placeholder_offsets": [offsets],
        "mm_placeholder_lengths": [lengths],
        "mm_identifiers": [list(names)],
    }


def make_adapter(encoder=None, *, prefix_reuse=True):
    chain = RecordingChain()
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session, prefix_reuse=prefix_reuse)
    return vllm_adapter.Qwen38ForCausalLM(sequence, vision_encoder=encoder), chain


def prefill(adapter, ids, kwargs=None, params="greedy"):
    return adapter.prefill_forward(
        tokens=torch.tensor([list(ids)], dtype=torch.int64),
        start_pos=[0],
        prompt_lens=[len(ids)],
        empty_slots=[0],
        sampling_params=greedy_params() if params == "greedy" else params,
        **(kwargs or {}),
    )


def run(adapter, ids, kwargs, steps):
    """prefill + greedy decodes (the first carrying the rope deltas, as the plugin sends them)."""

    out, delta = prefill(adapter, ids, kwargs)
    tokens = [int(out.reshape(-1)[0])]
    while len(tokens) < steps:
        extra = {"rope_deltas_all_users": [int(delta[0])]} if len(tokens) == 1 else {"rope_deltas_all_users": None}
        out = decode(adapter, tokens[-1], len(ids) + len(tokens) - 1, sampling_params=greedy_params(), **extra)
        tokens.append(int(out.reshape(-1)[0]))
    adapter.release_request(0)
    return tokens, int(delta[0])


def fake_reference(ids, steps):
    history, out = list(ids), []
    for _ in range(steps):
        out.append(next_token(history))
        history.append(out[-1])
    return out


# -- request inputs ----------------------------------------------------------------------------------------------------


def test_no_device_vision_inputs_text_request_is_none() -> None:
    assert vllm_vision.vision_inputs(text(40), {}, FakeEncoder()) is None
    empty = {"pixel_values": [None], "image_grid_thw": [None], "mm_identifiers": [None]}
    assert vllm_vision.vision_inputs(text(40), empty, FakeEncoder()) is None


def test_no_device_vision_inputs_checks_the_pads_against_the_placeholders() -> None:
    ids, items = image_prompt([(1, 4, 6), (1, 2, 4)])
    inputs = vllm_vision.vision_inputs(ids, mm_kwargs(items), FakeEncoder())
    assert [(image.start, image.tokens) for image in inputs.images] == [(start, n) for start, n, _ in items]
    assert inputs.spans == tuple((s, s + n, f"img-{i}") for i, (s, n, _) in enumerate(items))
    expected = mrope.mrope_positions(ids, [mrope.Qwen38ImageGrid(*grid) for _, _, grid in items])
    assert torch.equal(inputs.positions.axes, expected.axes) and inputs.delta == expected.delta < 0


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda kw: kw["mm_placeholder_offsets"][0].__setitem__(0, 3), "placeholder"),
        (lambda kw: kw["mm_placeholder_lengths"][0].__setitem__(0, 5), "placeholder"),
        (lambda kw: kw["image_grid_thw"][0].__setitem__(0, torch.tensor([1, 4, 4])), "merged tokens"),
        (lambda kw: kw["pixel_values"][0].__setitem__(0, torch.zeros(5, 1536)), "pixel_values"),
        (lambda kw: kw["mm_identifiers"][0].append("extra"), "disagree"),
        (lambda kw: kw["image_grid_thw"][0].__setitem__(0, torch.tensor([1, 3, 8])), "multiple of 2"),
        (lambda kw: kw.__setitem__("pixel_values", [[None]]) or kw.__setitem__("mm_identifiers", [[None]]), "neither"),
    ],
)
def test_no_device_vision_inputs_refusals(mutate, message) -> None:
    ids, items = image_prompt([(1, 4, 6)])
    kwargs = mm_kwargs(items)
    mutate(kwargs)
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match=message):
        vllm_vision.vision_inputs(ids, kwargs, FakeEncoder())


def test_no_device_vision_inputs_refuses_pads_videos_off_and_an_image_at_the_end() -> None:
    ids, items = image_prompt([(1, 4, 6)])
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="no image"):
        vllm_vision.vision_inputs(ids, {}, FakeEncoder())
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="video"):
        vllm_vision.vision_inputs(ids + [mrope.VIDEO_TOKEN_ID], mm_kwargs(items), FakeEncoder())
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="off"):
        vllm_vision.vision_inputs(ids, mm_kwargs(items), None)
    two, items2 = image_prompt([(1, 4, 6)])
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="pad runs"):
        vllm_vision.vision_inputs(two, mm_kwargs(items2 + items2), FakeEncoder())
    tail, items3 = image_prompt([(1, 4, 6)], after=0)
    tail = tail[:-1]  # the prompt ends on its last pad
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="end with text"):
        vllm_vision.vision_inputs(tail, mm_kwargs(items3), FakeEncoder())


def test_no_device_vision_inputs_without_identifier_hashes_the_pixels() -> None:
    ids, items = image_prompt([(1, 4, 6)])
    kwargs = mm_kwargs(items)
    kwargs["mm_identifiers"] = [[None]]
    first = vllm_vision.vision_inputs(ids, kwargs, FakeEncoder())
    second = vllm_vision.vision_inputs(ids, kwargs, FakeEncoder())
    assert first.images[0].identifier.startswith("sha256:") and first.spans == second.spans


def test_no_device_settings_from_env() -> None:
    settings = vllm_vision.Qwen38VLLMVisionSettings.from_env({})
    assert (settings.device, settings.threads, settings.cache_bytes, settings.dump_dir) == ("auto", 24, 256 << 20, None)
    settings = vllm_vision.Qwen38VLLMVisionSettings.from_env(
        {"QWEN38_VLLM_VISION_DEVICE": "cpu", "QWEN38_VLLM_VISION_THREADS": "8", "QWEN38_VLLM_VISION_CACHE_MB": "0"}
    )
    assert (settings.device, settings.threads, settings.cache_bytes) == ("cpu", 8, 0)
    assert not vllm_vision.Qwen38VLLMVisionSettings.from_env({"QWEN38_VLLM_VISION_DEVICE": "off"}).enabled
    for environ in ({"QWEN38_VLLM_VISION_DEVICE": "gpu"}, {"QWEN38_VLLM_VISION_THREADS": "0"}):
        with pytest.raises(vllm_vision.Qwen38VLLMVisionError):
            vllm_vision.Qwen38VLLMVisionSettings.from_env(environ)
    encoder = vllm_vision.Qwen38VLLMVisionSettings.from_env({"QWEN38_VLLM_VISION_DEVICE": "cpu"}).encoder("/nowhere")
    assert isinstance(encoder, vision_host.Qwen38VisionEncoder) and not encoder.loaded
    assert vllm_vision.images_enabled({}) and not vllm_vision.images_enabled({"QWEN38_VLLM_VISION_DEVICE": "off"})


# -- the adapter --------------------------------------------------------------------------------------------------------


def test_no_device_image_prefill_splices_features_and_returns_the_rope_delta() -> None:
    encoder = FakeEncoder()
    adapter, chain = make_adapter(encoder)
    ids, items = image_prompt([(1, 4, 6), (1, 2, 4)])
    kwargs = mm_kwargs(items)
    tokens, delta = run(adapter, ids, kwargs, 6)
    expected = vllm_vision.vision_inputs(ids, mm_kwargs(items), FakeEncoder())
    assert delta == expected.delta < 0
    assert tokens == fake_reference(ids, 6)
    assert encoder.calls == ["img-0", "img-1"]
    ((start, length, positions, features),) = chain.vision_calls
    assert (start, length) == (0, len(ids) - 1)
    assert torch.equal(positions.axes, expected.positions.axes)
    want = torch.cat([encoder.cache["img-0"], encoder.cache["img-1"]])
    assert torch.equal(features, want)
    assert adapter.sequence.session.committed_vision == expected.spans


def test_no_device_text_prefill_returns_zero_delta_and_no_vision_hooks() -> None:
    adapter, chain = make_adapter(FakeEncoder())
    out, delta = prefill(adapter, text(40))
    assert int(delta[0]) == 0 and chain.vision_calls[0][2] is None and chain.vision_calls[0][3] is None


def test_no_device_decode_accepts_only_the_requests_rope_delta() -> None:
    adapter, _ = make_adapter(FakeEncoder())
    ids, items = image_prompt([(1, 4, 6)])
    out, delta = prefill(adapter, ids, mm_kwargs(items))
    delta = int(delta[0])
    token = int(out.reshape(-1)[0])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="rope deltas"):
        decode(adapter, token, len(ids), sampling_params=greedy_params(), rope_deltas_all_users=[0])
    adapter2, _ = make_adapter(FakeEncoder())
    prefill(adapter2, ids, mm_kwargs(items))
    decode(adapter2, token, len(ids), sampling_params=greedy_params(), rope_deltas_all_users=torch.tensor([delta]))


def test_no_device_continuation_with_the_image_in_history_reuses_and_skips_the_tower() -> None:
    encoder = FakeEncoder()
    adapter, chain = make_adapter(encoder)
    ids, items = image_prompt([(1, 4, 6)])
    first, delta = run(adapter, ids, mm_kwargs(items), 5)
    follow = ids + first + text(30, seed=9)  # the history with the answer, then the next turn
    second, delta2 = run(adapter, follow, mm_kwargs(items), 4)
    assert delta2 == delta and second == fake_reference(follow, 4)
    assert encoder.calls == ["img-0"]  # the tower ran once
    record = adapter.sequence.last_prefill
    assert record.reuse == "extends" and record.prefix_reused == len(ids) + len(first) - 1
    start, length, positions, features = chain.vision_calls[-1]
    assert start >= len(ids) and int(features.shape[0]) == 0 and positions.length == len(follow)


def test_no_device_same_pads_different_image_resets() -> None:
    encoder = FakeEncoder()
    adapter, chain = make_adapter(encoder)
    ids, items = image_prompt([(1, 4, 6)])
    first, _ = run(adapter, ids, mm_kwargs(items), 3)
    follow = ids + first + text(30, seed=9)
    run(adapter, follow, mm_kwargs(items, identifiers=["img-other"], seeds={0: 5}), 3)
    assert adapter.sequence.last_prefill.reuse == "reset" and encoder.calls == ["img-0", "img-other"]


def test_no_device_a_new_image_in_short_one_row_steps_resets() -> None:
    encoder = FakeEncoder()
    adapter, chain = make_adapter(encoder)
    ids, items = image_prompt([(1, 2, 4)])
    first, _ = run(adapter, ids, mm_kwargs(items), 2)
    # a short continuation carrying a second (2-pad) image: fewer rows than the chunk minimum, so its pads would be
    # 1-row steps: the prefill starts over through the chunk driver
    follow = ids + first + text(3, seed=4) + [START, PAD, PAD, END] + text(5, seed=5)
    runs = vision_splice.image_spans(follow)
    items2 = [(start, stop - start, (1, 2, 4)) for start, stop in runs]
    tokens, _ = run(adapter, follow, mm_kwargs(items2), 2)
    assert adapter.sequence.last_prefill.reuse == "reset" and tokens == fake_reference(follow, 2)
    assert chain.vision_calls[-1][:2] == (0, len(follow) - 1)
    # a long enough continuation with a new image extends (the pads go through the chunk driver)
    longer = follow + tokens + text(40, seed=6) + [START, PAD, PAD, END] + text(20, seed=7)
    runs = vision_splice.image_spans(longer)
    items3 = [(start, stop - start, (1, 2, 4)) for start, stop in runs]
    run(adapter, longer, mm_kwargs(items3), 2)
    assert adapter.sequence.last_prefill.reuse == "extends"
    assert int(chain.vision_calls[-1][3].shape[0]) == 2  # only the new image's features


def test_no_device_image_request_with_vision_off_is_refused() -> None:
    adapter, _ = make_adapter(None)
    ids, items = image_prompt([(1, 4, 6)])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="off"):
        prefill(adapter, ids, mm_kwargs(items))
    tokens, delta = run(adapter, text(40), {}, 3)  # text still serves
    assert delta == 0


def test_no_device_vision_dump_saves_the_request(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(vllm_vision.VISION_DUMP_VARIABLE, str(tmp_path))
    encoder = FakeEncoder()
    adapter, _ = make_adapter(encoder)
    ids, items = image_prompt([(1, 4, 6)])
    run(adapter, ids, mm_kwargs(items), 2)
    (path,) = sorted(tmp_path.glob("request-*.pt"))
    saved = torch.load(path)
    assert saved["token_ids"] == ids and saved["identifiers"] == ["img-0"] and saved["grids"] == [(1, 4, 6)]
    assert torch.equal(saved["features"][0], encoder.cache["img-0"]) and saved["record"]["prefix_reused"] == 0


# -- the MTP class -------------------------------------------------------------------------------------------------------


@pytest.fixture
def _spec(monkeypatch):
    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: mtp_tests.plugin_spec)


def test_no_device_mtp_class_image_prompt_and_rope_deltas(_spec) -> None:
    chain = mtp_tests.FakeMTPChain()
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    encoder = FakeEncoder()
    adapter = mtp_adapter.Qwen38MTPForCausalLM(sequence, vision_encoder=encoder)
    ids, items = image_prompt([(1, 4, 6)])
    out, delta = prefill(adapter, ids, mm_kwargs(items))
    delta = int(delta[0])
    assert delta < 0 and encoder.calls == ["img-0"]
    token = int(out.reshape(-1)[0])
    assert token == next_token(ids)
    # the ordinary decode that enters the pass loop carries the request's delta
    out = decode(adapter, token, len(ids), sampling_params=greedy_params(), rope_deltas_all_users=[delta])
    K = mtp_tests.K
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="rope deltas"):
        adapter.decode_forward(
            tokens=torch.tensor([[int(out[0, 0])] + [-1] * K], dtype=torch.int32),
            start_pos=torch.tensor([[len(ids) + 1] + [-1] * K], dtype=torch.int32),
            num_valid_drafts=torch.tensor([0], dtype=torch.int32),
            accepted_counts=torch.tensor([1], dtype=torch.int32),
            spec_mode="argmax_ids",
            sampling_params=greedy_params(),
            reload_inputs=True,
            rope_deltas_all_users=[delta - 1],
        )


# -- vLLM registration ---------------------------------------------------------------------------------------------------


def test_no_device_placeholder_and_pixel_cap_rules() -> None:
    assert vllm_vision.get_placeholder_str("image", 0) == "<|vision_start|><|image_pad|><|vision_end|>"
    with pytest.raises(ValueError):
        vllm_vision.get_placeholder_str("video", 0)
    assert not vllm_vision._explicit_pixel_cap({})
    assert vllm_vision._explicit_pixel_cap({"max_pixels": 1})
    assert vllm_vision._explicit_pixel_cap({"size": {"longest_edge": 1}})
    assert vllm_vision._explicit_pixel_cap({"images_kwargs": {"max_pixels": 1}})
    assert vllm_vision.DEFAULT_MAX_PIXELS == 1792 * 1792 and vllm_vision.DEFAULT_IMAGE_LIMIT == 4


@needs_vllm
def test_no_device_registered_class_is_multimodal() -> None:
    from vllm.model_executor.models.interfaces import supports_multimodal

    cls = vllm_adapter.Qwen38ForCausalLM
    assert supports_multimodal(cls) and supports_multimodal(mtp_adapter.Qwen38MTPForCausalLM)
    assert cls.get_placeholder_str("image", 0) == vllm_vision.IMAGE_PLACEHOLDER
    factories = cls._processor_factory
    assert factories.info.__name__ == "Qwen38ProcessingInfo"


class _Limits(dict):
    pass


def _fake_info(
    limit_per_prompt,
    mm_processor_kwargs=None,
    language_model_only=False,
    checkpoint="/nonexistent",
    trust_remote_code=False,
):
    from vllm.config.multimodal import MultiModalConfig

    info_cls = vllm_adapter.Qwen38ForCausalLM._processor_factory.info
    mm_config = MultiModalConfig(
        limit_per_prompt=limit_per_prompt,
        mm_processor_kwargs=mm_processor_kwargs,
        language_model_only=language_model_only,
    )
    seen = {}

    class Ctx:
        model_config = SimpleNamespace(model=str(checkpoint), trust_remote_code=trust_remote_code)
        tokenizer = "served-tokenizer"

        def get_mm_config(self):
            return mm_config

        def get_merged_mm_kwargs(self, kwargs, modality=None):
            return mm_config.merge_mm_processor_kwargs(kwargs)

        def get_hf_processor(self, typ=None, /, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(kwargs=kwargs)

    info = info_cls.__new__(info_cls)
    info.ctx = Ctx()
    return info, seen


@needs_vllm
def test_no_device_default_caps_and_their_overrides(monkeypatch) -> None:
    monkeypatch.delenv(vllm_vision.VISION_DEVICE_VARIABLE, raising=False)
    info, seen = _fake_info({})
    assert info.allowed_mm_limits == {"image": 4, "video": 0}
    info.get_hf_processor()
    assert seen == {"max_pixels": 1792 * 1792}
    info, seen = _fake_info({"image": 7}, {"max_pixels": 1024 * 1024})
    assert info.allowed_mm_limits["image"] == 7
    info.get_hf_processor()
    assert "max_pixels" not in seen  # the configured value reaches the processor through the context's merge
    info, seen = _fake_info({}, None)
    info.get_hf_processor(size={"longest_edge": 10})
    assert seen == {"size": {"longest_edge": 10}}
    monkeypatch.setenv(vllm_vision.VISION_DEVICE_VARIABLE, "off")
    info, _ = _fake_info({})
    assert info.get_supported_mm_limits() == {"image": 0, "video": 0} and info.allowed_mm_limits["image"] == 0


def test_no_device_processor_names_checkpoint_code(tmp_path) -> None:
    assert not vllm_vision.processor_names_checkpoint_code(tmp_path / "missing")
    (tmp_path / "preprocessor_config.json").write_text('{"image_processor_type": "Qwen2VLImageProcessorFast"}')
    (tmp_path / "tokenizer_config.json").write_text("not json")
    assert not vllm_vision.processor_names_checkpoint_code(tmp_path)
    (tmp_path / "processor_config.json").write_text('{"auto_map": {"AutoProcessor": "processing_x.XProcessor"}}')
    assert vllm_vision.processor_names_checkpoint_code(tmp_path)


@needs_vllm
def test_no_device_a_checkpoint_with_its_own_processor_code_gets_the_stock_processor(tmp_path, monkeypatch) -> None:
    """Such a checkpoint's processor is built from stock parts and the served tokenizer with the default pixel cap;
    with --trust-remote-code (or a checkpoint without code) the context loads it as before."""

    monkeypatch.delenv(vllm_vision.VISION_DEVICE_VARIABLE, raising=False)
    (tmp_path / "processor_config.json").write_text('{"auto_map": {"AutoProcessor": "processing_x.XProcessor"}}')
    built = []
    monkeypatch.setattr(
        vllm_vision,
        "stock_hf_processor",
        lambda checkpoint, tokenizer, **kwargs: built.append((checkpoint, tokenizer, kwargs)),
    )
    info, seen = _fake_info({}, checkpoint=tmp_path)
    info.get_hf_processor()
    # the context's merged mm kwargs (the configured ones, and the pixel cap), as the context's own load gets them
    merged = info.ctx.get_merged_mm_kwargs({"max_pixels": 1792 * 1792})
    assert built == [(str(tmp_path), "served-tokenizer", merged)] and not seen
    info, seen = _fake_info({}, {"max_pixels": 1024 * 1024}, checkpoint=tmp_path)
    info.get_hf_processor()
    assert built[-1][2] == info.ctx.get_merged_mm_kwargs({}) and built[-1][2]["max_pixels"] == 1024 * 1024
    built.clear()
    info, seen = _fake_info({}, checkpoint=tmp_path, trust_remote_code=True)
    info.get_hf_processor()
    assert not built and seen == {"max_pixels": 1792 * 1792}


SECOND_CHECKPOINT = vllm_adapter.Path("/data/models/Qwen4-35B-A3B")


@pytest.mark.skipif(
    not (SECOND_CHECKPOINT / "tokenizer-compat" / "tokenizer.json").is_file()
    or importlib.util.find_spec("transformers.models.qwen3_vl") is None,
    reason="needs the second model's checkpoint and Transformers' Qwen3-VL",
)
def test_no_device_the_second_checkpoint_stock_processor_runs_no_checkpoint_code() -> None:
    from PIL import Image
    from transformers import AutoTokenizer

    assert vllm_vision.processor_names_checkpoint_code(SECOND_CHECKPOINT)
    tokenizer = AutoTokenizer.from_pretrained(str(SECOND_CHECKPOINT / "tokenizer-compat"))
    processor = vllm_vision.stock_hf_processor(SECOND_CHECKPOINT, tokenizer, max_pixels=vllm_vision.DEFAULT_MAX_PIXELS)
    assert processor is vllm_vision.stock_hf_processor(
        SECOND_CHECKPOINT, tokenizer, max_pixels=vllm_vision.DEFAULT_MAX_PIXELS
    )
    assert processor.tokenizer is tokenizer and processor.image_token == "<|image_pad|>"
    assert processor.image_token_id == tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert processor.image_processor.size["longest_edge"] == vllm_vision.DEFAULT_MAX_PIXELS
    out = processor(
        text=[vllm_vision.IMAGE_PLACEHOLDER + "hi"], images=[Image.new("RGB", (640, 480))], return_tensors="pt"
    )
    grid = out["image_grid_thw"].tolist()
    assert grid == [[1, 30, 40]]
    pads = int((out["input_ids"] == processor.image_token_id).sum())
    assert pads == 30 * 40 // 4 and out["pixel_values"].shape == (30 * 40, vllm_vision.PATCH_DIM)


# -- VS4: the chain's untracked streamed scope stays off for image prompts ----------------------------------------------


def test_no_device_untracked_scope_is_off_for_feature_rows(monkeypatch) -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as chat_session

    monkeypatch.setattr(chat_session, "TRACE_ALLOC_TRACKING", True)
    chain = SimpleNamespace(
        prefill_runner=SimpleNamespace(min_rows=256),
        streamed_prefill_tracked=False,
        trace_ids=lambda: [1],
        mesh="mesh",
    )
    scope = chat_session.Qwen38TracedChain.untracked_prefill_scope
    assert scope(chain, list(range(512)), 0).enabled
    assert scope(chain, list(range(512)), 0, features=torch.zeros((0, 2560), dtype=torch.bfloat16)).enabled
    assert not scope(chain, list(range(512)), 0, features=torch.zeros((3, 2560), dtype=torch.bfloat16)).enabled
    assert not scope(chain, list(range(100)), 0).enabled


def test_no_device_the_run_wrapper_defaults_to_the_cuda_venv() -> None:
    wrapper = (vllm_adapter.Path(vllm_adapter.__file__)).with_name("qwen38_vllm_serve.sh").read_text()
    assert 'venv="${QWEN38_VLLM_VENV:-/data/venvs/vllm-q38fn-cuda}"' in wrapper
    assert "QWEN38_VLLM_VISION_DEVICE" in wrapper and "--limit-mm-per-prompt" in wrapper


@needs_vllm
def test_no_device_host_top_k_top_p_stays_on_pytorch_with_triton_installed(monkeypatch) -> None:
    """The CUDA venv has Triton: vLLM's ``apply_top_k_top_p`` must still filter the plugin's host logits on its
    PyTorch path (the Triton path asked the TT platform for ``num_compute_units`` and killed the EngineCore)."""

    from vllm.v1.sample.ops import topk_topp_sampler

    assert topk_topp_sampler.HAS_TRITON is False  # cleared when the adapter module was imported (if it was set)
    monkeypatch.setattr(topk_topp_sampler, "HAS_TRITON", True)
    assert vllm_adapter.host_top_k_top_p_without_triton() is True
    assert topk_topp_sampler.HAS_TRITON is False
    assert vllm_adapter.host_top_k_top_p_without_triton() is False  # idempotent

    generator = torch.Generator().manual_seed(0)
    logits = torch.randn((2, 4096), generator=generator)
    k, p = torch.tensor([20, 5]), torch.tensor([0.95, 0.8])
    expected = topk_topp_sampler.apply_top_k_top_p_pytorch(logits.clone(), k, p)
    got = topk_topp_sampler.apply_top_k_top_p(logits.clone(), k, p)
    assert torch.equal(got, expected)
    assert int(torch.isfinite(got[0]).sum()) <= 20 and int(torch.isfinite(got[1]).sum()) <= 5
