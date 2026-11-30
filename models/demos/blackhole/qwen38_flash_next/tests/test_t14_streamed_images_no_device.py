# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""T14 / T15: image prompts on the layer-major streamed prefill without a device.

Every pass gets the feature rows of its own real rows' image pads (in prompt order, none for a text pass), its form's
feature rows are written with them right before its embedding, and the MTP layer's rows get the features of the
tokens one position ahead; the runner streams image prompts from the cutoff with ``stream_images`` on (T15: the
default; ``QWEN38_STREAMED_IMAGES=0`` keeps VS4's chunk driver). A prompt prefilled in pieces at pass boundaries
(``window=``, the interleave's split) gets exactly the unsplit prompt's per-pass and MTP features, including a piece
that stops inside an image (its following pad's row comes last). Fixtures are the streamed prefill suite's fakes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next import mrope
from models.demos.blackhole.qwen38_flash_next.tests import test_streamed_prefill_no_device as base
from models.demos.blackhole.qwen38_flash_next.tests.test_streamed_prefill_no_device import (  # noqa: F401 (fixture)
    CHUNK_ROWS,
    FAKE_COSTS,
    LAYERS,
    LONG_CHUNK_ROWS,
    FakeMTPExtension,
    _MTPNamespace,
    chunk_states,
    make_streamer,
    setup,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_prefill_driver as driver_module
from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as streamed_module

PAD = mrope.IMAGE_TOKEN_ID


class ImageModel(base.FakeModel):
    """The fake model with the splice's host side: features per pass recorded, feature-row writes logged."""

    def __init__(self, world) -> None:
        super().__init__(world)
        self.prepared: list[tuple] = []
        self.feature_writes: list = []

    def prepare_chunk_inputs(self, chunk_state, tokens, *, ple_context, positions=None, features=None, **extra):
        inputs = super().prepare_chunk_inputs(chunk_state, tokens, ple_context=ple_context, positions=positions)
        pads = sum(1 for token in tokens if token == PAD)
        assert (0 if features is None else int(features.shape[0])) == pads
        self.prepared.append((tuple(tokens), features))
        inputs.feature_rows = None if features is None else ("host-features", len(self.prepared) - 1)
        return inputs

    def write_chunk_feature_rows(self, features, host):
        self.feature_writes.append((features.tensor, host))


class ImageMTPExtension(FakeMTPExtension):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.features: list = []

    def _record(self, tokens, features):
        pads = sum(1 for token in tokens if token == PAD)
        assert (0 if features is None else int(features.shape[0])) == pads
        self.features.append(features)

    def write_whole_slab_tokens(self, model, slab_state, tokens, features=None):
        self._record(tokens, features)
        super().write_whole_slab_tokens(model, slab_state, tokens)

    def write_tokens(self, model, tokens, features=None):
        self._record(tokens, features)
        super().write_tokens(model, tokens)

    def write_slab_tokens(self, model, tokens, features=None):
        self._record(tokens, features)
        super().write_slab_tokens(model, tokens)


def image_prompt(count: int, spans: list[tuple[int, int]]) -> tuple[list[int], torch.Tensor, object]:
    """``count`` ids with image pads at ``spans`` (start, pads), each wrapped in its markers; features numbered by
    pad; plain rotary positions (the fake model ignores their values)."""

    tokens = list(range(1000, 1000 + count))
    for start, pads in spans:
        tokens[start - 1] = mrope.VISION_START_TOKEN_ID
        tokens[start : start + pads] = [PAD] * pads
        tokens[start + pads] = mrope.VISION_END_TOKEN_ID
    total = sum(1 for token in tokens if token == PAD)
    ids = torch.arange(total)
    features = torch.zeros((total, 2560), dtype=torch.bfloat16)  # pad i: (i // 64, i % 64), exact in BF16
    features[:, 0] = (ids // 64).to(torch.bfloat16)
    features[:, 1] = (ids % 64).to(torch.bfloat16)
    positions = SimpleNamespace(length=count, rows=None, shift_at=lambda position: 0)
    return tokens, features, positions


def feature_ids(rows) -> list[int]:
    if rows is None:
        return []
    return [int(high) * 64 + int(low) for high, low in rows[:, :2].float().tolist()]


@pytest.fixture
def plain_positions(monkeypatch):
    monkeypatch.setattr(
        driver_module.Qwen38ChunkPrefill,
        "_chunk_positions",
        staticmethod(lambda positions, start, rows: ("positions", start, len(rows))),
    )


@pytest.mark.parametrize("whole", (False, True))
@pytest.mark.parametrize("costs", (None, FAKE_COSTS))
@pytest.mark.parametrize(
    "count,spans",
    (
        (300, [(40, 100)]),  # one image across the 128 / 256-row passes
        (1000, [(5, 300), (500, 260)]),  # two images, the second crossing a pass boundary
        (95, [(1, 60)]),  # pads from row 1 (the MTP rows one ahead start inside the image)
        (600, [(0 + 1, 250)]),
    ),
)
def test_each_pass_gets_its_pads_features_and_the_mtp_rows_those_one_ahead(
    monkeypatch, setup, plain_positions, count, spans, costs, whole
) -> None:
    fake, world, _model = setup
    model = ImageModel(world)
    streamer, resident = make_streamer(monkeypatch, fake, tuple(range(0, LAYERS, 3)))
    short, long, slab = chunk_states()
    log: list = []
    mtp_layer = SimpleNamespace(namespace=_MTPNamespace.MTP, layer_index=0, expert_streamer="owner")
    mtp = ImageMTPExtension(CHUNK_ROWS, mtp_layer, log)
    long_mtp = ImageMTPExtension(LONG_CHUNK_ROWS, mtp_layer, log, slab_rows=256, whole_rows=(256,) if whole else ())
    tokens, features, positions = image_prompt(count, spans)
    following = 77
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, mtp=mtp, long_mtp=long_mtp,
        pass_costs=costs, images=True,
    )
    result = prefill.run(
        tokens, start_position=0, ple_context=None, following_token=following, positions=positions, features=features
    )
    assert result.position == count
    passes = streamed_module.plan_passes(
        tokens, 0, chunk_state=short, long_chunk_state=long, slab_state=slab, pass_costs=costs,
        context_end=model.allocated_context,
    )
    # every pass's tokens and the features of its real rows' pads, in prompt order: together all the features once
    assert [prepared[0] for prepared in model.prepared] == [item.tokens for item in passes]
    got = [feature_ids(prepared[1]) for prepared in model.prepared]
    pads_before = streamed_module._pad_prefix(tokens)
    for item, ids in zip(passes, got):
        assert ids == list(range(pads_before[item.start], pads_before[item.start + item.real_rows]))
    assert sum(got, []) == list(range(int(features.shape[0])))
    # each pass's form gets its host feature rows (an image pass) or None (text: the clean image when dirty)
    assert [host for _form, host in model.feature_writes] == [
        None if prepared[1] is None else ("host-features", index) for index, prepared in enumerate(model.prepared)
    ]
    assert [form for form, _host in model.feature_writes] == [f"features-{item.rows}" for item in passes]
    # the MTP rows: the features of the tokens one ahead (the prompt shifted by one, then the following token)
    ahead = tokens[1:] + [following]
    ahead_before = streamed_module._pad_prefix(ahead)
    first = int(tokens[0] == PAD)
    writes = mtp.features + long_mtp.features
    assert len(writes) == len(passes)
    order = [entry for entry in log if entry[0] in ("mtp-rows", "mtp-slab", "mtp-whole")]
    assert len(order) == len(passes)
    mtp_ids = []
    for item in passes:
        expected = list(range(first + ahead_before[item.start], first + ahead_before[item.start + item.real_rows]))
        mtp_ids.append(expected)
    collected = sorted((feature_ids(rows) for rows in writes), key=lambda ids: ids[:1] or [-1])
    assert sorted(mtp_ids, key=lambda ids: ids[:1] or [-1]) == collected
    assert sum(mtp_ids, []) == list(range(first, int(features.shape[0])))


def test_text_prompts_write_no_feature_rows(monkeypatch, setup) -> None:
    fake, world, _model = setup
    model = ImageModel(world)
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, slab = chunk_states()
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, images=True,
    )
    prefill.run(list(range(1000, 1300)), start_position=0, ple_context=None)
    assert model.feature_writes and all(host is None for _form, host in model.feature_writes)
    assert all(features is None for _tokens, features in model.prepared)


def test_refusals(monkeypatch, setup, plain_positions) -> None:
    fake, world, _model = setup
    model = ImageModel(world)
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, slab = chunk_states()
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, images=True,
    )
    tokens, features, positions = image_prompt(300, [(40, 100)])
    with pytest.raises(ValueError, match="feature rows"):
        prefill.run(tokens, start_position=0, ple_context=None, positions=positions, features=features[:-1])
    with pytest.raises(ValueError, match="rotary positions"):
        prefill.run(tokens, start_position=0, ple_context=None, features=features)
    # pads in the alignment steps (a start at P % 32 = 30 takes two 1-row steps)
    early, early_features, early_positions = image_prompt(300, [(1, 20)])
    early_positions.length = 400
    with pytest.raises(ValueError, match="alignment"):
        prefill.run(early, start_position=30, ple_context=None, positions=early_positions, features=early_features)


def test_runner_streams_image_prompts_only_when_switched_on(monkeypatch, setup, plain_positions) -> None:
    fake, world, _model = setup
    model = ImageModel(world)
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, _slab = chunk_states()
    calls = []

    class Driver:
        _chunk_positions = staticmethod(driver_module.Qwen38ChunkPrefill._chunk_positions)

        def __init__(self, *args, **kwargs):
            pass

        def run(self, token_ids, **kwargs):
            calls.append(len(token_ids))
            return "pass-major"

    monkeypatch.setattr(streamed_module, "Qwen38ChunkPrefill", Driver)
    chain = SimpleNamespace(
        built_target=SimpleNamespace(model=model), mesh="mesh", state=SimpleNamespace(layers=[None] * LAYERS),
        chunk_state=short, long_chunk_state=long, slab_state=None,
    )
    monkeypatch.setenv(streamed_module.STREAMED_IMAGES_ENV, "0")
    runner = streamed_module.streamed_prefill_runner(streamer, min_rows=256)
    assert runner.stream_images is False
    tokens, features, positions = image_prompt(300, [(40, 100)])
    assert runner(chain, tokens, start_position=0, ple_context=None, forced_step=None, features=features,
                  positions=positions) == "pass-major"
    monkeypatch.delenv(streamed_module.STREAMED_IMAGES_ENV, raising=False)
    runner = streamed_module.streamed_prefill_runner(streamer, min_rows=256)
    assert runner.stream_images is True  # T15: the default
    result = runner(chain, tokens, start_position=0, ple_context=None, forced_step=lambda t, c: c, features=features,
                    positions=positions)
    assert calls == [300] and result.position == 300 and result.streamed is not None
    # below the cutoff an image prompt takes the chunk driver like text
    short_tokens, short_features, short_positions = image_prompt(200, [(40, 100)])
    assert runner(chain, short_tokens, start_position=0, ple_context=None, forced_step=None, features=short_features,
                  positions=short_positions) == "pass-major"
    monkeypatch.setenv(streamed_module.STREAMED_IMAGES_ENV, "1")
    assert streamed_module.streamed_prefill_runner(streamer, min_rows=256).stream_images is True


@pytest.mark.parametrize(
    "value,expected",
    ((None, True), ("", True), ("1", True), ("on", True), ("0", False), ("off", False), ("false", False)),
)
def test_streamed_images_switch_defaults_on(value, expected) -> None:
    environ = {} if value is None else {streamed_module.STREAMED_IMAGES_ENV: value}
    assert streamed_module.streamed_images_from_env(environ) is expected


def test_streamed_images_switch_refuses_other_values() -> None:
    with pytest.raises(ValueError, match="QWEN38_STREAMED_IMAGES"):
        streamed_module.streamed_images_from_env({streamed_module.STREAMED_IMAGES_ENV: "2"})


def _run_recorded(monkeypatch, setup, tokens, features, positions, following, pieces, costs):
    """The prompt prefilled in ``pieces`` (stops at pass boundaries; empty: whole) on a fresh fake model; returns the
    per-pass (tokens, feature ids) and the MTP writes' feature ids in order."""

    fake, world, _model = setup
    model = ImageModel(world)
    streamer, _ = make_streamer(monkeypatch, fake, tuple(range(0, LAYERS, 3)))
    short, long, slab = chunk_states()
    log: list = []
    mtp_layer = SimpleNamespace(namespace=_MTPNamespace.MTP, layer_index=0, expert_streamer="owner")
    mtp = ImageMTPExtension(CHUNK_ROWS, mtp_layer, log)
    long_mtp = ImageMTPExtension(LONG_CHUNK_ROWS, mtp_layer, log, slab_rows=256, whole_rows=(256,))
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab, mtp=mtp, long_mtp=long_mtp,
        pass_costs=costs, images=True,
    )
    count = len(tokens)
    stops = [0, *pieces, count]
    pads = streamed_module._pad_prefix(tokens)
    mtp_order: list = []
    mtp.features = long_mtp.features = mtp_order  # one list: the MTP writes in order
    for start, stop in zip(stops, stops[1:]):
        nxt = tokens[stop] if stop < count else following
        extra = int(stop < count and nxt == PAD)
        piece_features = features[pads[start] : pads[stop] + extra]
        result = prefill.run(
            tokens[start:stop], start_position=start, ple_context=None, following_token=nxt, positions=positions,
            features=piece_features if int(piece_features.shape[0]) else None,
            window=None if not pieces else (0, count),
        )
        assert result.position == stop
    return (
        [(prepared[0], feature_ids(prepared[1])) for prepared in model.prepared],
        [feature_ids(rows) for rows in mtp_order],
    )


@pytest.mark.parametrize("costs", (None, FAKE_COSTS))
@pytest.mark.parametrize(
    "count,spans",
    (
        (1000, [(5, 300), (500, 260)]),  # pieces stop inside both images
        (700, [(100, 400)]),
        (900, [(300, 30), (600, 200)]),
    ),
)
def test_pieces_at_pass_boundaries_get_the_unsplit_prompts_features(
    monkeypatch, setup, plain_positions, count, spans, costs
) -> None:
    """T15 (the interleave): pieces at the plan's pass boundaries, each with the features of its own pads and, when it
    stops inside an image, the following pad's row last, write exactly the unsplit prompt's feature rows per pass and
    per MTP pass."""

    tokens, features, positions = image_prompt(count, spans)
    following = 77
    whole = _run_recorded(monkeypatch, setup, tokens, features, positions, following, [], costs)
    _fake, _world, model = setup
    short, long, slab = chunk_states()
    passes = streamed_module.plan_passes(
        tokens, 0, chunk_state=short, long_chunk_state=long, slab_state=slab, pass_costs=costs,
        context_end=model.allocated_context,
    )
    boundaries = [item.position for item in passes][1:]
    assert any(tokens[stop] == PAD for stop in boundaries)  # some piece stops inside an image
    split = _run_recorded(monkeypatch, setup, tokens, features, positions, following, boundaries, costs)
    assert split == whole
    assert sum((ids for _tokens, ids in whole[0]), []) == list(range(int(features.shape[0])))


def test_a_piece_stopping_inside_an_image_needs_the_following_pads_row(monkeypatch, setup, plain_positions) -> None:
    fake, world, _model = setup
    model = ImageModel(world)
    streamer, _ = make_streamer(monkeypatch, fake, ())
    short, long, slab = chunk_states()
    log: list = []
    mtp_layer = SimpleNamespace(namespace=_MTPNamespace.MTP, layer_index=0, expert_streamer="owner")
    prefill = streamed_module.Qwen38StreamedPrefill(
        model, "mesh", SimpleNamespace(layers=[None] * LAYERS), short, streamer=streamer,
        forced_step=lambda token, context: context, long_chunk_state=long, slab_state=slab,
        mtp=ImageMTPExtension(CHUNK_ROWS, mtp_layer, log),
        long_mtp=ImageMTPExtension(LONG_CHUNK_ROWS, mtp_layer, log, slab_rows=256), images=True,
    )
    tokens, features, positions = image_prompt(600, [(200, 200)])
    piece = tokens[:256]  # stops inside the image: tokens[256] is a pad
    assert tokens[256] == PAD
    pads = sum(1 for token in piece if token == PAD)
    with pytest.raises(ValueError, match="a pad following it"):
        prefill.run(piece, start_position=0, ple_context=None, following_token=PAD, positions=positions,
                    features=features[:pads])
    result = prefill.run(piece, start_position=0, ple_context=None, following_token=PAD, positions=positions,
                         features=features[: pads + 1])
    assert result.position == 256
