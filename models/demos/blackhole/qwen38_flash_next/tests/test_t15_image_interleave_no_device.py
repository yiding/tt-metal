# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""T15: image prompts interleave like text when the runner streams them (``QWEN38_STREAMED_IMAGES``, default on).

On the scripted chains of the adapter tests, with a runner that streams images and plans a pass boundary every
``EDGE`` rows: the B=1 adapter (``Qwen38ForCausalLM``) and the MTP lanes (``Qwen38MTPBatchForCausalLM``) prefill an
image prompt over vLLM's chunks piece by piece; the tower runs once, at the first chunk; each piece gets the features
of its own pads, and the following pad's row last when it stops inside an image; together they are the prompt's
features once, and the token, rope delta, image spans and lane shift are the unsplit prompt's. With the switch off the
MTP lanes keep D22's whole-prompt route (``test_mtp_lanes_vision_no_device``)."""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next import vision_splice
from models.demos.blackhole.qwen38_flash_next.tests.test_mtp_lanes_vision_no_device import (  # noqa: F401 (fixture)
    RecordingMTPChain,
    _spec_types,
    delta_of,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import rows_params
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_batch_no_device import FakeMTPLanes
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import reference
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import greedy_params, next_token
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_vision_no_device import (
    PAD,
    FakeEncoder,
    RecordingChain,
    image_prompt,
    mm_kwargs,
    text,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_vision as vllm_vision
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession

EDGE = 64


class StreamingRunner:
    """The streamed runner's surface the adapter reads: ``stream_images`` and a pass boundary every ``EDGE`` rows."""

    def __init__(self, stream_images: bool = True) -> None:
        self.stream_images = stream_images

    @staticmethod
    def pass_boundaries(chain, origin, count):
        return frozenset([origin, origin + count, *range(-(-origin // EDGE) * EDGE, origin + count, EDGE)])


def _check_piece(token_ids, hooks):
    """The streamed run's contract: one row per pad of the piece, then the following pad's row when it stops inside an
    image."""

    features = hooks.get("features")
    if features is None:
        return
    following = hooks.get("following_token")
    pads = len(vision_splice.image_lanes(token_ids)) + int(following == PAD)
    assert int(features.shape[0]) == pads, (int(features.shape[0]), pads)
    assert hooks.get("positions") is not None


class StreamingChain(RecordingChain):
    """The B=1 scripted chain with the streaming runner; its chunk prefill checks the streamed contract instead of the
    chunk driver's (the base class's pads-only check), recording each call's hooks."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.prefill_runner = StreamingRunner()
        self.hooks: list[tuple[int, list[int], dict]] = []

    def chunk_prefill(self, token_ids, *, start_position, **hooks):
        _check_piece(token_ids, hooks)
        self.hooks.append((start_position, list(token_ids), hooks))
        self.vision_calls.append((start_position, len(token_ids), hooks.get("positions"), hooks.get("features")))
        return super(RecordingChain, self).chunk_prefill(token_ids, start_position=start_position, **hooks)


class StreamingMTPChain(RecordingMTPChain):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.prefill_runner = StreamingRunner()
        self.hooks: list[tuple[int, list[int], dict]] = []

    def chunk_prefill(self, token_ids, *, start_position, **hooks):
        _check_piece(token_ids, hooks)
        self.hooks.append((start_position, list(token_ids), hooks))
        return super().chunk_prefill(token_ids, start_position=start_position, **hooks)


def make_one(*, stream_images: bool = True, encoder=None):
    chain = StreamingChain()
    chain.prefill_runner.stream_images = stream_images
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    encoder = encoder or FakeEncoder()
    return vllm_adapter.Qwen38ForCausalLM(sequence, vision_encoder=encoder), chain, encoder


def make_lanes(*, stream_images: bool = True):
    chain = StreamingMTPChain()
    chain.prefill_runner.stream_images = stream_images
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    ext = FakeMTPLanes(chain, 2, spread=False)
    encoder = FakeEncoder()
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=ext, vision_encoder=encoder)
    return adapter, chain, ext, encoder


def long_image_prompt(seed: int = 0):
    """60 text ids, a 96-pad image (61 .. 156), a 32-pad image (166 .. 197), text to 260: the boundaries at 64, 128 and
    192 fall inside the images."""

    ids, items = image_prompt([(1, 16, 24), (1, 8, 16)], before=60, between=8, after=60, seed=seed)
    assert len(ids) == 260 and ids[64] == PAD and ids[128] == PAD and ids[192] == PAD
    return ids, items


def call(adapter, ids, start, end, items, *, params=None, lanes=False):
    tokens = torch.tensor([ids], dtype=torch.int64)
    kwargs = dict(
        tokens=tokens, start_pos=[start], prompt_lens=[end], empty_slots=[0], sequence_lens=[len(ids)],
        **mm_kwargs(items),
    )  # fmt: skip
    if params is not None:
        kwargs["sampling_params"] = rows_params([params]) if lanes else params
    out, deltas = adapter.prefill_forward(**kwargs)
    return out, int(deltas[0])


def _token(out):
    return int(out.reshape(-1)[0]) if out.dtype == torch.int32 else int(out.reshape(-1).argmax())


def assert_features_in_order(hooks, encoder_rows, ids):
    """Every piece's own rows, in order, are the prompt's features once; each extra (following-pad) row is the next
    piece's first."""

    own, pieces = [], [entry for entry in hooks if entry[2].get("features") is not None]
    for index, (start, tokens, piece_hooks) in enumerate(pieces):
        features = piece_hooks["features"]
        pads = len(vision_splice.image_lanes(tokens))
        own.append(features[:pads])
        if int(features.shape[0]) > pads:
            assert ids[start + len(tokens)] == PAD
            following = pieces[index + 1][2]["features"][0]
            assert torch.equal(features[pads], following)
    assert torch.equal(torch.cat(own), encoder_rows)


@pytest.mark.parametrize("cut", ((100, 200), (64, 192), (40, 230), (150,)))
def test_b1_image_prompt_interleaves_like_text(cut) -> None:
    ids, items = long_image_prompt(seed=1)
    adapter, chain, encoder = make_one()
    stops = (0, *cut, len(ids))
    for start, end in zip(stops, stops[1:-1]):
        out, delta = call(adapter, ids, start, end, items)
        assert delta == 0 and _token(out) == 0  # an intermediate chunk: vLLM discards it
        assert adapter.sequence.partial is not None
        computed = max((edge for edge in range(0, end + 1, EDGE)), default=0)
        assert len(adapter.sequence.session.committed) == computed
    assert encoder.calls == ["img-0", "img-1"]  # the tower ran at the first chunk
    out, delta = call(adapter, ids, stops[-2], len(ids), items, params=greedy_params())
    assert encoder.calls == ["img-0", "img-1"]
    assert _token(out) == next_token(ids) and delta == delta_of(ids, items) and delta < 0
    sequence = adapter.sequence
    assert sequence.rope_delta == delta and sequence.partial is None and sequence.active
    spans = vllm_vision.vision_inputs(ids, mm_kwargs(items), FakeEncoder()).spans
    assert sequence.session.committed_vision == spans
    assert all(entry[2].get("window") == (0, len(ids) - 1) for entry in chain.hooks)
    rows = torch.cat([encoder.cache["img-0"], encoder.cache["img-1"]])
    assert_features_in_order(chain.hooks, rows, ids)
    record = sequence.last_prefill
    assert (record.chunks, record.chunked_rows, record.forced_steps) == (len(stops) - 1, len(ids) - 1, 1)

    # the same prompt whole: the same token, delta and spans, one piece
    whole, whole_chain, _ = make_one()
    whole_out, whole_delta = call(whole, ids, 0, len(ids), items, params=greedy_params())
    assert (_token(whole_out), whole_delta) == (_token(out), delta)
    assert whole.sequence.session.committed_vision == spans
    assert [entry[0] for entry in whole_chain.hooks] == [0]


def test_b1_a_continuation_after_an_interleaved_image_prompt_reuses_it() -> None:
    ids, items = long_image_prompt(seed=2)
    adapter, chain, encoder = make_one()
    call(adapter, ids, 0, 100, items)
    out, delta = call(adapter, ids, 100, len(ids), items, params=greedy_params())
    follow = ids + [next_token(ids)] + text(40, seed=9)
    out, follow_delta = call(adapter, follow, 0, len(follow), items, params=greedy_params())
    assert follow_delta == delta and _token(out) == next_token(follow)
    record = adapter.sequence.last_prefill
    assert record.reuse == "extends" and record.prefix_reused == len(ids)
    assert encoder.calls == ["img-0", "img-1"]  # the images lie in the reused prefix


def test_b1_another_image_with_the_same_ids_is_not_the_prompt_under_way() -> None:
    ids, items = long_image_prompt(seed=3)
    adapter, chain, encoder = make_one()
    call(adapter, ids, 0, 100, items)
    assert adapter.sequence.partial is not None
    # the same ids with other pixels and identifiers: its last chunk prefills over the one under way, from position 0
    other = mm_kwargs(items, identifiers=["other-0", "other-1"], seeds={0: 5, 1: 6})
    tokens = torch.tensor([ids], dtype=torch.int64)
    out, deltas = adapter.prefill_forward(
        tokens=tokens, start_pos=[100], prompt_lens=[len(ids)], empty_slots=[0], sequence_lens=[len(ids)],
        sampling_params=greedy_params(), **other,
    )  # fmt: skip
    assert adapter.sequence.last_prefill.reuse == "reset" and adapter.sequence.last_prefill.chunks == 1
    assert encoder.calls == ["img-0", "img-1", "other-0", "other-1"]


def test_lanes_image_prompt_interleaves_beside_a_decoding_lane() -> None:
    from models.demos.blackhole.qwen38_flash_next.tests.test_mtp_lanes_vision_no_device import VisionBatchLoop

    adapter, chain, ext, encoder = make_lanes()
    loop = VisionBatchLoop(adapter)
    running = text(50, seed=20)
    loop.add_many([("running", running, 30, None)])
    ids, items = long_image_prompt(seed=4)
    calls = len(chain.hooks)
    tokens = torch.tensor([ids], dtype=torch.int64)
    free = 1 - loop.requests["running"]["slot"]

    def chunk(start, end, params=None):
        return adapter.prefill_forward(
            tokens=tokens, start_pos=[start], prompt_lens=[end], empty_slots=[free], sequence_lens=[len(ids)],
            sampling_params=params, **{key: [value[0]] for key, value in mm_kwargs(items).items()},
        )  # fmt: skip

    for start, end in ((0, 100), (100, 200)):
        out, deltas = chunk(start, end)
        assert int(deltas[0]) == 0 and adapter.lanes.lane_of(free) is None
        loop.step()
    # the pieces up to the boundaries at or below each chunk's end ran between the running lane's steps
    assert [(entry[0], len(entry[1])) for entry in chain.hooks[calls:]] == [(0, 64), (64, 128)]
    assert encoder.calls == ["img-0", "img-1"]
    out, deltas = chunk(200, len(ids), rows_params([greedy_params()]))
    delta = delta_of(ids, items)
    assert int(deltas[0]) == delta and int(out.reshape(-1)[0]) == reference(ids, 1)[0]
    owner = adapter.lanes.owner_of(free)
    assert owner.rope_delta == delta and owner.rope_shift == -delta and ext.shifts[owner.lane] == -delta
    assert owner.admission["images"] == 2
    assert_features_in_order(chain.hooks[calls:], torch.cat([encoder.cache["img-0"], encoder.cache["img-1"]]), ids)
    loop.deltas["image"] = delta
    loop.requests["image"] = dict(
        slot=free, ids=list(ids), out=[int(out.reshape(-1)[0])], drafts=[], count=1, params=greedy_params(), max=20
    )
    done = loop.run()
    assert done["running"] == reference(running, 30)
    assert done["image"] == reference(ids, 20)


def test_lanes_switch_off_keeps_the_whole_prompt_route() -> None:
    adapter, chain, ext, encoder = make_lanes(stream_images=False)
    ids, items = long_image_prompt(seed=5)
    tokens = torch.tensor([ids], dtype=torch.int64)
    common = dict(tokens=tokens, empty_slots=[0], sequence_lens=[len(ids)], **mm_kwargs(items))
    out, deltas = adapter.prefill_forward(start_pos=[0], prompt_lens=[100], **common)
    assert int(deltas[0]) == 0 and encoder.calls == [] and chain.hooks == [] and adapter.sequence.partial is None
    out, deltas = adapter.prefill_forward(
        start_pos=[100], prompt_lens=[len(ids)], sampling_params=rows_params([greedy_params()]), **common
    )
    assert int(deltas[0]) == delta_of(ids, items) and encoder.calls == ["img-0", "img-1"]
    assert [entry[0] for entry in chain.hooks] == [0] and chain.hooks[0][2].get("window") is None


def test_switch_off_refuses_an_image_partial() -> None:
    adapter, chain, encoder = make_one(stream_images=False)
    ids, items = long_image_prompt(seed=6)
    vision = vllm_vision.vision_inputs(ids, mm_kwargs(items), encoder)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="prefills in one chunk"):
        adapter.sequence.prefill_chunk(ids, 0, 100, None, vision=vision)
    assert encoder.calls == []
