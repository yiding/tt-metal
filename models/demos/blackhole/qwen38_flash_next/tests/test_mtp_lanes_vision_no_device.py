# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D22: image prompts on the batched vLLM MTP lanes (``--max-num-seqs`` 2, MTP 4), without a device (lab note
``2026-11-30 - q38fn d22 mtp lanes images``).

* ``row_kwargs``: the plugin's per-request multimodal lists split by prefill row (a text row and an image row, two
  image rows, a row with two images), each row's slice read by ``vision_inputs`` as one request's;
* the extension (``Qwen38ChainMTPLanes``) on scripted positions: the import writes the admission's rotary shift into
  the lane's position (and refuses one that is not the chain's), a release returns an image lane to shift 0 (a text
  lane's writes nothing), a batch rider is parked at P 0 / shift 0;
* the adapter (``Qwen38MTPBatchForCausalLM``) on the scripted MTP lanes with a scripted tower, driven like the plugin's
  runner (rope deltas on the first decode after the request set changes): image + text and two images in one prefill
  and staggered, each lane's shift and delta at admission, each lane's tokens the scripted chain's; a text request
  admitted into an image request's freed lane runs at shift 0; a slot remap keeps each request's shift with its lane;
  a decode's per-row rope deltas must be each lane's request's; with ``QWEN38_STREAMED_IMAGES=0`` (the scripted
  chain has no streaming runner) an image prompt in interleaved chunks prefills whole at its last chunk (T15's
  default, the interleave, is ``test_t15_image_interleave_no_device``'s); a continuation with the image in its history reuses the chain's prefix without the tower;
* the frontend guard still refuses images on the plain batched lanes (MTP off) and serves them on the MTP lanes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next import mrope, vision_splice
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import rows_params
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_batch_no_device import (
    BatchLoop,
    FakeMTPLanes,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import (
    FakeMTPChain,
    plugin_spec,
    reference,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import greedy_params, prompt
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_vision_no_device import (
    FakeEncoder,
    image_prompt,
    mm_kwargs,
    text,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_mtp_lanes as mtp_lanes
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as batch
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_vision as vllm_vision
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import require_rope_shift


@pytest.fixture(autouse=True)
def _spec_types(monkeypatch):
    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: plugin_spec)
    monkeypatch.setattr(mtp_batch, "spec_types", lambda: plugin_spec)


def batched_kwargs(*rows):
    """The plugin's prefill kwargs for several rows: each row's ``mm_kwargs`` (None: a text row), per field a list over
    the rows (``_gather_multi_modal_inputs``: None for a text request)."""

    out = {key: [] for key in vllm_vision.MM_FIELDS}
    for row in rows:
        for key in vllm_vision.MM_FIELDS:
            out[key].append(None if row is None else row[key][0])
    return out


# -- the per-row split -------------------------------------------------------------------------------------------------


def test_no_device_row_kwargs_split_text_and_image_rows() -> None:
    ids, items = image_prompt([(1, 4, 6)])
    kwargs = batched_kwargs(None, mm_kwargs(items))
    assert vllm_vision.row_kwargs(kwargs, 0, 2) == {key: [None] for key in vllm_vision.MM_FIELDS}
    assert vllm_vision.vision_inputs(text(40), vllm_vision.row_kwargs(kwargs, 0, 2), FakeEncoder()) is None
    vision = vllm_vision.vision_inputs(ids, vllm_vision.row_kwargs(kwargs, 1, 2), FakeEncoder())
    assert vision is not None and len(vision.images) == 1 and vision.delta < 0
    expected = vllm_vision.vision_inputs(ids, mm_kwargs(items), FakeEncoder())
    assert vision.spans == expected.spans and torch.equal(vision.positions.axes, expected.positions.axes)
    # the text row's pads-free prompt with an image row's kwargs is refused (the pads must match the items)
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="pad runs"):
        vllm_vision.vision_inputs(text(40), vllm_vision.row_kwargs(kwargs, 1, 2), FakeEncoder())


def test_no_device_row_kwargs_split_two_image_rows_and_a_row_with_two_images() -> None:
    one, items_one = image_prompt([(1, 4, 6)], seed=1)
    two, items_two = image_prompt([(1, 4, 4), (1, 2, 4)], seed=2)
    kwargs = batched_kwargs(mm_kwargs(items_one, identifiers=["a"]), mm_kwargs(items_two, identifiers=["b", "c"]))
    first = vllm_vision.vision_inputs(one, vllm_vision.row_kwargs(kwargs, 0, 2), FakeEncoder())
    second = vllm_vision.vision_inputs(two, vllm_vision.row_kwargs(kwargs, 1, 2), FakeEncoder())
    assert [image.identifier for image in first.images] == ["a"]
    assert [image.identifier for image in second.images] == ["b", "c"]
    assert [image.grid.as_tuple() for image in second.images] == [(1, 4, 4), (1, 2, 4)]
    assert first.delta == vllm_vision.vision_inputs(one, mm_kwargs(items_one, identifiers=["a"]), FakeEncoder()).delta


def test_no_device_row_kwargs_refuses_a_list_of_another_length() -> None:
    ids, items = image_prompt([(1, 4, 6)])
    kwargs = mm_kwargs(items)  # one request's lists
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="for a prefill of 2 rows"):
        vllm_vision.row_kwargs(kwargs, 0, 2)
    with pytest.raises(vllm_vision.Qwen38VLLMVisionError, match="outside"):
        vllm_vision.row_kwargs(kwargs, 1, 1)
    assert vllm_vision.row_kwargs({"pixel_values": None}, 0, 2) == {}  # absent fields stay absent


def test_no_device_admission_rope_shift_is_the_hand_offs() -> None:
    ids, items = image_prompt([(1, 4, 6)])
    vision = vllm_vision.vision_inputs(ids, mm_kwargs(items), FakeEncoder())
    shift = vllm_vision.admission_rope_shift(vision, len(ids))
    assert shift == -vision.delta > 0 and shift == min(vision.positions.shift_at(len(ids)), len(ids) & ~3)
    assert vllm_vision.admission_rope_shift(None, len(ids)) == 0


# -- the extension on scripted positions --------------------------------------------------------------------------------


class FakePosition:
    """The device position's host surface: ``read``, ``reset(P, S)`` (None keeps the shift), the ``rope_shift``
    mirror; every write recorded."""

    def __init__(self, position: int = 0, rope_shift: int = 0) -> None:
        self.position, self.rope_shift = position, rope_shift
        self.writes: list[tuple[int, int]] = []

    def read(self) -> int:
        return self.position

    def reset(self, position, rope_shift=None) -> None:
        rope_shift = self.rope_shift if rope_shift is None else rope_shift
        require_rope_shift(rope_shift, position)
        self.position, self.rope_shift = int(position), int(rope_shift)
        self.writes.append((self.position, self.rope_shift))


def extension(monkeypatch, *, chain_position=300, chain_shift=12, lanes=2):
    ext = mtp_lanes.Qwen38ChainMTPLanes(lanes)
    ext.mesh = "mesh"
    ext.chain = SimpleNamespace(state=SimpleNamespace(position=FakePosition(chain_position, chain_shift)))
    monkeypatch.setattr(mtp_lanes.ttnn, "synchronize_device", lambda mesh: None)
    for index in range(lanes):
        lane = mtp_lanes.Qwen38MTPLane(
            index=index,
            state=SimpleNamespace(position=FakePosition()),
            mtp=SimpleNamespace(chain=None, step_written=False),
        )
        lane.chain = SimpleNamespace(half=None)
        ext.items.append(lane)
    return ext


def test_no_device_import_writes_the_shift_and_a_release_returns_it_to_zero(monkeypatch) -> None:
    ext = extension(monkeypatch)
    ext.import_from_chain(0, 300, rope_shift=12)
    lane0 = ext.items[0].state.position
    assert (lane0.position, lane0.rope_shift) == (300, 12)
    ext.import_from_chain(1, 300)  # None: the chain's own shift
    assert ext.items[1].state.position.rope_shift == 12
    ext.release(1)
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="rotary shift 0 is not the chain's 12"):
        ext.import_from_chain(1, 300, rope_shift=0)
    ext.release(0)
    assert (lane0.position, lane0.rope_shift) == (0, 0) and lane0.writes[-1] == (0, 0)


def test_no_device_text_lanes_release_without_a_write(monkeypatch) -> None:
    ext = extension(monkeypatch, chain_shift=0)
    ext.import_from_chain(0, 300, rope_shift=0)
    position = ext.items[0].state.position
    writes = list(position.writes)
    ext.release(0)
    assert position.writes == writes and position.position == 300  # as before D22: the next import sets it


def test_no_device_batch_riders_are_parked_at_zero_with_no_shift(monkeypatch) -> None:
    ext = extension(monkeypatch)
    ext.import_from_chain(0, 300, rope_shift=12)
    ext.import_from_chain(1, 300, rope_shift=12)
    ext._park_riders({1})  # lane 0 rides lane 1's batch pass
    assert (ext.items[0].state.position.position, ext.items[0].state.position.rope_shift) == (0, 0)
    assert ext.items[1].state.position.rope_shift == 12


# -- the adapter on the scripted MTP lanes ----------------------------------------------------------------------------


class RecordingMTPChain(FakeMTPChain):
    """The scripted MTP chain, recording each chunk prefill's vision hooks (positions, feature rows)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.vision_calls: list[tuple[int, int, object, object]] = []

    def chunk_prefill(self, token_ids, *, start_position, **hooks):
        self.vision_calls.append((start_position, len(token_ids), hooks.get("positions"), hooks.get("features")))
        return super().chunk_prefill(token_ids, start_position=start_position, **hooks)


def make_vision_adapter(lanes: int = 2, *, encoder=None):
    chain = RecordingMTPChain()
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    ext = FakeMTPLanes(chain, lanes, spread=False)
    encoder = encoder or FakeEncoder()
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=ext, vision_encoder=encoder)
    return adapter, chain, ext, encoder


class VisionBatchLoop(BatchLoop):
    """``BatchLoop`` with image requests and the plugin's rope deltas: the prefill's per-row deltas are kept per
    request, and a decode carries every row's delta when the set of live requests changed since the last one (the
    runner's ``rope_deltas_all_users``), else None."""

    def __init__(self, adapter, **kwargs) -> None:
        super().__init__(adapter, **kwargs)
        self.deltas: dict[str, int] = {}
        self.sent_for = None
        self.sent: list = []
        decode = adapter.decode_forward

        def decode_forward(**call):
            live = tuple(sorted((request["slot"], name) for name, request in self.requests.items()))
            if live != self.sent_for:
                by_slot = {request["slot"]: self.deltas[name] for name, request in self.requests.items()}
                call["rope_deltas_all_users"] = [by_slot.get(slot, 0) for slot in range(self.rows)]
                self.sent_for = live
            else:
                call["rope_deltas_all_users"] = None
            self.sent.append(call["rope_deltas_all_users"])
            return decode(**call)

        adapter.decode_forward = decode_forward

    def add_many(self, entries) -> list[int]:
        """``entries``: ``(name, ids, max_tokens, mm)`` rows of one prefill call (``mm`` None: text). Returns the
        deltas the prefill returned."""

        used = {request["slot"] for request in self.requests.values()}
        free = [slot for slot in range(self.rows) if slot not in used]
        width = max(len(ids) for _, ids, _, _ in entries)
        tokens = torch.zeros((len(entries), width), dtype=torch.int64)
        for row, (_, ids, _, _) in enumerate(entries):
            tokens[row, : len(ids)] = torch.tensor(ids)
        out, deltas = self.adapter.prefill_forward(
            tokens=tokens,
            start_pos=[0] * len(entries),
            prompt_lens=[len(ids) for _, ids, _, _ in entries],
            empty_slots=free[: len(entries)],
            sampling_params=rows_params([greedy_params()] * len(entries)),
            **batched_kwargs(*(mm for _, _, _, mm in entries)),
        )
        for row, (name, ids, max_tokens, _) in enumerate(entries):
            self.deltas[name] = int(deltas[row])
            self.requests[name] = dict(
                slot=free[row], ids=list(ids), out=[int(out.reshape(-1)[row])], drafts=[], count=1,
                params=greedy_params(), max=max_tokens,
            )  # fmt: skip
        for name, *_ in entries:
            self._finish_if_done(name)
        return [int(value) for value in deltas]


def delta_of(ids, items) -> int:
    return vllm_vision.vision_inputs(ids, mm_kwargs(items), FakeEncoder()).delta


def test_no_device_image_and_text_rows_in_one_prefill_decode_with_their_shifts() -> None:
    adapter, chain, ext, encoder = make_vision_adapter()
    loop = VisionBatchLoop(adapter)
    image, items = image_prompt([(1, 4, 6)], seed=3)
    plain = prompt(70, seed=4)
    deltas = loop.add_many([("text", plain, 30, None), ("image", image, 40, mm_kwargs(items))])
    assert deltas == [0, delta_of(image, items)] and deltas[1] < 0
    assert encoder.calls == ["img-0"]
    owners = {name: adapter.lanes.owner_of(request["slot"]) for name, request in loop.requests.items()}
    assert (owners["text"].rope_shift, owners["text"].rope_delta) == (0, 0)
    assert owners["image"].rope_shift == -deltas[1] and owners["image"].rope_delta == deltas[1]
    assert ext.shifts[owners["image"].lane] == -deltas[1] and ext.shifts[owners["text"].lane] == 0
    assert owners["image"].admission["rope_shift"] == -deltas[1] and owners["image"].admission["images"] == 1
    image_lane = owners["image"].lane
    # the image row's chunk prefill carried its positions and features; the text row's none
    features = [call for call in chain.vision_calls if call[3] is not None and int(call[3].shape[0])]
    assert len(features) == 1 and features[0][2].length == len(image)
    done = loop.run()
    assert done["text"] == reference(plain, 30)
    assert done["image"] == reference(image, 40)
    assert "verify" in loop.steps
    assert loop.sent[0] == [0, deltas[1]]  # the first decode carries each row's delta
    assert ext.shifts[image_lane] == 0  # released: back to text
    assert adapter.lanes.active_lanes() == []


def test_no_device_two_image_rows_and_a_text_request_after_an_image_in_its_lane() -> None:
    adapter, chain, ext, encoder = make_vision_adapter()
    loop = VisionBatchLoop(adapter)
    one, items_one = image_prompt([(1, 4, 6)], seed=5)
    two, items_two = image_prompt([(1, 4, 4), (1, 2, 4)], seed=6, before=40)
    deltas = loop.add_many(
        [("one", one, 12, mm_kwargs(items_one, identifiers=["a"])),
         ("two", two, 36, mm_kwargs(items_two, identifiers=["b", "c"]))]
    )  # fmt: skip
    assert deltas == [delta_of(one, items_one), delta_of(two, items_two)] and deltas[0] != deltas[1]
    assert sorted(encoder.calls) == ["a", "b", "c"]
    lane_one = adapter.lanes.owner_of(loop.requests["one"]["slot"]).lane
    assert ext.shifts == [-deltas[0], -deltas[1]] or ext.shifts == [-deltas[1], -deltas[0]]
    while "one" in loop.requests:
        loop.step()
    assert ext.shifts[lane_one] == 0  # one finished: its lane's shift is back at 0
    plain = prompt(50, seed=7)
    assert loop.add_many([("text", plain, 20, None)]) == [0]
    owner = adapter.lanes.owner_of(loop.requests["text"]["slot"])
    assert owner.lane == lane_one and (owner.rope_shift, owner.rope_delta) == (0, 0) and ext.shifts[lane_one] == 0
    done = loop.run()
    assert done["one"] == reference(one, 12)
    assert done["two"] == reference(two, 36)
    assert done["text"] == reference(plain, 20)


def test_no_device_a_slot_remap_keeps_each_requests_shift_and_checks_its_delta() -> None:
    def admitted():
        adapter, _, ext, _ = make_vision_adapter()
        image, items = image_prompt([(1, 4, 6)], seed=8)
        plain = prompt(60, seed=9)
        loop = VisionBatchLoop(adapter)
        deltas = loop.add_many([("image", image, 99, mm_kwargs(items)), ("text", plain, 99, None)])
        return adapter, ext, loop, image, plain, deltas[0]

    adapter, ext, loop, image, plain, delta = admitted()
    image_lane = adapter.lanes.owner_of(0).lane
    first = {name: request["out"][0] for name, request in loop.requests.items()}
    # vLLM moved the text request to row 0, the image request to row 1: the deltas follow the rows
    out = mtp_batch.Qwen38MTPBatchForCausalLM.decode_forward(
        adapter,
        tokens=torch.tensor([[first["text"]], [first["image"]]], dtype=torch.int32),
        start_pos=torch.tensor([len(plain), len(image)], dtype=torch.int32),
        slot_remap=[1, 0],
        rope_deltas_all_users=[0, delta],
        sampling_params=rows_params([greedy_params(), greedy_params()]),
    )
    adapter.note_state_slots_moved({0: 1, 1: 0})
    assert int(out[0, 0]) == reference(plain + [first["text"]], 1)[0]
    assert int(out[1, 0]) == reference(image + [first["image"]], 1)[0]
    owner = adapter.lanes.owner_of(1)
    assert owner.lane == image_lane and owner.rope_delta == delta and ext.shifts[image_lane] == -delta
    assert adapter.lanes.owner_of(0).rope_delta == 0
    # the same move with the deltas in the old row order: refused before any pass
    adapter, ext, loop, image, plain, delta = admitted()
    first = {name: request["out"][0] for name, request in loop.requests.items()}
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=f"rope delta {delta} of row 0 .* vs its request.s 0"):
        mtp_batch.Qwen38MTPBatchForCausalLM.decode_forward(
            adapter,
            tokens=torch.tensor([[first["text"]], [first["image"]]], dtype=torch.int32),
            start_pos=torch.tensor([len(plain), len(image)], dtype=torch.int32),
            slot_remap=[1, 0],
            rope_deltas_all_users=[delta, 0],
            sampling_params=rows_params([greedy_params(), greedy_params()]),
        )


def test_no_device_decode_rope_deltas_per_row() -> None:
    owners = {
        0: mtp_batch.Qwen38MTPLaneOwner(slot=0, lane=1, driver=None, rope_delta=-12, rope_shift=12),
        1: mtp_batch.Qwen38MTPLaneOwner(slot=1, lane=0, driver=None),
    }
    mtp_batch.check_lane_rope_deltas(None, owners)  # between steps of the same requests
    mtp_batch.check_lane_rope_deltas([-12, 0], owners)
    mtp_batch.check_lane_rope_deltas(torch.tensor([-12, 0]), owners)
    mtp_batch.check_lane_rope_deltas([-12], owners)  # rows past the list (padding) are not checked
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="rope delta -11 of row 0"):
        mtp_batch.check_lane_rope_deltas([-11, 0], owners)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="rope delta -12 of row 1"):
        mtp_batch.check_lane_rope_deltas([-12, -12], owners)
    mtp_batch.check_lane_rope_deltas([5, 0], {1: owners[1]})  # only live rows are checked


def test_no_device_streamed_images_off_an_image_prompt_in_interleaved_chunks_prefills_whole_at_its_last_chunk() -> None:
    """D22's route, kept by ``QWEN38_STREAMED_IMAGES=0`` (T15): the chunk driver has no pass boundaries."""

    adapter, chain, ext, encoder = make_vision_adapter()
    chain.prefill_runner = SimpleNamespace(stream_images=False, pass_boundaries=lambda chain, origin, count: None)
    assert not adapter.sequence.streams_images
    image, items = image_prompt([(1, 4, 6)], seed=10, before=60)
    whole = torch.tensor([image], dtype=torch.int64)
    common = dict(tokens=whole, sampling_params=rows_params([greedy_params()]), empty_slots=[0],
                  sequence_lens=[len(image)], **mm_kwargs(items))  # fmt: skip
    out, deltas = adapter.prefill_forward(start_pos=[0], prompt_lens=[40], **common)
    assert int(deltas[0]) == 0 and encoder.calls == [] and adapter.lanes.lane_of(0) is None
    assert chain.vision_calls == [] and adapter.sequence.partial is None  # nothing computed
    out, deltas = adapter.prefill_forward(start_pos=[40], prompt_lens=[len(image)], **common)
    assert int(deltas[0]) == delta_of(image, items) and encoder.calls == ["img-0"]
    assert int(out.reshape(-1)[0]) == reference(image, 1)[0]
    owner = adapter.lanes.owner_of(0)
    assert owner.rope_shift == -int(deltas[0]) and ext.shifts[owner.lane] == owner.rope_shift
    record = adapter.sequence.last_prefill
    assert record.prompt_tokens == len(image) and record.prefix_reused == 0 and record.chunked_rows == len(image) - 1


def test_no_device_a_continuation_with_the_image_in_history_reuses_the_chain() -> None:
    adapter, chain, ext, encoder = make_vision_adapter()
    loop = VisionBatchLoop(adapter)
    image, items = image_prompt([(1, 4, 6)], seed=11)
    (delta,) = loop.add_many([("turn1", image, 6, mm_kwargs(items))])
    answer = loop.run()["turn1"]
    follow = image + answer + text(30, seed=12)
    assert loop.add_many([("turn2", follow, 10, mm_kwargs(items))]) == [delta]
    record = adapter.sequence.last_prefill
    assert record.reuse == "extends" and record.prefix_reused == len(image)
    assert encoder.calls == ["img-0"]  # the tower ran once: the image lies in the reused prefix
    owner = adapter.lanes.owner_of(loop.requests["turn2"]["slot"])
    assert owner.rope_shift == -delta and owner.rope_delta == delta
    assert loop.run()["turn2"] == reference(follow, 10)
    # a text prompt next: no image span in common, the chain resets and the lane runs at shift 0
    plain = prompt(45, seed=13)
    assert loop.add_many([("text", plain, 5, None)]) == [0]
    assert adapter.sequence.last_prefill.reuse == "reset"
    assert loop.run()["text"] == reference(plain, 5)


def test_no_device_an_image_without_an_encoder_is_refused_at_prefill() -> None:
    chain = RecordingMTPChain()
    sequence = vllm_adapter.Qwen38VLLMSequence(Qwen38ChatSession(chain, None, prefill_mode="chunked"))
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=FakeMTPLanes(chain, 2, spread=False))
    image, items = image_prompt([(1, 4, 6)])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="image input is off"):
        adapter.prefill_forward(
            tokens=torch.tensor([image]), start_pos=[0], prompt_lens=[len(image)], empty_slots=[0],
            sampling_params=rows_params([greedy_params()]), **batched_kwargs(mm_kwargs(items)),
        )  # fmt: skip
    assert adapter.lanes.active_lanes() == []


# -- the frontend guard ------------------------------------------------------------------------------------------------


def _config(seqs: int, *, speculative: bool):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=seqs),
        model_config=SimpleNamespace(architectures=["TTQwen4ExpForConditionalGeneration"]),
        speculative_config=SimpleNamespace(method="mtp") if speculative else None,
    )


def test_no_device_frontend_guard_refuses_images_on_the_plain_lanes_only(monkeypatch) -> None:
    monkeypatch.setenv("QWEN38_DEVICE_PENALTIES", "0")  # D31: the switch-off behaviour (on: test_d28_penalties_no_device)
    params = SimpleNamespace(presence_penalty=0.0, frequency_penalty=0.0, structured_outputs=None, bad_words=None,
                             allowed_token_ids=None, min_tokens=0)  # fmt: skip
    image = {"mm_placeholders": {"image": [object()]}}
    why = batch.frontend_request_refusal(_config(2, speculative=False), image, params)
    assert why is not None and "image" in why and "MTP" in why
    assert batch.frontend_request_refusal(_config(2, speculative=True), image, params) is None
    assert batch.frontend_request_refusal(_config(1, speculative=False), image, params) is None
    assert batch.frontend_request_refusal(_config(2, speculative=False), {}, params) is None
    penalised = SimpleNamespace(**{**vars(params), "presence_penalty": 0.5})
    assert "presence_penalty" in batch.frontend_request_refusal(_config(2, speculative=True), image, penalised)
    filtered = SimpleNamespace(**{**vars(params), "bad_words": ["x"]})
    assert "bad_words" in batch.frontend_request_refusal(_config(2, speculative=True), image, filtered)


@pytest.mark.parametrize("seqs", [1, 2])
@pytest.mark.parametrize("speculative", [False, True])
def test_no_device_frontend_guard_refuses_pads_quoted_in_text(seqs, speculative) -> None:
    """SO1: a user text quoting ``<|image_pad|>`` is a 400 for that request; at the prefill it stopped the engine."""

    params = SimpleNamespace(presence_penalty=0.0, frequency_penalty=0.0, structured_outputs=None, bad_words=None,
                             allowed_token_ids=None, min_tokens=0)  # fmt: skip
    config = _config(seqs, speculative=speculative)
    pad, video = vision_splice.IMAGE_TOKEN_ID, mrope.VIDEO_TOKEN_ID
    for ids in ([5, pad, 6], [5, video, 6]):
        why = batch.frontend_request_refusal(config, {"prompt_token_ids": ids}, params)
        assert why is not None and "<|image_pad|>" in why
    assert batch.frontend_request_refusal(config, {"prompt_token_ids": [5, 6, 7]}, params) is None
    other = _config(seqs, speculative=speculative)
    other.model_config.architectures = ["TTSomeOtherModel"]
    assert batch.frontend_request_refusal(other, {"prompt_token_ids": [5, pad]}, params) is None
    if speculative:  # an attached image's own run is fine; a quoted pad next to it is not
        image = {"prompt_token_ids": [5, pad, pad, 6], "mm_placeholders": {"image": [object()]}}
        assert batch.frontend_request_refusal(config, image, params) is None
        image["prompt_token_ids"] += [pad, 7]
        assert "outside an attached image" in batch.frontend_request_refusal(config, image, params)


def test_no_device_paged_lanes_serve_an_image_beside_text_on_vllms_blocks() -> None:
    from models.demos.blackhole.qwen38_flash_next.tests.test_mtp_lanes_pool_no_device import (
        FakePagedMTPLanes,
        PagedRunner,
    )

    chain = RecordingMTPChain()
    sequence = vllm_adapter.Qwen38VLLMSequence(Qwen38ChatSession(chain, None, prefill_mode="chunked"))
    original, seen = sequence.prefill, []

    def prefill(history, request=None, vision=None, *, block_ids=None):
        seen.append((vision is not None, block_ids))
        return original(history, request, vision, block_ids=block_ids)

    sequence.prefill = prefill
    ext = FakePagedMTPLanes(chain, 2, spread=False)
    encoder = FakeEncoder()
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=ext, vision_encoder=encoder)
    runner = PagedRunner(adapter)
    loop = VisionBatchLoop(adapter)
    image, items = image_prompt([(1, 4, 6)], seed=14, before=100)
    plain = prompt(150, seed=15)
    deltas = loop.add_many([("image", image, 40, mm_kwargs(items)), ("text", plain, 30, None)])
    assert deltas[0] == delta_of(image, items) and deltas[1] == 0
    assert seen == [(True, runner.prefills[0]["blocks"][0]), (False, runner.prefills[0]["blocks"][1])]
    owner = adapter.lanes.owner_of(loop.requests["image"]["slot"])
    assert ext.tables[owner.lane] == tuple(seen[0][1]) and ext.shifts[owner.lane] == -deltas[0]
    done = loop.run()
    assert done["image"] == reference(image, 40) and done["text"] == reference(plain, 30)
    assert ext.tables == [(), ()] and ext.shifts == [0, 0]
