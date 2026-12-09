# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Design A (lab note ``2026-12-09 - q4a3b dynamic batch policy``): the MTP lanes' subset batch families. A batch pass
replays the family of exactly its live lanes (no riders), the lanes' rows are the family's rows at their family
positions, and a lane's q source B rows follow it between the batches' wide rows. No device."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_mtp_lanes as lanes_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as msa

K = 4

# --------------------------------------------------------------------------- the families and the switch


def test_no_device_family_keys_are_every_proper_subset_of_two_or_more() -> None:
    assert lanes_module.family_keys(2) == []
    assert lanes_module.family_keys(3) == [(0, 1), (0, 2), (1, 2)]
    keys = lanes_module.family_keys(4)
    assert len(keys) == 10  # 6 pairs + 4 triples
    assert keys[:6] == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    assert keys[6:] == [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    assert sum(len(key) for key in keys) == 24  # lane slots


def test_no_device_switch_values(monkeypatch) -> None:
    env = lanes_module.SUBSET_FAMILIES_ENV
    monkeypatch.delenv(env, raising=False)
    assert lanes_module.subset_families_from_env() is True
    for value, expected in (("1", True), ("0", False), ("", True)):
        monkeypatch.setenv(env, value)
        assert lanes_module.subset_families_from_env() is expected
    monkeypatch.setenv(env, "yes")
    with pytest.raises(ValueError):
        lanes_module.subset_families_from_env()
    monkeypatch.delenv(lanes_module.FAMILY_TRACE_MIB_PER_LANE_ENV, raising=False)
    assert lanes_module.family_trace_bytes_per_lane() == 16 << 20
    monkeypatch.setenv(lanes_module.FAMILY_TRACE_MIB_PER_LANE_ENV, "20")
    assert lanes_module.family_trace_bytes_per_lane() == 20 << 20


@pytest.mark.parametrize("lanes, batch, value, enabled", [
    (2, True, None, False),  # B = 2: the all-lane batch is every subset (a seqs-2 launch captures nothing new)
    (3, True, None, True),
    (4, True, None, True),
    (4, True, "0", False),  # the off switch: today's all-lane batch with riders
    (4, False, None, False),  # no batch pass at all
])  # fmt: skip
def test_no_device_families_only_at_three_lanes_or_more(monkeypatch, lanes, batch, value, enabled) -> None:
    if value is None:
        monkeypatch.delenv(lanes_module.SUBSET_FAMILIES_ENV, raising=False)
    else:
        monkeypatch.setenv(lanes_module.SUBSET_FAMILIES_ENV, value)
    ext = lanes_module.Qwen38ChainMTPLanes(lanes, batch=batch)
    assert ext.subset_families is enabled
    assert ext.families == {} and ext.q_moves == 0 and not ext.family_passes


# --------------------------------------------------------------------------- the batch pass in a family


class _Loop:
    def __init__(self, lane: int):
        self.lane = lane
        self.position = 10 + lane
        self.traces = SimpleNamespace(split=True, device_sampled=False)
        self.records, self.finished = [object()], False
        self.next_tokens = (500 + lane, 1, 1, 1, 1)
        self.policy = None
        self.draft_proposal, self.q_source = None, msa.MODE_SPEC_A
        self.spec_planner = None
        self.completed: list = []

    def _require_room(self):
        return None

    def decide_pass(self, tokens, head):
        return mtp_v2.Qwen38TTNNVerifyDecision(1, int(head.next_token), tuple(tokens), {}, draft_policy=self.policy)

    def complete_pass(self, tokens, segments, readback, next_tokens, decision, **kwargs):
        self.completed.append((decision, tuple(next_tokens), kwargs.get("q_source")))
        if "q_source" in kwargs:
            self.q_source = kwargs["q_source"]
        return ("record", self.lane, tuple(next_tokens))


def _readback_values(accepted: int, token: int, first_draft: int) -> torch.Tensor:
    values = torch.full((mtp_v2.READBACK_WIDTH,), float(ZERO_EMBEDDING_TOKEN))
    values[0], values[1], values[2] = float(accepted), float(token), float(first_draft)
    return values


def _traces(base: int):
    return mtp_batch.Qwen38TTNNMTPBatchTraces(
        commit=base + 1,
        verify=base + 2,
        draft=base + 3,
        verify_output=SimpleNamespace(),
        verify_head=base + 4,
        verify_tail=base + 5,
        split_draft=base + 6,
        head_output=SimpleNamespace(logits=None),
    )


def _family_lanes(monkeypatch, lanes: int = 4, families=((0, 2), (1, 3), (0, 1, 3))):
    events: list[tuple[int, int]] = []
    ext = lanes_module.Qwen38ChainMTPLanes.__new__(lanes_module.Qwen38ChainMTPLanes)
    ext.batch = SimpleNamespace(rows=K + 1, draft_samplers=None, name="all", wide_row=None)
    ext.batch_traces = _traces(0)
    ext.families = {}
    for number, key in enumerate(families, start=1):
        ext.families[key] = lanes_module.Qwen38MTPBatchFamily(
            lanes=key,
            batch=SimpleNamespace(rows=K + 1, draft_samplers=None, name=key, wide_row=None),
            traces=_traces(10 * number),
        )
    ext.family_passes, ext.q_moves = Counter(), 0
    ext.pending_batch = None
    ext.batch_passes = ext.batch_sampled_head_passes = 0
    ext.clock_ns = lambda: 0
    loops = [_Loop(index) for index in range(lanes)]
    ext.items = [
        lanes_module.Qwen38MTPLane(index=index, state=None, mtp=SimpleNamespace(chain=loop, verify=SimpleNamespace(),
                                   record=lambda record: record), owned=True)
        for index, loop in enumerate(loops)
    ]  # fmt: skip
    for lane in ext.items:
        lane.chain = SimpleNamespace(half=None, full_logits_rows=None)
    ext.model = SimpleNamespace()
    ext.prelaunched_batch = None
    ext.chain = SimpleNamespace(
        loop_guard=lambda: __import__("contextlib").nullcontext(),
        _enqueue=lambda trace: events.append(trace),
        sampling=None,
        _cache_pass_tail=lambda: None,
    )
    parked: list = []
    used: list = []

    def read_head(head_output, batch):
        used.append(batch.name)
        members = tuple(range(lanes)) if batch.name == "all" else batch.name
        # the head row of family position u names its lane: the token 700 + lane
        return [
            mtp_v2.Qwen38TTNNVerifyHeadReadback(1, 700 + index, (11, 700 + index, 0, 0, 0), torch.zeros(K + 1, 128))
            for index in members
        ]

    def read_rows(batch):
        used.append(batch.name)
        members = tuple(range(lanes)) if batch.name == "all" else batch.name
        return [
            (mtp_v2._verify_readback(_readback_values(1, 700 + index, 800 + index), rows=K + 1), (700 + index, 800 + index, 0, 0, 0))
            for index in members
        ]  # fmt: skip

    monkeypatch.setattr(ext, "batch_ready", lambda live: True)
    monkeypatch.setattr(ext, "_park_riders", lambda live: parked.append(sorted(live)))
    monkeypatch.setattr(mtp_v2, "write_verify_ple_rows", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "write_verify_decision", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "write_spec_control", lambda *args: None)
    monkeypatch.setattr(mtp_batch, "read_batch_head", read_head)
    monkeypatch.setattr(mtp_batch, "read_batch_pass_rows", read_rows)
    return ext, loops, events, parked, used


@pytest.mark.parametrize("live", [(0, 2), (1, 3), (0, 1, 3)])
def test_no_device_a_subset_pass_replays_its_family_without_riders(monkeypatch, live) -> None:
    ext, loops, events, parked, used = _family_lanes(monkeypatch)
    records = ext.run_batch(list(live))
    assert set(records) == set(live)
    for index in live:
        # each lane's record is its own row (the family's row of its family position), not its lane index's
        assert records[index] == ("record", index, (700 + index, 800 + index, 0, 0, 0))
        assert ext.items[index].qb_home == live
        assert loops[index].q_source == msa.MODE_SPEC_B
    for index in set(range(4)) - set(live):
        assert loops[index].completed == [] and ext.items[index].qb_home is None
    assert parked == []  # a family has no riders
    assert used == [live, live]  # head and pass rows of the family's batch
    family_traces = ext.families[live].traces
    assert set(events) <= set(family_traces.handles()) and events  # only the family's traces replay
    assert ext.family_passes == Counter({live: 1}) and ext.batch_passes == 1


def test_no_device_a_set_without_a_family_takes_the_all_lane_batch_with_riders(monkeypatch) -> None:
    ext, loops, events, parked, used = _family_lanes(monkeypatch)
    records = ext.run_batch([1, 2])  # (1, 2) has no family here
    assert set(records) == {1, 2}
    assert records[2] == ("record", 2, (702, 802, 0, 0, 0))
    assert parked == [[1, 2]] and used == ["all", "all"]
    assert set(events) <= set(ext.batch_traces.handles())
    assert ext.items[1].qb_home == (0, 1, 2, 3)
    assert ext.family_passes == Counter({(0, 1, 2, 3): 1})


def test_no_device_a_logits_pass_replays_its_family(monkeypatch) -> None:
    """The W35 half passes (``run_batch_head`` / ``complete_batch``): the family's head, tail and draft, its rows by
    family position, and the head logits read from the family's head output."""

    ext, loops, events, parked, used = _family_lanes(monkeypatch)
    halves = ext.run_batch_head([3, 1], gather=False)
    assert set(halves) == {1, 3} and halves[3].head.next_token == 703 and halves[1].head.next_token == 701
    assert ext._head_family is ext.families[(1, 3)] and parked == []
    records = ext.complete_batch({1: (1, 701), 3: (1, 703)})
    assert records[1] == ("record", 1, (701, 801, 0, 0, 0)) and records[3] == ("record", 3, (703, 803, 0, 0, 0))
    assert used == [(1, 3), (1, 3)] and set(events) <= set(ext.families[(1, 3)].traces.handles())
    assert ext.family_passes == Counter({(1, 3): 1})
    assert loops[1].q_source == msa.MODE_SPEC_A  # vLLM's decisions: the pass's q rows are not read as q source B


def test_no_device_an_uncaptured_family_is_never_chosen(monkeypatch) -> None:
    ext, *_ = _family_lanes(monkeypatch)
    ext.families[(0, 2)].traces = None
    assert ext._family_for([2, 0]) is None
    assert ext._family_for([3, 1]) is ext.families[(1, 3)]
    assert ext._family_parts(None)[0] == (0, 1, 2, 3)


# --------------------------------------------------------------------------- the q source B rows


def _q_rows(monkeypatch, ext, width: int = 3):
    rows = {}
    keys = [(0, 1, 2, 3), *ext.families]
    for key in keys:
        batch = ext.batch if key == (0, 1, 2, 3) else ext.families[key].batch
        batch.wide_width = width
        batch.wide_row = SimpleNamespace(key=key)
        rows[key] = torch.full((len(key) * width,), -1.0)
    monkeypatch.setattr(ext, "_wide_values", lambda tensor: rows[tensor.key].clone())
    monkeypatch.setattr(ttnn, "from_torch", lambda values, **kwargs: values)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda values, tensor: rows.__setitem__(tensor.key, values.reshape(-1)))
    ext.mesh = SimpleNamespace(get_num_devices=lambda: 1)
    return rows


def test_no_device_q_rows_follow_a_lane_into_another_family(monkeypatch) -> None:
    ext, loops, *_ = _family_lanes(monkeypatch)
    rows = _q_rows(monkeypatch, ext)
    ext.run_batch([0, 1, 3])
    # the pass's draft lands each lane's q rows at its family position in (0, 1, 3)'s wide row
    rows[(0, 1, 3)] = torch.tensor([10.0, 10, 10, 11, 11, 11, 13, 13, 13])
    ext.run_batch([1, 3])  # lanes 1 and 3 move (positions 1, 2 -> 0, 1); lane 0 stays
    assert torch.equal(rows[(1, 3)], torch.tensor([11.0, 11, 11, 13, 13, 13]))
    assert ext.q_moves == 2 and ext.items[0].qb_home == (0, 1, 3)
    assert ext.items[1].qb_home == ext.items[3].qb_home == (1, 3)
    ext.run_batch([1, 3])  # the same family again: nothing moves
    assert ext.q_moves == 2
    # lane 0's own B=1 pass: its rows into its segment of the all-lane batch's wide row (its accept program's q_b)
    ext.home_q_source(0)
    assert torch.equal(rows[(0, 1, 2, 3)], torch.tensor([10.0, 10, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1]))
    assert ext.items[0].qb_home == (0, 1, 2, 3) and ext.q_moves == 3
    ext.home_q_source(0)
    assert ext.q_moves == 3


def test_no_device_q_rows_move_only_for_a_q_source_b(monkeypatch) -> None:
    ext, loops, *_ = _family_lanes(monkeypatch)
    _q_rows(monkeypatch, ext)
    ext.run_batch([0, 2])
    loops[0].q_source = msa.MODE_SPEC_A  # its last pass was its own B=1 pass: its q rows are its own (A)
    ext.home_q_source(0)
    ext.run_batch([0, 1, 3])  # lane 0 holds no q source B: nothing moves
    assert ext.q_moves == 0
    ext.home_q_source(2)  # lane 2's rows: (0, 2) -> the all-lane batch
    assert ext.q_moves == 1 and ext.items[2].qb_home == (0, 1, 2, 3)


def test_no_device_no_families_no_moves(monkeypatch) -> None:
    ext, loops, *_ = _family_lanes(monkeypatch, families=())
    _q_rows(monkeypatch, ext)
    ext.run_batch([0, 2])
    ext.home_q_source(0)
    assert ext.q_moves == 0 and ext.items[0].qb_home == (0, 1, 2, 3)


def test_no_device_a_wide_row_that_differs_between_devices_is_refused(monkeypatch) -> None:
    ext = lanes_module.Qwen38ChainMTPLanes.__new__(lanes_module.Qwen38ChainMTPLanes)
    shards = [torch.zeros(4), torch.tensor([0.0, 0, 1, 0])]
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda tensor: shards)
    monkeypatch.setattr(ttnn, "to_torch", lambda shard: shard)
    with pytest.raises(lanes_module.Qwen38ChainMTPLanesError):
        ext._wide_values(object())
    shards[1] = torch.zeros(4)
    assert torch.equal(ext._wide_values(object()), torch.zeros(4))


# --------------------------------------------------------------------------- the refusal


def test_no_device_families_are_refused_when_the_spare_would_drop_below_the_floor(monkeypatch, capsys) -> None:
    ext = lanes_module.Qwen38ChainMTPLanes(4, batch=True)
    ext.mesh, ext.model = SimpleNamespace(), SimpleNamespace()
    ext.batch = SimpleNamespace(sampled=True)
    ext.dram["batch_allocated_bytes_per_bank"] = 4_000_000
    allocated: list = []
    monkeypatch.setattr(mtp_batch, "allocate_batch_state", lambda *args, **kwargs: allocated.append(1))
    gb = 1_000_000_000
    chain = SimpleNamespace(expert_residency={"workspace_bytes_per_device": 1 * gb, "trace_bytes_per_device": 0})
    # 8 banks: the states ~4 MB x 8 x 24 / 4 = 192 MB, the traces 24 x 16 MiB = 403 MB
    monkeypatch.setattr(lanes_module.hybrid_module, "dram_free_bytes_per_device", lambda mesh: (int(1.9 * gb), 8, 0))
    ext._warm_families(chain)
    assert allocated == [] and ext.families == {} and ext.subset_families is False
    report = ext.family_report
    assert report["enabled"] is False and "leave" in report["reason"] and report["lane_slots"] == 24
    assert '"event": "mtp_lanes_subset_families"' in capsys.readouterr().out
