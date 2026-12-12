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


# --------------------------------------------------------------------------- SU3: the reused B=1 references


def _warm_lanes(monkeypatch, *, lanes: int = 4, mode: str | None = None, warm_equal=lambda key: True, refs=None):
    """A paged 4-lane extension with every device step recorded: the canonical resets (imports, zero fills, table
    writes, seeds), the B=1 reference computations and each family's ``warm_batch`` call with its references."""

    if mode is None:
        monkeypatch.delenv(lanes_module.FAMILY_B1_ENV, raising=False)
    else:
        monkeypatch.setenv(lanes_module.FAMILY_B1_ENV, mode)
    monkeypatch.delenv("QWEN38_MTP_BATCH_WARM_STRICT", raising=False)
    events: list[tuple] = []
    ext = lanes_module.Qwen38ChainMTPLanes(lanes, batch=True)
    # the D15 roots buffers are a device allocation: none in this host-only model
    monkeypatch.setattr(mtp_v2, "allocate_head_roots", lambda model, *, label: None)
    ext.mesh = SimpleNamespace()
    ext.paged = True
    ext.dram["batch_allocated_bytes_per_bank"] = 0

    class _View:
        def __init__(self, index):
            self.index = index

        def write(self, ids):
            events.append(("table", self.index, tuple(ids)))

    views = [_View(index) for index in range(lanes)]
    ext.items = [
        lanes_module.Qwen38MTPLane(index=index, state=f"s{index}", mtp=SimpleNamespace(verify=f"v{index}", draft=f"d{index}"), view=views[index])
        for index in range(lanes)
    ]  # fmt: skip
    batch_lane = lambda index: SimpleNamespace(index=index, state=f"s{index}", verify=f"v{index}", draft=f"d{index}", view=views[index])
    ext.batch = SimpleNamespace(sampled=True, rows=K + 1, lanes=[batch_lane(index) for index in range(lanes)])
    ext.model = SimpleNamespace(paged_chain=SimpleNamespace(copy_blocks=lambda pairs: events.append(("zero", tuple(pairs)))))
    monkeypatch.setattr(ext, "_copy_into", lambda lane, *, position: events.append(("import", lane.index, position)))
    monkeypatch.setattr(
        mtp_v2, "seed_verify_state_inplace", lambda model, state, verify, *, position: events.append(("seed", verify, position))
    )
    monkeypatch.setattr(lanes_module.hybrid_module, "dram_free_bytes_per_device", lambda mesh: (100 << 30, 8, 0))
    monkeypatch.setattr(lanes_module, "_dram_allocated_per_bank", lambda mesh: 0)
    monkeypatch.setattr(lanes_module.ttnn, "synchronize_device", lambda mesh: None)

    def allocate(model, members, **kwargs):
        lanes_of = [batch_lane(int(verify[1:])) for _state, verify, _draft, _view in members]
        return SimpleNamespace(sampled=True, rows=K + 1, lanes=lanes_of, moe_instances=lambda: [])

    monkeypatch.setattr(mtp_batch, "allocate_batch_state", allocate)
    monkeypatch.setattr(mtp_batch, "release_batch_state", lambda batch: events.append(("release",)))
    # a lane's reference names the lane (and, from ``refs``, the call number: a reference that moves between calls)
    calls = Counter()

    def b1_references(model, lanes_, *, rows, sampled, paged_view, restart):
        out_passes, out_heads = [], []
        for lane in lanes_:
            restart()
            calls[lane.index] += 1
            token = (refs or (lambda index, call: 1885))(lane.index, calls[lane.index])
            events.append(("b1", lane.index))
            out_passes.append([1, token, 2, [3] * rows, [token] * rows])
            out_heads.append(mtp_v2.Qwen38TTNNVerifyHeadReadback(1, token, (token,) * rows, torch.zeros(rows, 4)))
        return out_passes, out_heads

    monkeypatch.setattr(mtp_batch, "b1_references", b1_references)
    monkeypatch.setattr(mtp_batch, "restart_lane", lambda model, lane: events.append(("restart", lane.index)))
    warms: dict = {}

    def warm_batch(model, batch, *, paged_view, sampling=None, references=None):
        key = tuple(lane.index for lane in batch.lanes)
        warms[key] = references
        events.append(("warm", key))
        return {"equal": warm_equal(key), "b1": [] if references is None else references[0]}

    monkeypatch.setattr(mtp_batch, "warm_batch", warm_batch)
    return ext, events, warms, calls


def test_no_device_family_b1_switch_values(monkeypatch) -> None:
    env = lanes_module.FAMILY_B1_ENV
    monkeypatch.delenv(env, raising=False)
    assert lanes_module.family_b1_from_env() == "reuse"
    for value, expected in (("", "reuse"), ("1", "reuse"), ("check", "check"), ("0", "recompute")):
        monkeypatch.setenv(env, value)
        assert lanes_module.family_b1_from_env() == expected
    monkeypatch.setenv(env, "2")
    with pytest.raises(ValueError):
        lanes_module.family_b1_from_env()


def test_no_device_families_reuse_one_reference_per_lane_on_the_canonical_state(monkeypatch) -> None:
    ext, events, warms, calls = _warm_lanes(monkeypatch)
    ext._warm_families(SimpleNamespace(expert_residency={}, sampling=None))
    assert ext.family_report["enabled"] is True and len(ext.families) == 10
    assert ext.family_report["b1"]["mode"] == "reuse" and ext.family_report["b1"]["reference_tokens"] == [1885] * 4
    assert dict(calls) == {0: 1, 1: 1, 2: 1, 3: 1}  # one B=1 reference per lane, not one per family slot (24)
    for key, references in warms.items():  # every family compares against its members' references, in its order
        passes, heads = references
        assert len(passes) == len(heads) == len(key) and all(row[1] == 1885 for row in passes)
    # every warm (the references' and each family's) starts on the canonical state of exactly its lanes: imported at
    # P 0, their own blocks zero-filled, the table that block, the verify state seeded
    starts = [i for i, event in enumerate(events) if event[0] in ("b1", "warm")]
    firsts = [i for i in starts if events[i][0] == "warm" or i == 0 or events[i - 1][0] != "b1"]
    for start in firsts:
        key = events[start][1] if events[start][0] == "warm" else (events[start][1],)
        if events[start][0] == "b1":
            start -= 1  # its restart
        prefix = events[max(0, start - 3 * len(key) - 1) : start]
        assert [e for e in prefix if e[0] == "import"] == [("import", index, 0) for index in key]
        assert ("zero", tuple((qsa_paged_zero(), 1 + index) for index in key)) in prefix
        assert [e for e in prefix if e[0] == "table"] == [("table", index, (1 + index,)) for index in key]
        assert [e for e in prefix if e[0] == "seed"] == [("seed", f"v{index}", 0) for index in key]
    # the blocks zero-filled again at the end and every lane imported
    tail = events[-5:]
    assert tail[0] == ("zero", tuple((qsa_paged_zero(), 1 + index) for index in range(4)))
    assert tail[1:] == [("import", index, 0) for index in range(4)]


def qsa_paged_zero() -> int:
    return lanes_module.qsa_paged.ZERO_FILL


def test_no_device_a_family_that_differs_from_the_reused_references_refuses_every_family(monkeypatch) -> None:
    ext, events, warms, calls = _warm_lanes(monkeypatch, warm_equal=lambda key: key != (1, 3))
    ext._warm_families(SimpleNamespace(expert_residency={}, sampling=None))
    assert ext.families == {} and ext.subset_families is False
    assert ext.family_report["enabled"] is False and "(1, 3)" in ext.family_report["reason"]
    monkeypatch.setenv("QWEN38_MTP_BATCH_WARM_STRICT", "1")
    ext, events, warms, calls = _warm_lanes(monkeypatch, warm_equal=lambda key: key != (1, 3))
    monkeypatch.setenv("QWEN38_MTP_BATCH_WARM_STRICT", "1")
    with pytest.raises(lanes_module.Qwen38ChainMTPLanesError):
        ext._warm_families(SimpleNamespace(expert_residency={}, sampling=None))


def test_no_device_check_mode_refuses_when_a_lanes_reference_moves_between_families(monkeypatch) -> None:
    # lane 2's third computation (its second family) differs: the canonical state would not be one
    ext, events, warms, calls = _warm_lanes(
        monkeypatch, mode="check", refs=lambda index, call: 14 if (index, call) == (2, 3) else 1885
    )
    ext._warm_families(SimpleNamespace(expert_residency={}, sampling=None))
    assert ext.families == {} and ext.family_report["enabled"] is False
    b1 = ext.family_report["b1"]
    assert b1["check_equal"] is False and b1["check"]["0+2"]["equal"] == [True, True]
    assert b1["check"]["1+2"] == {"equal": [True, False], "tokens": [1885, 14]}
    assert len(b1["check"]) == 10  # every family checked before the verdict
    # unchanged references: check mode keeps the families, each family recomputed its members' references
    ext, events, warms, calls = _warm_lanes(monkeypatch, mode="check")
    ext._warm_families(SimpleNamespace(expert_residency={}, sampling=None))
    assert ext.family_report["enabled"] is True and "check_equal" not in ext.family_report["b1"]
    assert dict(calls) == {index: 1 + 6 for index in range(4)}  # once + one per family it is in (6 of the 10)


def test_no_device_recompute_mode_and_flat_lanes_keep_the_per_family_references(monkeypatch) -> None:
    ext, events, warms, calls = _warm_lanes(monkeypatch, mode="0")
    ext._warm_families(SimpleNamespace(expert_residency={}, sampling=None))
    assert ext.family_report["enabled"] is True and ext.family_report["b1"] == {"mode": "recompute"}
    assert all(references is None for references in warms.values()) and not calls
    assert not [e for e in events if e[0] in ("zero", "seed")]
    ext, events, warms, calls = _warm_lanes(monkeypatch)
    ext.paged = False
    for lane in ext.items:
        lane.view = None
    ext._warm_families(SimpleNamespace(expert_residency={}, sampling=None))
    assert ext.family_report["b1"] == {"mode": "recompute"} and all(r is None for r in warms.values())


@pytest.mark.parametrize("differs", [False, True])
def test_no_device_warm_batch_with_given_references_runs_no_b1_pass_and_still_compares(monkeypatch, differs) -> None:
    """``warm_batch(references=...)``: no B=1 pass (the references were computed on the same canonical state), the
    batch pass rows compared against them all the same: one differing reference makes the warm unequal."""

    import contextlib

    reset = lambda *args: None
    lanes = [
        SimpleNamespace(verify=f"v{u}", draft=f"d{u}", view=u, state=SimpleNamespace(position=SimpleNamespace(read=lambda: 0, reset=reset)))
        for u in range(3)
    ]  # fmt: skip
    batch = SimpleNamespace(rows=K + 1, sampled=False, lanes=lanes)
    released = SimpleNamespace(release_tensors=lambda: None)
    readback = lambda token: SimpleNamespace(accepted=1, next_token=token, first_draft=6, argmaxes=list(range(K + 1)))
    rows = [(readback(1885), [1] * (K + 1)) for _ in lanes]
    b1_calls: list = []
    monkeypatch.setattr(mtp_v2, "write_verify_inputs", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "forward_verify", lambda *args, **kwargs: b1_calls.append(1))
    monkeypatch.setattr(mtp_batch, "forward_verify_batch", lambda *args, **kwargs: released)
    monkeypatch.setattr(mtp_batch, "forward_draft_batch", lambda *args, **kwargs: None)
    monkeypatch.setattr(mtp_batch, "read_batch_pass_rows", lambda batch_: rows)
    monkeypatch.setattr(mtp_batch, "forward_commit_batch", lambda *args, **kwargs: None)
    monkeypatch.setattr(mtp_batch, "spec_accept_batch_ready", lambda batch_: False)
    monkeypatch.setattr(mtp_batch.ttnn, "synchronize_device", lambda mesh: None)
    model = SimpleNamespace(mesh_device=None)
    references = [mtp_batch._pass_summary(readback(1885), [1] * (K + 1), K + 1) for _ in lanes]
    if differs:
        references[1] = mtp_batch._pass_summary(readback(14), [1] * (K + 1), K + 1)
    report = mtp_batch.warm_batch(
        model, batch, paged_view=lambda view: contextlib.nullcontext(), references=(references, [])
    )
    assert b1_calls == [] and report["b1_reused"] is True and report["b1"] == references
    assert report["fused_equal"] == [True, not differs, True] and report["equal"] is (not differs)
    with pytest.raises(mtp_batch.Qwen38MTPBatchError):  # a reference per lane (and a head reference when sampled)
        mtp_batch.warm_batch(model, batch, paged_view=lambda view: contextlib.nullcontext(), references=(references[:2], []))
