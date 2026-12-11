# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""LP1: D14's batch logprobs verify reads each live lane's head logits rows at the lane's position among the batch
head's members (``head_members``), not at its lane index. A Design A subset family's head holds its lanes' rows only,
so a non-prefix live set ({0, 2}, {1, 3}) used to slice past the rows (an empty slice: the serve died in vLLM's
logprobs arithmetic) or into a neighbour's rows. The fake lays heads out as a family does (``families_layout``)."""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_batch_no_device import BatchLoop, make_adapter
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import K, plugin_spec
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import prompt
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch

ROWS = K + 1


@pytest.fixture(autouse=True)
def _spec_types(monkeypatch):
    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: plugin_spec)
    monkeypatch.setattr(mtp_batch, "spec_types", lambda: plugin_spec)


def _run(placement: dict[str, tuple[int, int, object]], *, lanes: int, families: bool, record=None):
    """Requests ``name -> (slot, max_tokens, params)`` (``"host"``: a greedy logprobs request), added in slot order, on
    an argmax-logprobs loop over ``lanes`` lanes; short requests finish early and leave the others' lanes live."""

    adapter, _, ext = make_adapter(lanes, spread=True, batch=True)
    ext.families_layout = families
    if record is not None:
        original = ext.complete_batch

        def complete_batch(decisions, *, under_tail=None):
            if under_tail is None:
                return original(decisions, under_tail=None)

            def wrapped(full):
                start = len(record["rows"])
                under_tail(full)
                record["calls"].append((ext.members, full, record["rows"][start:]))

            return original(decisions, under_tail=wrapped)

        ext.complete_batch = complete_batch
    loop = BatchLoop(adapter, argmax_logprobs=2)
    for name, (slot, max_tokens, params) in sorted(placement.items(), key=lambda item: item[1][0]):
        loop.add(name, prompt(40 + 7 * slot, seed=60 + slot), max_tokens, params=params, slot=slot)
    done = loop.run()
    return done, loop.logprob_rows, adapter, ext


PLACEMENTS = {
    # lanes 0 and 2 live (lane 1's request ends after its first verify): the {0, 2} family
    "0,2": ({"a": (0, 40, None), "x": (1, 2, None), "h": (2, 40, "host")}, (0, 2)),
    # lanes 1 and 3 live (lanes 0 and 2 end early): the {1, 3} family
    "1,3": ({"y": (0, 2, None), "a": (1, 40, None), "z": (2, 2, None), "h": (3, 40, "host")}, (1, 3)),
}


@pytest.mark.parametrize("key", sorted(PLACEMENTS))
def test_no_device_lp1_non_prefix_family_logprobs_match_the_all_lane_layout(key) -> None:
    placement, family = PLACEMENTS[key]
    done_f, rows_f, adapter, ext = _run(placement, lanes=4, families=True)
    assert family in ext.members_seen, ext.members_seen  # the non-prefix family's head served a logprobs step
    assert adapter.counters["logprob_batch_steps"] > 0 and adapter.counters["logprob_argmax_mismatch"] == 0
    done_a, rows_a, _, ext_a = _run(placement, lanes=4, families=False)
    assert set(ext_a.members_seen) == {(0, 1, 2, 3)}
    assert done_f == done_a
    assert rows_f == rows_a and rows_f["h"]


def test_no_device_lp1_single_live_lane_two_is_the_lane_path() -> None:
    """Lane 2 alone (its neighbours ended): no batch head (``_logprobs_batch`` needs two live lanes)."""

    placement = {"x": (0, 2, None), "y": (1, 2, None), "h": (2, 30, "host")}
    done_f, rows_f, adapter, ext = _run(placement, lanes=4, families=True)
    done_a, rows_a, _, _ = _run(placement, lanes=4, families=False)
    assert done_f == done_a and rows_f == rows_a and rows_f["h"]
    assert all(members != (2,) for members in ext.members_seen)


@pytest.mark.parametrize("lanes, families", [(2, False), (4, True), (4, False)])
def test_no_device_lp1_prefix_sets_take_the_same_rows_as_before(monkeypatch, lanes, families) -> None:
    """Prefix live sets {0..n-1} (the all-lane batch, or a {0, 1} family of four lanes): each lane's rows are exactly
    ``full[lane * R : (lane + 1) * R]``, the slice before LP1."""

    record = {"rows": [], "calls": []}
    original = mtp_batch._vllm_rows

    def vllm_rows(rows):
        record["rows"].append(rows.clone())
        return original(rows)

    monkeypatch.setattr(mtp_batch, "_vllm_rows", vllm_rows)
    placement = {"a": (0, 40, None), "h": (1, 40, "host")}
    _run(placement, lanes=lanes, families=families, record=record)
    assert record["calls"]
    for members, full, taken in record["calls"]:
        assert members[: 2] == (0, 1)
        before = [full[lane * ROWS : (lane + 1) * ROWS] for lane in (0, 1)]
        assert len(taken) == 2 and all(torch.equal(x, y) for x, y in zip(taken, before))


def test_no_device_lp1_rows_outside_the_members_raise() -> None:
    """A head whose rows do not cover a live lane raises (no silent empty slice)."""

    placement = {"a": (0, 40, None), "x": (1, 2, None), "h": (2, 40, "host")}
    adapter, _, ext = make_adapter(4, spread=True, batch=True)
    ext.families_layout = True
    ext.head_members = lambda: (0, 1)  # a wrong member list: lane 2's rows are not there
    loop = BatchLoop(adapter, argmax_logprobs=2)
    for name, (slot, max_tokens, params) in sorted(placement.items(), key=lambda item: item[1][0]):
        loop.add(name, prompt(40 + 7 * slot, seed=60 + slot), max_tokens, params=params, slot=slot)
    with pytest.raises(Exception, match="members"):
        loop.run()


def test_no_device_lp1_chain_head_members_follow_the_head_family() -> None:
    """``Qwen38ChainMTPLanes.head_members``: the last head's family's lanes in row order, every lane for the all-lane
    batch (the layout ``read_head_logits`` reads)."""

    from types import SimpleNamespace

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_mtp_lanes import Qwen38ChainMTPLanes

    ext = object.__new__(Qwen38ChainMTPLanes)
    ext.items = [object()] * 4
    ext.batch, ext.batch_traces = object(), object()
    ext._head_family = None
    assert ext.head_members() == (0, 1, 2, 3)
    ext._head_family = SimpleNamespace(lanes=(1, 3), batch=object(), traces=object())
    assert ext.head_members() == (1, 3)
