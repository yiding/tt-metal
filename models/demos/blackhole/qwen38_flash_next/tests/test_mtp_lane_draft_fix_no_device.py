# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D15 (lab note ``2026-11-28 - q38fn d15 mtp lane draft``), without a device: the lane draft fix's switch and the
roots buffer plumbing.

* ``QWEN38_MTP_LANE_DRAFT_FIX`` is on by default (D15b; unset or empty), 0 is the old capture (the split heads'
  roots allocated inside the capture), anything else is refused; the lanes' ``draft_fix`` argument overrides the environment;
* the split head (B=1 and batch) and its capture take a ``roots_into`` / ``head_roots`` buffer, None by default (the
  head's own allocation, unchanged);
* ``land_roots`` copies the roots into the persistent buffer, returns that buffer and frees the head's own roots; a
  buffer of another shape or dtype is refused.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_mtp_lanes as chain_lanes
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2


def test_no_device_lane_draft_fix_switch(monkeypatch) -> None:
    monkeypatch.delenv(chain_lanes.LANE_DRAFT_FIX_ENV, raising=False)
    assert chain_lanes.lane_draft_fix_from_env() is True
    assert chain_lanes.Qwen38ChainMTPLanes(2).draft_fix is True
    assert chain_lanes.Qwen38ChainMTPLanes(2, draft_fix=False).draft_fix is False
    monkeypatch.setenv(chain_lanes.LANE_DRAFT_FIX_ENV, "")
    assert chain_lanes.lane_draft_fix_from_env() is True
    monkeypatch.setenv(chain_lanes.LANE_DRAFT_FIX_ENV, "1")
    assert chain_lanes.lane_draft_fix_from_env() is True
    assert chain_lanes.Qwen38ChainMTPLanes(2).draft_fix is True
    assert chain_lanes.Qwen38ChainMTPLanes(2, draft_fix=False).draft_fix is False
    monkeypatch.setenv(chain_lanes.LANE_DRAFT_FIX_ENV, "0")
    assert chain_lanes.lane_draft_fix_from_env() is False
    assert chain_lanes.Qwen38ChainMTPLanes(2).draft_fix is False
    assert chain_lanes.Qwen38ChainMTPLanes(2, draft_fix=True).draft_fix is True
    monkeypatch.setenv(chain_lanes.LANE_DRAFT_FIX_ENV, "on")
    with pytest.raises(ValueError):
        chain_lanes.lane_draft_fix_from_env()


def test_no_device_head_roots_parameters_default_to_main() -> None:
    for function, name in (
        (mtp_v2.forward_verify_head, "roots_into"),
        (mtp_v2.capture_verify_head, "roots_into"),
        (mtp_batch.forward_verify_head_batch, "roots_into"),
        (mtp_batch.capture_batch, "head_roots"),
    ):
        parameter = inspect.signature(function).parameters[name]
        assert parameter.default is None and parameter.kind is inspect.Parameter.KEYWORD_ONLY, function.__name__


class _Tensor:
    def __init__(self, key: int, shape=mtp_v2.RESIDUAL_ROWS_SHAPE, dtype="bf16") -> None:
        self.key, self.shape, self.dtype = key, tuple(shape), dtype
        self.tensor_id = key

    def device(self) -> str:
        return "mesh"


def test_no_device_land_roots_copies_into_the_persistent_buffer(monkeypatch) -> None:
    copies, freed = [], []
    monkeypatch.setattr(mtp_v2, "_shape", lambda tensor: tensor.shape)
    monkeypatch.setattr(mtp_v2, "tensor_metadata", lambda tensor: f"{tensor.dtype} {list(tensor.shape)}")
    monkeypatch.setattr(mtp_v2, "_deallocate", lambda *tensors: freed.extend(tensors))
    fake_ttnn = SimpleNamespace(copy=lambda source, target: copies.append((source, target)) or target)
    monkeypatch.setattr(mtp_v2, "ttnn", fake_ttnn)
    residual, buffer = _Tensor(1), _Tensor(2)
    assert mtp_v2.land_roots(residual, buffer) is buffer
    assert copies == [(residual, buffer)] and freed == [residual]
    with pytest.raises(RuntimeError):
        mtp_v2.land_roots(_Tensor(3), _Tensor(4, shape=(1, 4, 1, 640)))
    with pytest.raises(RuntimeError):
        mtp_v2.land_roots(_Tensor(5), _Tensor(6, dtype="fp32"))
    # a copy that lands elsewhere is refused
    fake_ttnn.copy = lambda source, target: _Tensor(99)
    with pytest.raises(RuntimeError):
        mtp_v2.land_roots(_Tensor(7), _Tensor(8))
