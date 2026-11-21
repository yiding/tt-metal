# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""V2: the chain configuration, its plan and the device-side steps' wiring (no device)."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_build as build
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as chat_session
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38ResidentContext
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE

ROOT = Path("/nonexistent/qwen38")
HYBRID = TP_SIZE != 4


def config(**overrides) -> build.Qwen38ChainConfig:
    fields = dict(
        checkpoint=ROOT / "checkpoint",
        component_cache_root=ROOT / "components",
        routed_bf4_scratch_root=ROOT / "bf4",
        model_io_cache_root=ROOT / "model-io",
    )
    fields.update(overrides)
    return build.Qwen38ChainConfig(**fields)


def plan(streamed: bool = True, slabs=(2048, 512), **overrides) -> build.Qwen38ChainPlan:
    return build.chain_plan(config(**overrides), streamed_wanted=lambda: streamed, slab_rows_from_env=lambda: slabs)


def server_derivation(*, mtp, sampling, lanes, prepare_only, streamed_wanted, slabs, device_accept=False):
    """The server's inline derivation before V2 (qwen38_chat_server.main at 1292f91a), verbatim in logic, except the
    queue count: since V5 (user decision 2026-11-21) the TP1 / TP2 chain always opens two queues, where the old rule
    opened one without MTP and without the streamed prefill."""

    mtp_sampled = mtp is not None and bool(sampling)
    hybrid_slabs = slabs if TP_SIZE != 4 and streamed_wanted else ()
    mtp_ple_early = mtp is not None
    if lanes:
        mtp_ple_early = False
    streamed_prefill = streamed_wanted and not prepare_only
    return {
        "command_queues": 2 if TP_SIZE != 4 or mtp_ple_early or streamed_prefill else 1,
        "streamed_prefill_cq": 1 if streamed_prefill else None,
        "mtp_ple_early": mtp_ple_early,
        "mtp_sampled": mtp_sampled,
        "slab_rows": hybrid_slabs or None,
        "verify_forms": chat_session.mtp_verify_forms(mtp_sampled, device_accept),
    }


CASES = [
    dict(mtp=None, sampling=True, lanes=False, prepare_only=False, streamed_wanted=True),
    dict(mtp=None, sampling=False, lanes=False, prepare_only=False, streamed_wanted=False),
    dict(mtp=4, sampling=False, lanes=False, prepare_only=False, streamed_wanted=True),
    dict(mtp=4, sampling=True, lanes=False, prepare_only=False, streamed_wanted=True),
    dict(mtp=3, sampling=False, lanes=False, prepare_only=False, streamed_wanted=False),
    dict(mtp=None, sampling=True, lanes=False, prepare_only=True, streamed_wanted=True),
]


@pytest.mark.skipif(not HYBRID, reason="the hybrid TP1 / TP2 chain's form")
@pytest.mark.parametrize("case", CASES, ids=lambda case: "-".join(f"{k}={v}" for k, v in case.items()))
def test_no_device_plan_matches_the_server_derivation(case) -> None:
    expected = server_derivation(**case, slabs=(2048, 512))
    got = plan(
        streamed=case["streamed_wanted"],
        mtp=case["mtp"],
        sampling=case["sampling"],
        lanes=case["lanes"],
        prepare_only=case["prepare_only"],
    )
    assert got.command_queues == expected["command_queues"]
    assert got.streamed_prefill_cq == expected["streamed_prefill_cq"]
    assert got.mtp_ple_early == expected["mtp_ple_early"]
    assert got.mtp_sampled == expected["mtp_sampled"]
    assert got.slab_rows == expected["slab_rows"]
    assert got.verify_forms == expected["verify_forms"]
    kwargs = got.construct_kwargs()
    assert kwargs["long_chunks"] is True  # the hybrid chain always takes the 128-row chunks
    assert kwargs["chunked_prefill"] is True
    assert kwargs["mtp"] == case["mtp"]
    assert kwargs["streamed_prefill_cq"] == expected["streamed_prefill_cq"]
    assert set(kwargs) == {
        "chunked_prefill",
        "sampling",
        "bf4_stage_limit",
        "long_chunks",
        "slab_rows",
        "mtp",
        "mtp_gdn_anchor",
        "device_sampler",
        "mtp_sampled",
        "mtp_device_accept",
        "mtp_ple_early",
        "streamed_prefill_cq",
        "stream_min_rows",  # U21: the streamed cutoff (None: QWEN38_STREAM_MIN_ROWS, else the default)
    }


def test_no_device_construct_kwargs_are_construct_chains_parameters() -> None:
    parameters = set(inspect.signature(chat_session.construct_chain).parameters)
    assert set(plan().construct_kwargs()) <= parameters
    assert {"marker", "warm_hook"} <= parameters


@pytest.mark.skipif(not HYBRID, reason="the hybrid TP1 / TP2 chain's queues")
@pytest.mark.parametrize("queues", [1, 3, 0])
def test_no_device_the_hybrid_chain_refuses_anything_but_two_queues(queues) -> None:
    # user decision 2026-11-21: two command queues, no one-queue option (V4 found both one-queue forms broken)
    with pytest.raises(build.Qwen38ChainConfigError, match="command_queues") as caught:
        plan(command_queues=queues)
    if queues == 1:
        assert "--additional-config" in str(caught.value) and '"num_command_queues": 2' in str(caught.value)


@pytest.mark.skipif(not HYBRID, reason="the hybrid TP1 / TP2 chain's queues")
@pytest.mark.parametrize("queues", [None, 2])
@pytest.mark.parametrize("mtp", [None, 4])
@pytest.mark.parametrize("streamed", [True, False])
def test_no_device_the_hybrid_chain_always_runs_on_two_queues(queues, mtp, streamed) -> None:
    got = plan(command_queues=queues, mtp=mtp, streamed=streamed)
    assert got.command_queues == 2 and got.notes == ()
    assert got.streamed_prefill == streamed and got.streamed_prefill_cq == (1 if streamed else None)
    assert got.mtp_ple_early == (mtp is not None)
    assert got.construct_kwargs()["streamed_prefill_cq"] == got.streamed_prefill_cq


@pytest.mark.skipif(HYBRID, reason="the TP4 chain's derivation")
def test_no_device_tp4_keeps_its_queue_derivation() -> None:
    assert plan(command_queues=None).command_queues == 1
    assert plan(command_queues=None, mtp=4).command_queues == 2
    one = plan(command_queues=1, mtp=4)
    assert (one.command_queues, one.mtp_ple_early) == (1, False) and one.notes
    assert plan(command_queues=None, lanes=True, mtp=4).command_queues == 1  # the lanes run the one-queue form


@pytest.mark.skipif(not HYBRID, reason="the hybrid chain's slab forms")
def test_no_device_explicit_slab_rows_and_streamed_switch_override_the_environment() -> None:
    assert plan(hybrid_slab_rows=(512,)).slab_rows == (512,)
    off = build.chain_plan(
        config(streamed_prefill=False), streamed_wanted=lambda: True, slab_rows_from_env=lambda: (2048,)
    )
    assert (off.streamed_prefill, off.slab_rows, off.streamed_prefill_cq) == (False, None, None)


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(tp=3), "TP3"),
        (dict(allocated_context=1000), "allocated_context"),
        (dict(prefill_mode="eager"), "prefill_mode"),
        (dict(mtp=7), "mtp"),
        (dict(mtp_gdn_anchor="layer9"), "mtp_gdn_anchor"),
        (dict(device_sampler=True, sampling=False), "device sampler"),
        (dict(command_queues=3), "command_queues"),
        (dict(bf4_stage_limit=0), "bf4_stage_limit"),
        (dict(mtp_device_accept=True, mtp=4, sampling=False), "split verify"),
        (dict(prefill_slab=100), "prefill_slab"),
    ],
)
def test_no_device_plan_refuses_by_name(overrides, message) -> None:
    with pytest.raises(build.Qwen38ChainConfigError, match=message):
        plan(**overrides)


@pytest.mark.skipif(not HYBRID, reason="TP4 serves lanes")
def test_no_device_lanes_are_refused_off_tp4() -> None:
    with pytest.raises(build.Qwen38ChainConfigError, match="lanes"):
        plan(lanes=True, mtp=4)


def test_no_device_checks_are_on_by_default() -> None:
    default = config()
    assert default.verify_locks and default.verify_route
    assert plan().summary()["verify_locks"] is True


def test_no_device_build_chain_passes_the_plan_to_construct_chain(monkeypatch) -> None:
    seen = {}

    def fake_construct_chain(prepared, mesh, **kwargs):
        seen.update(prepared=prepared, mesh=mesh, **kwargs)
        return "chain"

    monkeypatch.setattr(chat_session, "construct_chain", fake_construct_chain)
    the_plan = plan(mtp=4)
    hook = lambda chain: None  # noqa: E731
    assert build.build_chain(the_plan, "prepared", "mesh", marker=print, warm_hook=hook) == "chain"
    assert seen["prepared"] == "prepared" and seen["mesh"] == "mesh"
    assert seen["warm_hook"] is hook and seen["marker"] is print
    for key, value in the_plan.construct_kwargs().items():
        assert seen[key] == value


def test_no_device_open_chain_mesh_carries_the_queue_count_and_lock_switch(monkeypatch) -> None:
    seen = {}

    def fake_open(marker, profile, *, command_queues, verify_locks):
        seen.update(profile=profile, command_queues=command_queues, verify_locks=verify_locks)
        return "mesh", {}

    monkeypatch.setattr(chat_session, "open_partition_b_mesh", fake_open)
    the_plan = plan(command_queues=None, mtp=None, streamed=False, verify_locks=False)
    assert build.open_chain_mesh(the_plan, "profile", marker=print) == ("mesh", {})
    assert seen == {"profile": "profile", "command_queues": the_plan.command_queues, "verify_locks": False}
    assert the_plan.command_queues == (2 if HYBRID else 1)


def test_no_device_open_partition_b_mesh_keeps_the_lock_proof_by_default() -> None:
    parameter = inspect.signature(chat_session.open_partition_b_mesh).parameters["verify_locks"]
    assert parameter.default is True
    source = inspect.getsource(chat_session.open_partition_b_mesh)
    assert "verify_inherited_locks(hardware_profile) if verify_locks else None" in source


class FakeMesh:
    def __init__(self, shape=MESH_SHAPE, ids=None):
        self.shape = shape
        self.ids = list(range(TP_SIZE)) if ids is None else ids
        self.program_cache = False

    def get_num_devices(self):
        return self.shape[0] * self.shape[1]

    def get_device_ids(self):
        return list(self.ids)

    def enable_program_cache(self):
        self.program_cache = True


def test_no_device_adopt_mesh_reads_the_ids_and_enables_the_program_cache() -> None:
    mesh = FakeMesh()
    record = build.adopt_mesh(config(verify_route=False), mesh, hardware_profile=object())
    assert record == {"physical_ids": list(range(TP_SIZE)), "route_verified": False}
    assert mesh.program_cache


def test_no_device_adopt_mesh_refuses_the_wrong_shape() -> None:
    with pytest.raises(Qwen38ChatChainError, match="needs a"):
        build.adopt_mesh(config(), FakeMesh(shape=(1, TP_SIZE + 1)))


def test_no_device_adopt_mesh_checks_the_route_when_asked(monkeypatch) -> None:
    ids = list(reversed(range(TP_SIZE)))
    route = tuple(range(TP_SIZE))
    profile = SimpleNamespace(route=route, lane="test lane")
    monkeypatch.setattr(chat_session, "resolve_route", lambda p: (p, {"route_derivation": "fake"}))
    if TP_SIZE > 1:
        with pytest.raises(Qwen38ChatChainError, match="route"):
            build.adopt_mesh(config(), FakeMesh(ids=ids), hardware_profile=profile)
        # skipped on request
        assert build.adopt_mesh(config(verify_route=False), FakeMesh(ids=ids), hardware_profile=profile)[
            "physical_ids"
        ] == list(ids)
    record = build.adopt_mesh(config(), FakeMesh(ids=list(route)), hardware_profile=profile)
    assert record["route_verified"] is True


def fake_chain_and_session(the_plan, **changes):
    config_ = the_plan.config
    chain = SimpleNamespace(allocated_context=config_.allocated_context)
    sampling = None if not config_.sampling else SimpleNamespace(sampler=object() if config_.device_sampler else None)
    mtp = None if config_.mtp is None else SimpleNamespace(sampled=the_plan.mtp_sampled, device_accept=False)
    session = SimpleNamespace(
        prefill_mode=config_.prefill_mode,
        sampling=sampling,
        mtp=mtp,
        context_limit=Qwen38ResidentContext(config_.allocated_context).context_limit,
    )
    for key, value in changes.items():
        target, name = key.split(".")
        setattr(chain if target == "chain" else session, name, value)
    return chain, session


def test_no_device_check_chain_accepts_the_planned_chain_and_names_each_difference() -> None:
    the_plan = plan(sampling=True, device_sampler=True)
    build.check_chain(the_plan, *fake_chain_and_session(the_plan))
    for change, message in (
        ({"chain.allocated_context": 65536}, "allocated context"),
        ({"session.prefill_mode": "teacher_forced"}, "prefill mode"),
        ({"session.sampling": None}, "sampling"),
        ({"session.mtp": SimpleNamespace(sampled=False, device_accept=False)}, "mtp"),
        ({"session.context_limit": 5}, "context limit"),
    ):
        with pytest.raises(Qwen38ChatChainError, match=message):
            build.check_chain(the_plan, *fake_chain_and_session(the_plan, **change))


def test_no_device_cache_layout_is_the_launchers() -> None:
    layout = build.cache_layout(Path("/c"), "c32768-p150-x2-tp2")
    assert layout == {
        "component_cache_root": Path("/c/caches/c32768-p150-x2-tp2/components"),
        "routed_bf4_scratch_root": Path("/c/caches/bf4-experts"),
        "model_io_cache_root": Path("/c/caches/c32768-p150-x2-tp2/model-io"),
    }


def test_no_device_the_server_builds_through_the_plan() -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server

    source = inspect.getsource(server.main)
    for call in ("chain_plan(chain_config)", "open_chain_mesh(plan,", "build_chain(plan,", "check_chain(plan,"):
        assert call in source
    assert "construct_chain(" not in source and "open_partition_b_mesh(" not in source
    assert "verify_locks=True" in source and "verify_route=True" in source
