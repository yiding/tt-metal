# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""U18: the MTP mode switches (``enter_verify_mode`` / ``leave_verify_mode``) and the prompt-end snapshot copies
captured once (per ring residue) on the traced hybrid chain, without a device: the captures' residues and restored host
bookkeeping, the replayed switches' host bookkeeping and queue order, the QSA hand-off's host-written inputs and the
chain's wiring (listing, release, source order of the captures)."""

from __future__ import annotations

import inspect
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module


class FakeGDN:
    """Stands for ``Qwen38TTNNGDN`` (the switches dispatch on the attention's type)."""


class FakeQSA:
    pass


def _fake_switch_model(*, with_alignment: bool = True):
    """Three backbone layers (GDN, GDN with the PLE rows, QSA) and an optional QSA alignment layer, with their generic
    and verify states as plain namespaces."""

    kinds = (FakeGDN, FakeGDN, FakeQSA)
    layers, generic, verify_layers = [], [], []
    for index, kind in enumerate(kinds):
        layers.append(SimpleNamespace(layer_index=index, attention=kind()))
        ple = SimpleNamespace(token_context=None) if index == 1 else None
        generic.append(
            SimpleNamespace(
                attention=SimpleNamespace(conv_phase=0) if kind is FakeGDN else SimpleNamespace(),
                ple=SimpleNamespace(token_context=None) if index == 1 else None,
            )
        )
        verify_layers.append(SimpleNamespace(attention=SimpleNamespace(), ple=ple))
    alignment = None
    if with_alignment:
        alignment = SimpleNamespace(
            layer=SimpleNamespace(layer_index=48, attention=FakeQSA()),
            generic_state=SimpleNamespace(attention=SimpleNamespace(), ple=None),
            verify_state=SimpleNamespace(attention=SimpleNamespace(), ple=None),
        )
    model = SimpleNamespace(layers=layers, mesh_device="mesh")
    state = SimpleNamespace(layers=generic, position=None)
    verify = SimpleNamespace(
        layers=verify_layers,
        alignment=alignment,
        rows=5,
        drafts=4,
        ple_rows=SimpleNamespace(contexts=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]),
    )
    return model, state, verify


@pytest.fixture
def switch_fakes(monkeypatch):
    """The switch functions over the fake model: no validation, the GDN type faked, the accept scalar write logged."""

    log: list = []
    monkeypatch.setattr(mtp_v2, "Qwen38TTNNGDN", FakeGDN)
    monkeypatch.setattr(mtp_v2, "PLE_CHECKPOINT_LAYER", 1)
    monkeypatch.setattr(mtp_v2, "_validate_verify_state", lambda model, verify: None)
    monkeypatch.setattr(
        mtp_v2, "write_verify_accepted", lambda model, verify, accepted: log.append(("accepted", accepted))
    )
    monkeypatch.setattr(mtp_v2.ttnn, "synchronize_device", lambda mesh: log.append(("synchronize",)))
    return log


def test_the_switches_read_the_position_only_mod_the_shared_ring_period() -> None:
    assert mtp_v2.SWITCH_RESIDUES == 4
    assert mtp_v2.SWITCH_RESIDUES == mtp_v2.gdn_module.CONV_KERNEL_SIZE == qsa_module.COMPRESS_RATIO


@pytest.mark.parametrize("position", (0, 1, 31, 32, 37, 4095, 4096 + 3))
def test_the_handoff_inputs_host_images_are_the_eager_handoffs(position: int) -> None:
    """The persistent inputs' host images are what the eager hand-off uploads per layer: the 32 cache positions of the
    KV block at ``P & ~31`` and the raw-key ring select of ``P``."""

    indices = qsa_module.verify_handoff_read_indices_rows(position)
    block = position - position % 32
    assert indices.dtype == torch.int32 and tuple(indices.shape) == (1, 1, 32)
    assert indices.reshape(-1).tolist() == list(range(block, block + 32))
    select = qsa_module.verify_handoff_ring_select_rows(position)
    assert torch.count_nonzero(select) == position % 4
    with pytest.raises(ValueError):  # allow-pytest.raises: contract
        qsa_module.verify_handoff_read_indices_rows(-1)


def test_the_handoff_inputs_write_both_tensors_in_place(monkeypatch) -> None:
    writes = []
    monkeypatch.setattr(qsa_module, "replicate_tensor_2d_mesh_mapper", lambda mesh: "replicate")
    monkeypatch.setattr(qsa_module.ttnn, "from_torch", lambda host, **kwargs: ("host", host.clone(), kwargs["dtype"]))
    monkeypatch.setattr(
        qsa_module.ttnn, "copy_host_to_device_tensor", lambda host, target: writes.append((host, target))
    )
    inputs = qsa_module.Qwen38TTNNQSAHandoffInputs("indices", "select")
    inputs.write("mesh", 70)
    assert [target for _, target in writes] == ["indices", "select"] and inputs.position == 70
    assert writes[0][0][1].reshape(-1).tolist() == list(range(64, 96))
    assert torch.equal(writes[1][0][1], qsa_module.verify_handoff_ring_select_rows(70))
    assert inputs.tensors() == ("indices", "select")


def test_the_eager_handoff_keeps_its_uploads_and_a_captured_one_reads_the_inputs() -> None:
    """``handoff_verify_state`` without inputs uploads (and releases) its own read indices and ring select as before;
    with them it uploads nothing and releases neither (the same ops on the same values)."""

    source = inspect.getsource(qsa_module.Qwen38TTNNQSA.handoff_verify_state)
    assert "inputs: Qwen38TTNNQSAHandoffInputs | None = None" in source
    assert "read_indices = inputs.read_indices" in source and "ring_select = inputs.ring_select" in source
    assert "if inputs is None:\n            _deallocate(ring_select)" in source
    assert (
        # M4 W16b: the read rows go through the paged state's table mirror (None: the flat rows)
        "verify_handoff_read_indices_rows(position, page_table)" in source
        and "verify_handoff_ring_select_rows(position)" in source
    )


def test_capture_mode_switches_captures_a_seed_and_a_store_per_residue_and_restores_the_host_bookkeeping(
    switch_fakes, monkeypatch
) -> None:
    model, state, verify = _fake_switch_model()
    calls = []

    def seed_layer(layer, generic, layer_verify, *, position):
        phases = [g.attention.conv_phase for g in state.layers if hasattr(g.attention, "conv_phase")]
        calls.append(("seed", layer.layer_index, position, tuple(phases)))
        if layer_verify.ple is not None:
            layer_verify.ple.token_context = ("seeded",)

    def store_layer(layer, generic, layer_verify, *, position, handoff_inputs=None):
        calls.append(("store", layer.layer_index, position, handoff_inputs))
        if hasattr(generic.attention, "conv_phase"):
            generic.attention.conv_phase = position % 4
        if layer_verify.ple is not None:
            generic.ple.token_context = None

    labels = []

    def capture_trace(mesh, cq_id, body, *, recorder=None, label=""):
        labels.append((label, cq_id, recorder))
        body()
        return f"trace:{label}", None

    guards = []
    monkeypatch.setattr(mtp_v2, "_seed_layer", seed_layer)
    monkeypatch.setattr(mtp_v2, "_store_layer", store_layer)
    monkeypatch.setattr(mtp_v2, "_capture_trace", capture_trace)
    monkeypatch.setattr(mtp_v2, "corruptible_allocation_scope", lambda mesh: nullcontext())
    for generic in state.layers:
        if hasattr(generic.attention, "conv_phase"):
            generic.attention.conv_phase = 2
    state.layers[1].ple.token_context = torch.tensor([[7, 8]])
    verify.layers[1].ple.token_context = (9, 10)
    inputs = SimpleNamespace(name="inputs")

    @contextmanager
    def guard(label):
        guards.append(label)
        yield

    switches = mtp_v2.capture_mode_switches(
        model, state, verify, guard=guard, cq_id=0, recorder="recorder", handoff_inputs=inputs
    )
    assert switches.seed == tuple(f"trace:mtp seed r{r}" for r in range(4))
    assert switches.store == tuple(f"trace:mtp store r{r}" for r in range(4))
    assert switches.ids() == (*switches.seed, *switches.store) and switches.handoff_inputs is inputs
    assert [label for label, _, _ in labels] == [f"mtp {kind} r{r}" for r in range(4) for kind in ("seed", "store")]
    assert {(cq, recorder) for _, cq, recorder in labels} == {(0, "recorder")}
    assert len(guards) == 8
    # every layer, the alignment layer last, at position = its residue with every GDN ring phase at that residue
    for residue in range(4):
        seeds = [c for c in calls if c[0] == "seed" and c[2] == residue]
        assert [c[1] for c in seeds] == [0, 1, 2, 48] and all(c[3] == (residue, residue) for c in seeds)
        stores = [c for c in calls if c[0] == "store" and c[2] == residue]
        assert [c[1] for c in stores] == [0, 1, 2, 48] and all(c[3] is inputs for c in stores)
    # the host bookkeeping the capture bodies touched is back
    assert [g.attention.conv_phase for g in state.layers[:2]] == [2, 2]
    assert torch.equal(state.layers[1].ple.token_context, torch.tensor([[7, 8]]))
    assert verify.layers[1].ple.token_context == (9, 10)


def test_capture_mode_switches_restores_the_ring_phases_when_a_capture_fails(switch_fakes, monkeypatch) -> None:
    model, state, verify = _fake_switch_model(with_alignment=False)
    monkeypatch.setattr(mtp_v2, "_seed_layer", lambda *a, **k: None)
    monkeypatch.setattr(mtp_v2, "_store_layer", lambda *a, **k: None)
    monkeypatch.setattr(mtp_v2, "corruptible_allocation_scope", lambda mesh: nullcontext())

    def failing(mesh, cq_id, body, *, recorder=None, label=""):
        if label == "mtp store r1":
            raise RuntimeError("capture failed")
        body()
        return label, None

    monkeypatch.setattr(mtp_v2, "_capture_trace", failing)
    with pytest.raises(RuntimeError, match="capture failed"):  # allow-pytest.raises: contract
        mtp_v2.capture_mode_switches(model, state, verify, guard=lambda label: nullcontext(), handoff_inputs="inputs")
    assert [g.attention.conv_phase for g in state.layers[:2]] == [0, 0]


def test_a_captured_seed_does_the_eager_seeds_host_bookkeeping_then_the_accept_write(switch_fakes, monkeypatch) -> None:
    """The replayed seed: the GDN ring phases and the PLE context as the eager seed sets them, the seed of ``P % 4``
    enqueued, then the accept scalar ``rows - 1``; no device position read and no eager per-layer op."""

    model, state, verify = _fake_switch_model()
    monkeypatch.setattr(mtp_v2, "seed_verify_state_inplace", lambda *a, **k: pytest.fail("the eager seed ran"))
    monkeypatch.setattr(mtp_v2, "_seed_layer", lambda *a, **k: pytest.fail("an eager seed op ran"))
    log = switch_fakes
    mtp_v2.enter_verify_mode(
        model, state, verify, position=4103, ple_context=(5, 6), seed=lambda residue: log.append(("seed", residue))
    )
    assert log == [("seed", 3), ("accepted", 4)]
    assert [g.attention.conv_phase for g in state.layers[:2]] == [3, 3]
    assert torch.equal(state.layers[1].ple.token_context, torch.tensor([[5, 6]]))
    assert verify.layers[1].ple.token_context == (5, 6)  # load_from_state's host half
    log.clear()
    mtp_v2.enter_verify_mode(model, state, verify, position=8, ple_context=None, seed=lambda r: log.append(("seed", r)))
    assert log == [("seed", 0), ("accepted", 4)] and verify.layers[1].ple.token_context is None


def test_the_eager_seed_is_unchanged_without_a_captured_one(switch_fakes, monkeypatch) -> None:
    model, state, verify = _fake_switch_model()
    seeded = []
    monkeypatch.setattr(
        mtp_v2, "seed_verify_state_inplace", lambda m, s, v, *, position: seeded.append(position) or None
    )
    monkeypatch.setattr(mtp_v2, "_seed_layer", lambda *a, **k: None)
    verify.layers[1].ple.token_context = (5, 6)  # what the eager seed's load_from_state leaves
    mtp_v2.enter_verify_mode(model, state, verify, position=9, ple_context=(5, 6))
    assert seeded == [9] and switch_fakes == []


def test_a_captured_store_writes_the_handoff_inputs_then_replays_after_the_commit(switch_fakes, monkeypatch) -> None:
    """The replayed leave: accept scalar, commit, ``P`` reset, the hand-off inputs of ``P``, the store of ``P % 4``,
    the host bookkeeping (ring phases at ``P``, the generic PLE context cleared), one synchronize; the committed
    context is returned."""

    model, state, verify = _fake_switch_model()
    log = switch_fakes
    monkeypatch.setattr(mtp_v2, "_store_layer", lambda *a, **k: pytest.fail("an eager store op ran"))
    positions = []
    state.position = SimpleNamespace(
        reset=lambda p: log.append(("reset", p)) or positions.append(p), read=lambda: positions[-1]
    )
    state.layers[1].ple.token_context = torch.tensor([[1, 1]])
    inputs = SimpleNamespace(write=lambda mesh, p: log.append(("inputs", mesh, p)))
    context = mtp_v2.leave_verify_mode(
        model,
        state,
        verify,
        position=4102,
        committed_rows=3,
        commit=lambda: log.append(("commit",)),
        store=lambda residue: log.append(("store", residue)),
        handoff_inputs=inputs,
    )
    assert log == [
        ("accepted", 2),
        ("commit",),
        ("reset", 4102),
        ("inputs", "mesh", 4102),
        ("store", 2),
        ("synchronize",),
    ]
    assert context == (4, 5) and verify.layers[1].ple.token_context == (4, 5)  # contexts[committed_rows]
    assert [g.attention.conv_phase for g in state.layers[:2]] == [2, 2]
    assert state.layers[1].ple.token_context is None
    with pytest.raises(ValueError, match="handoff_inputs"):  # allow-pytest.raises: contract
        mtp_v2.leave_verify_mode(
            model, state, verify, position=4102, committed_rows=3, commit=lambda: None, store=lambda r: None
        )


def test_the_eager_leave_is_unchanged_without_a_captured_store(switch_fakes, monkeypatch) -> None:
    model, state, verify = _fake_switch_model()
    stored = []
    monkeypatch.setattr(
        mtp_v2,
        "_store_layer",
        lambda layer, generic, layer_verify, *, position, handoff_inputs=None: stored.append(
            (layer.layer_index, position, handoff_inputs)
        ),
    )
    positions = []
    state.position = SimpleNamespace(reset=positions.append, read=lambda: positions[-1])
    mtp_v2.leave_verify_mode(model, state, verify, position=40, committed_rows=1, commit=lambda: None)
    assert stored == [(0, 40, None), (1, 40, None), (2, 40, None), (48, 40, None)]


def test_the_traced_chain_routes_its_switches_through_the_captured_handles(monkeypatch) -> None:
    """``mtp_enter`` / ``mtp_leave`` hand the captured seed / store of the residue to the switches (enqueued, not
    replayed with a wait) and the hand-off inputs to the leave; without captured switches the calls are unchanged."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

    entered, left, enqueued = [], [], []
    monkeypatch.setattr(mtp_v2, "enter_verify_mode", lambda *a, **k: entered.append(k))
    monkeypatch.setattr(mtp_v2, "leave_verify_mode", lambda *a, **k: left.append(k) or (1, 2))

    class RecordingChain:
        def __init__(self, *args, **kwargs):
            pass

        def bootstrap(self, tokens):
            return SimpleNamespace(accepted=0, decision=None, tokens=tuple(tokens), arithmetic=None)

    monkeypatch.setattr(mtp_v2, "Qwen38TTNNMTPChain", RecordingChain)
    switches = mtp_v2.Qwen38TTNNModeSwitchTraces(
        seed=("s0", "s1", "s2", "s3"), store=("t0", "t1", "t2", "t3"), handoff_inputs="inputs"
    )
    mtp = session_module.Qwen38ChainMTP(
        drafts=4,
        anchor="off",
        components=None,
        verify="verify",
        draft="draft",
        step_inputs=None,
        chunk_extension=None,
        traces=mtp_v2.Qwen38TTNNMTPTraces(verify_first=1, draft=2, commit=3),
        verify_output="row",
        switch_traces=switches,
    )
    chain = object.__new__(session_module.Qwen38TracedChain)
    chain.mtp = mtp
    chain.built_target = SimpleNamespace(model="model")
    chain.state = SimpleNamespace(position=SimpleNamespace(read=lambda: 7))
    monkeypatch.setattr(chain, "_enqueue", enqueued.append, raising=False)
    chain.mtp_enter(11, (3, 4))
    assert set(entered[-1]) == {"position", "ple_context", "seed"}
    entered[-1]["seed"](3)
    assert enqueued == ["s3"]
    assert chain.mtp_leave(position=10, committed_rows=2) == (1, 2)
    assert left[-1]["handoff_inputs"] == "inputs"
    left[-1]["store"](2)
    assert enqueued == ["s3", "t2"]
    assert mtp.captured_trace_ids() == [1, 3, 2, "s0", "s1", "s2", "s3", "t0", "t1", "t2", "t3"]
    mtp.switch_traces = None
    chain.mtp_enter(11, None)
    chain.mtp_leave(position=10, committed_rows=1)
    assert set(entered[-1]) == {"position", "ple_context"}
    assert "store" not in left[-1] and "handoff_inputs" not in left[-1]


def test_the_traced_hybrid_open_captures_the_switches_and_the_snapshot_before_its_checks() -> None:
    """Source order of ``Qwen38TracedChain.open``: the mode switches are captured with the MTP bodies (their hand-off
    inputs allocated first and acknowledged), the snapshot copies after them; both before the program-cache and the
    allocation checks; each can be switched off."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

    source = inspect.getsource(session_module.Qwen38TracedChain.open)
    segmented = source[source.index("def capture_segmented_decode") : source.index("def acknowledge_mtp_buffers")]
    bodies = segmented.index("capture_segmented_mtp(chain_mtp, recorder)")
    snapshot = segmented.index("model.snapshot_copies(snapshot)")
    checks = segmented.index("program_cache_count(mesh)")
    assert bodies < snapshot < checks < segmented.index("verify_before_replay")
    assert "if snapshot_trace_from_env():" in segmented
    mtp_bodies = source[source.index("def capture_segmented_mtp") :]
    allocate = mtp_bodies.index("Qwen38TTNNQSAHandoffInputs.allocate(")  # (mesh, the paged chain's table)
    assert (
        allocate
        < mtp_bodies.index("acknowledge_corruptible(tensor)", allocate)
        < mtp_bodies.index("mtp_v2.capture_mode_switches(")
    )
    assert "if mtp_switch_traces_from_env():" in mtp_bodies


@pytest.mark.parametrize("value, expected", (("1", True), ("0", False), ("off", False), ("on", True)))
def test_the_switch_and_snapshot_traces_flags(monkeypatch, value: str, expected: bool) -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

    monkeypatch.setenv(session_module.MTP_SWITCH_TRACES_ENV, value)
    monkeypatch.setenv(session_module.SNAPSHOT_TRACE_ENV, value)
    assert session_module.mtp_switch_traces_from_env() is expected
    assert session_module.snapshot_trace_from_env() is expected
    monkeypatch.delenv(session_module.MTP_SWITCH_TRACES_ENV)
    assert session_module.mtp_switch_traces_from_env() is True
    monkeypatch.setenv(session_module.SNAPSHOT_TRACE_ENV, "maybe")
    with pytest.raises(ValueError):  # allow-pytest.raises: contract
        session_module.snapshot_trace_from_env()


def test_a_captured_snapshot_skips_the_eager_copies_and_records_the_position(monkeypatch) -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module

    model = object.__new__(model_module.Qwen38TTNNTextModel)
    model.allocated_context = 4096
    monkeypatch.setattr(model, "_validate_generic_state", lambda state: pytest.fail("validated"), raising=False)
    monkeypatch.setattr(model, "_validate_generic_snapshot", lambda s: pytest.fail("validated"), raising=False)
    monkeypatch.setattr(model, "snapshot_copies", lambda s: pytest.fail("eager copies"), raising=False)
    replayed = []
    state = SimpleNamespace(position=SimpleNamespace(rope_shift=0))
    snapshot = SimpleNamespace(position=None, rope_shift=None, captured=False)
    model.capture_generic_snapshot(state, snapshot, position=37, copies=lambda: replayed.append(True))
    assert replayed == [True] and (snapshot.position, snapshot.rope_shift, snapshot.captured) == (37, 0, True)
