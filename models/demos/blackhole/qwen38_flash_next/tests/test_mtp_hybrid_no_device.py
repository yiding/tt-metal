# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""U6: MTP drafting at TP1 / TP2 without a device: the MTP layer's MoE (flat MoE layer 48) in the hybrid residency map,
the MTP input mixer's per-TP geometry and the hybrid owner's MTP namespace."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as mtp_module
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import moe_layer_number
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP4_ONLY_FEATURES, TP_SIZE


def test_the_mtp_layer_is_flat_moe_layer_48_and_mtp_drafting_is_not_tp4_only() -> None:
    assert hybrid.MTP_MOE_LAYER == moe_layer_number("mtp", 0) == 48
    assert "MTP drafting" not in TP4_ONLY_FEATURES and "MTP lanes" in TP4_ONLY_FEATURES
    assert "concurrent lanes" not in TP4_ONLY_FEATURES  # the plain lanes serve at every TP (M4 W14a)


@pytest.mark.parametrize("tp", (1, 2))
def test_the_mtp_layer_takes_the_first_resident_slot(tp: int) -> None:
    layer = hybrid.expert_layer_bytes_per_device(tp)
    workspace = 2 << 30
    free = workspace + 2 * layer + 10 * layer + layer // 2
    plain = hybrid.plan_residency(free_bytes_per_device=free, workspace_bytes_per_device=workspace, tp_size=tp)
    assert plain.resident == tuple(range(10)) and plain.mtp_layer == "none" and 48 not in plain.offloaded
    plan = hybrid.plan_residency(
        free_bytes_per_device=free, workspace_bytes_per_device=workspace, tp_size=tp, mtp=True, mtp_resident=True
    )
    # one backbone layer fewer: the MTP layer runs k times per pass (alignment + k - 1 draft rows) besides every step
    assert plan.resident == (*range(9), 48) and plan.offloaded == tuple(range(9, 48))
    assert plan.mtp_layer == "resident" and plan.budget_layers == 10
    offloaded = hybrid.plan_residency(
        free_bytes_per_device=free, workspace_bytes_per_device=workspace, tp_size=tp, mtp=True, mtp_resident=False
    )
    assert offloaded.resident == tuple(range(10)) and offloaded.offloaded == (*range(10, 48), 48)
    assert offloaded.mtp_layer == "offloaded"
    # no room for a single layer: the MTP layer goes to the CPU as well
    nothing = hybrid.plan_residency(
        free_bytes_per_device=workspace, workspace_bytes_per_device=workspace, tp_size=tp, mtp=True, mtp_resident=True
    )
    assert nothing.resident == () and nothing.offloaded == (*range(48), 48) and nothing.mtp_layer == "offloaded"


def test_a_backbone_override_keeps_the_mtp_layer_and_counts_it_against_the_hard_limit() -> None:
    layer = hybrid.expert_layer_bytes_per_device(2)
    workspace = 2 << 30
    free = workspace + 12 * layer
    plan = hybrid.plan_residency(
        free_bytes_per_device=free,
        workspace_bytes_per_device=workspace,
        override=tuple(range(11)),
        override_source="11",
        tp_size=2,
        mtp=True,
        mtp_resident=True,
    )
    assert plan.resident == (*range(11), 48) and plan.source == "override:11"
    with pytest.raises(RuntimeError, match="MTP layer resident"):
        hybrid.plan_residency(
            free_bytes_per_device=free,
            workspace_bytes_per_device=workspace,
            override=tuple(range(12)),
            override_source="12",
            tp_size=2,
            mtp=True,
            mtp_resident=True,
        )


def test_the_mtp_residency_switch(monkeypatch) -> None:
    monkeypatch.delenv(hybrid.RESIDENT_MTP_ENV, raising=False)
    assert hybrid.mtp_resident_from_env() is True
    monkeypatch.setenv(hybrid.RESIDENT_MTP_ENV, "0")
    assert hybrid.mtp_resident_from_env() is False
    monkeypatch.setenv(hybrid.RESIDENT_MTP_ENV, "yes")
    with pytest.raises(ValueError):
        hybrid.mtp_resident_from_env()


class _ResidentSet:
    def __init__(self) -> None:
        self.entered: list[tuple[str, int]] = []

    @contextmanager
    def layer(self, layer_index, *, namespace="backbone"):
        self.entered.append((namespace, layer_index))
        yield ("w01", "w2")


def _owner(plan, *, serve_mtp: bool):
    owner = object.__new__(hybrid.Qwen38HybridExperts)
    owner.plan, owner.serve_mtp, owner._probe_slots, owner._recorder = plan, serve_mtp, None, None
    owner.cpu = SimpleNamespace(woken=0)
    owner.cpu.wake = lambda: setattr(owner.cpu, "woken", owner.cpu.woken + 1)
    owner.resident_set = _ResidentSet()
    return owner


def test_the_hybrid_owner_serves_the_mtp_namespace_only_when_asked() -> None:
    plan = SimpleNamespace(resident=(0, 1), offloaded=(*range(2, 48), 48), mtp_layer="offloaded")
    owner = _owner(plan, serve_mtp=True)
    with owner.layer(0, namespace="mtp") as packed:
        assert packed == ("w01", "w2")
    assert owner.resident_set.entered == [("mtp", 0)] and owner.cpu.woken == 1  # offloaded: the CPU workers wake
    with owner.layer(1) as _:
        pass
    assert owner.cpu.woken == 1  # a resident backbone layer
    plain = _owner(SimpleNamespace(resident=(0,), offloaded=tuple(range(1, 48)), mtp_layer="none"), serve_mtp=False)
    with pytest.raises(RuntimeError, match="MTP layer when drafting"):
        with plain.layer(0, namespace="mtp"):
            pass


def test_the_mixer_geometry_follows_the_tp_width() -> None:
    local = 2560 // TP_SIZE
    assert mtp_module.LOCAL_HIDDEN_SIZE == local and mtp_module.RMS_STATS_GLOBAL_WIDTH == 32 * TP_SIZE
    assert mtp_module.EMBEDDING_LOCAL_SHAPE == (1, 1, 1, local)
    assert mtp_module.RESIDUAL_LOCAL_SHAPE == (1, 4, 1, local)
    assert mtp_module.PROJECTION_LOCAL_SHAPE == (1, 1, 2560, local)
    assert mtp_module.MTP_INPUT_STATIC_CONTRACTS[4][2] == 640  # TP4's pinned geometry is unchanged
    mtp_module.validate_mtp_input_static_contract()


def test_the_mixer_normalizes_the_whole_10240_wide_hidden_row_at_every_tp(verify_fake) -> None:
    """The hidden RMS spans the four branches' 10240 columns: at TP2 / TP1 the flattened local row (5120 / 10240) is
    normalized in 2560-wide chunks whose statistics are gathered as devices' (the device op divides by width x
    statistics tiles): the result is the torch mixer's, whatever the TP."""

    import torch

    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
        BF16,
        FP32,
        FakeContract,
        bf16_randn,
        cat_shards,
        sharded,
    )

    mixer = object.__new__(mtp_module.Qwen38TTNNMTPInput)
    mixer.mesh_device, mixer.mesh_contract, mixer.collective_topology = "mesh", FakeContract(), "linear"
    mixer.compute_config = mixer.projection_compute_config = "compute_config"
    torch.manual_seed(7)
    scale_e, scale_h = 1.0 + 0.1 * torch.randn(1, 1, 1, 2560), 1.0 + 0.1 * torch.randn(1, 1, 4, 2560)
    fc_e, fc_h = bf16_randn(1, 1, 2560, 2560, scale=2560**-0.5), bf16_randn(1, 1, 2560, 2560, scale=2560**-0.5)
    mixer.weights = SimpleNamespace(
        released=False,
        epsilon=1e-6,
        embedding_norm_scale=sharded(scale_e, dtype=FP32),
        hidden_norm_scale=sharded(scale_h, dtype=FP32),
        fc_embedding=sharded(fc_e),
        fc_hidden=sharded(fc_h),
    )
    embedding, residual = bf16_randn(1, 1, 1, 2560), bf16_randn(1, 4, 1, 2560) * 3
    residual[:, 0] *= 8  # branch 0 louder: a per-chunk (or per-device) RMS would scale the chunks differently
    residual[..., :640] *= 4  # and device 0's columns of every branch
    out = cat_shards(mixer(sharded(embedding), sharded(residual)), 3).float()

    def rms(x, scale):
        x = x.float()
        return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * scale.reshape(x.shape[-1])).to(
            BF16.torch
        )

    e = rms(embedding.reshape(1, 2560), scale_e).float() @ fc_e.reshape(2560, 2560).float()
    # the device's flattened layout: device d's four branch slices side by side; the RMS spans all of them
    h = rms(residual.reshape(1, 4 * 2560), scale_h).reshape(4, 2560).float() @ fc_h.reshape(2560, 2560).float()
    expected = (h + e).reshape(1, 4, 1, 2560)
    pcc = torch.corrcoef(torch.stack([out.reshape(-1), expected.reshape(-1)]))[0, 1]
    assert pcc > 0.9999, float(pcc)
    if TP_SIZE != 4:
        # one RMS per (whole) row, not one per chunk: the per-chunk RMS would differ
        assert torch.allclose(out, expected, atol=0.05, rtol=0.02)


def test_the_residency_budget_sees_the_verify_folds_prefix_states() -> None:
    """The verify-rows fold (gdn_rows_scan, admitted at every TP) keeps k + 1 fp32 prefix states per GDN layer: 566 /
    283 / 141 MB per device at TP1 / TP2 / TP4 for k = 4. They are attached when the verify state is allocated, which
    the eager open does before the hybrid placement measures what is left (the placement is the MTP admission)."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan

    assert gdn_rows_scan.HEADS == 48 // TP_SIZE
    per_device = session.fold_prefix_states_bytes_per_bank(4) * session.RESIDENT_DRAM_BANKS
    assert per_device == {1: 566_231_040, 2: 283_115_520, 4: 141_557_760}[TP_SIZE]
    assert per_device == gdn_rows_scan.prefix_states_bytes(5, layers=36)
    opened = inspect.getsource(session.Qwen38TracedChain.open)
    states, placement = opened.index("mtp_v2.allocate_verify_state("), opened.index(".place_from_budget(")
    assert states < placement
    # the eager admission records the fold's term and the states the placement saw
    assert '"fold_prefix_states_bytes_per_bank": (' in opened and 'mtp_admission["states_bytes_per_bank"]' in opened


# --------------------------------------------------------------------------- the traced MTP chain (U1's segments)


def test_mtp_captures_record_segmented_traces_through_a_recorder(monkeypatch) -> None:
    """With a ``segments.Qwen38SegmentRecorder`` every MTP capture helper records its body as one segmented trace (the
    recorder's capture, no plain trace capture) and returns it in place of the trace id."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

    for name in (
        "capture_verify",
        "capture_verify_head",
        "capture_verify_tail",
        "capture_verify_sampled",
        "capture_commit",
        "capture_draft_history",
        "capture_draft",
    ):
        assert inspect.signature(getattr(mtp_v2, name)).parameters["recorder"].default is None, name

    def no_plain_capture(*_args, **_kwargs):
        raise AssertionError("a recorder's body is not captured as a plain trace")

    monkeypatch.setattr(mtp_v2.ttnn, "begin_trace_capture", no_plain_capture)
    labels = []

    class Recorder:
        cq_id = 0

        @contextmanager
        def capture(self, label):
            labels.append(label)
            yield "segmented"

    trace, result = mtp_v2._capture_trace("mesh", 0, lambda: "output", recorder=Recorder(), label="mtp verify")
    assert (trace, result, labels) == ("segmented", "output", ["mtp verify"])
    with pytest.raises(ValueError, match="cq 0, not 1"):  # allow-pytest.raises: contract
        mtp_v2._capture_trace("mesh", 1, lambda: None, recorder=Recorder())


def _segmented_handle(*trace_ids):
    from unittest import mock

    from models.demos.blackhole.qwen38_flash_next.ttnn import segments

    handle = mock.Mock(spec=segments.Qwen38SegmentedReplay)
    handle.trace_ids = tuple(trace_ids)
    handle.trace = mock.Mock()
    return handle


def test_the_traced_hybrid_chain_replays_and_lists_its_segmented_mtp_bodies(monkeypatch) -> None:
    """The MTP forms hold segmented replay handles: the chain's replay runs one and waits on an event (callable under
    the loop guard), its enqueue runs one non-blocking, the trace ids list every segment once (the shared commit too)
    and close releases each handle once."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module
    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

    verify, commit, draft = _segmented_handle(1, 2, 3), _segmented_handle(4), _segmented_handle(5)
    head, tail, split_draft = _segmented_handle(6, 7), _segmented_handle(8, 9), _segmented_handle(10)
    mtp = object.__new__(session_module.Qwen38ChainMTP)
    mtp.eager_bodies = None
    mtp.traces = mtp_v2.Qwen38TTNNMTPTraces(verify_first=verify, draft=draft, commit=commit)
    mtp.split_traces = mtp_v2.Qwen38TTNNMTPTraces(
        verify_first=None, draft=split_draft, commit=commit, verify_head=head, verify_tail=tail
    )
    mtp.sampled_traces = None
    assert mtp.captured_trace_ids() == list(range(1, 11))  # verify, commit, draft, head, tail, split draft
    assert mtp.segmented_handles() == [verify, commit, draft, head, tail, split_draft]

    events = []
    monkeypatch.setattr(
        session_module.ttnn, "record_event", lambda mesh, cq_id: events.append(("record", cq_id)) or "e"
    )
    monkeypatch.setattr(session_module.ttnn, "event_synchronize", lambda event: events.append(("wait", event)))

    def no_trace_id(*_args, **_kwargs):
        raise AssertionError("a segmented body is not a trace id")

    monkeypatch.setattr(session_module.ttnn, "_ttnn_execute_trace", no_trace_id)
    chain = SimpleNamespace(mesh="mesh")
    session_module.Qwen38TracedChain._replay(chain, commit)
    commit.replay.assert_called_once_with(blocking=False)
    assert events == [("record", 0), ("wait", "e")]
    session_module.Qwen38TracedChain._enqueue(chain, verify)
    verify.replay.assert_called_once_with(blocking=False)
    assert len(events) == 2


def test_the_segmented_decode_steps_write_the_mtp_rows_input() -> None:
    """A segmented HEAD of an MTP chain writes the MTP row's next token when the session has not (a device-token step)
    and its TAIL consumes it, as the TP4 HEAD / TAIL traces do."""

    from unittest import mock

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38TracedChain

    trace = SimpleNamespace(segments=5, label="t")
    chain = object.__new__(Qwen38TracedChain)
    chain.segment_captures = [SimpleNamespace(trace=trace, head_cursor=2)] * 4
    chain.segment_replayer = mock.Mock()
    chain.segment_replayer.run.side_effect = [2, 5, 2, 5]
    chain._segment_cursor = None
    chain.eager = True
    chain.mtp = SimpleNamespace(step_written=False, step_inputs=mock.Mock())
    chain.execute_head(1)
    chain.mtp.step_inputs.write_next_token.assert_called_once_with(None)
    assert chain.mtp.step_written
    chain.execute_tail(1)
    assert not chain.mtp.step_written
    chain.write_mtp_next_token(17)  # a forced step: the session wrote the next token
    chain.execute_head(2)
    assert chain.mtp.step_inputs.write_next_token.call_args_list == [mock.call(None), mock.call(17)]
    chain.execute_tail(2)
    assert not chain.mtp.step_written


def test_the_traced_hybrid_open_captures_the_mtp_rows_and_bodies_after_its_own() -> None:
    """Source order of ``Qwen38TracedChain.open``'s segmented captures with MTP: the decode TAIL keeps the MTP inputs
    (the epilogue's MTP row), each chunk trace runs its MTP extension's rows, the MTP bodies are captured after the
    chunk traces and before the program-cache and allocation checks; the eager bodies serve the eager decode only."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

    source = inspect.getsource(session_module.Qwen38TracedChain.open)
    segmented = source[source.index("def capture_segmented_decode") : source.index("def acknowledge_mtp_buffers")]
    assert "acknowledge_mtp_buffers(chain_mtp)" in segmented
    assert "retain_mtp_inputs=chain_mtp is not None" in segmented
    assert "mtp=extension" in segmented and "chain_mtp.long_chunk_extension" in segmented
    chunks = segmented.index("capture_prefill_chunk_segmented(")
    bodies = segmented.index("capture_segmented_mtp(chain_mtp, recorder)")
    checks = segmented.index("program_cache_count(mesh)")
    assert chunks < bodies < checks < segmented.index("verify_before_replay")
    assert "if chain_mtp is not None and not segmented_decode:" in source
    assert "mtp_forms=() if mtp is None else mtp_verify_forms(mtp_sampled, mtp_device_accept)" in source


def test_the_mtp_verify_rows_keep_the_composed_qsa_main_tail_at_tp1() -> None:
    """U3's qsa_rows family serves its chunk programs at TP2 / TP1; its verify main tail (main_tail_rows) has TP4's
    KV stage and (D40 B) TP2's, flat or paged: TP1 (two local K/V heads) takes the composed projections and packed KV
    write, and QWEN38_QSA_ROWS_MAIN_TAIL=0 the chain at TP2."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    expected = TP_SIZE == 4 or (TP_SIZE == 2 and os.environ.get("QWEN38_QSA_ROWS_MAIN_TAIL", "1") != "0")
    assert qsa.ROWS_MAIN_TAIL_FUSED == expected
    owner = next(
        value for value in vars(qsa).values() if inspect.isclass(value) and hasattr(value, "forward_verify_generic")
    )
    source = inspect.getsource(owner.forward_verify_generic)
    assert "verify.position is not None and ROWS_MAIN_TAIL_FUSED:" in source


def test_the_mtp_trace_reserve_adds_one_term_per_verify_form(monkeypatch) -> None:
    for name in (hybrid.DECODE_ENV, hybrid.TRACE_RESERVE_ENV, hybrid.CHUNK_TRACES_ENV):
        monkeypatch.delenv(name, raising=False)
    for tp in (1, 2):
        table = hybrid.MTP_TRACE_RESERVE_BYTES_PER_DEVICE[tp]
        plain = hybrid.trace_reserve_bytes_per_device(tp)
        assert hybrid.mtp_trace_reserve_bytes_per_device(tp) == 0
        for forms in (("fused",), ("fused", "split"), ("fused", "split", "sampled")):
            mtp = table["rows"] + sum(table[form] for form in forms)
            assert hybrid.mtp_trace_reserve_bytes_per_device(tp, forms=forms) == mtp > 0
            assert hybrid.trace_reserve_bytes_per_device(tp, mtp_forms=forms) == plain + mtp
        # the eager decode captures nothing; the override is the whole reserve
        assert hybrid.trace_reserve_bytes_per_device(tp, traced=False, mtp_forms=("fused",)) == 0
    monkeypatch.setenv(hybrid.TRACE_RESERVE_ENV, "100")
    assert hybrid.trace_reserve_bytes_per_device(2, mtp_forms=("fused", "split")) == 100 << 20
    for forms in (("split",), ("fused", "fused"), ("fused", "lanes")):
        with pytest.raises(ValueError, match="MTP verify forms"):  # allow-pytest.raises: contract
            hybrid.mtp_trace_reserve_bytes_per_device(2, forms=forms)
    assert hybrid.mtp_trace_reserve_bytes_per_device(4, forms=("fused", "split", "sampled")) == 0


# The traced chain's open with ``--mtp 4`` (k = 4, streamed prefill with the 2048 / 512 slabs, sampling) on two trees
# (validation/mtp/<run>/mtp.json and the servers' logs): the MTP traces' DRAM per bank by verify form, the decode + chunk
# traces' DRAM per bank with and without MTP (the difference bounds the MTP rows' term: it also holds the cuts of the
# layers MTP moved to the CPU), and every placement measured: the free DRAM per device the placement saw (the MTP
# components and states allocated first), the verify forms captured (None: no MTP), the MTP layer resident or on the
# CPU, and the residency the chain placed.  c61f4987 (U7's decode-matmul table) has the larger traces; 234f3a4f (U4's
# fused kernels) the larger weights (TP2 places 31 layers without MTP, 32 before).  U4's follow-up on 1c478cfc (off TP4
# the shared expert keeps only its merged weight) frees ~250 MB (TP2) / ~400 MB (TP1) per device: TP2 places 32 again
# without MTP; with MTP the placements stay.  The reserve covers all three.
ALL_FORMS = ("fused", "split", "sampled")
SERVER_FORMS = ("fused", "split")  # the server's sampling chain without the device acceptance
MEASURED_MTP_TRACES = {
    2: [
        {  # c61f4987: tp2-g2 / tp2-base2 (load 2-20)
            "forms_per_bank": {"fused": 5_598_528, "split": 6_610_944, "sampled": 5_565_760},
            "decode_and_chunks_per_bank": (19_774_208 + 20_126_208, 19_337_472 + 19_460_096),
            "placements": [
                (28_781_440_512, None, None, tuple(range(32))),
                (28_285_644_288, ALL_FORMS, True, (*range(30), 48)),
            ],
        },
        {  # 234f3a4f: tp2-g3 / tp2-base3 / tp2-cpu3 / server-tp2-r3 (load 5-10)
            "forms_per_bank": {"fused": 3_301_760, "split": 4_314_176, "sampled": 3_277_184},
            "decode_and_chunks_per_bank": (10_489_088 + 19_083_008, 10_183_424 + 18_427_136),
            "placements": [
                (28_680_302_080, None, None, tuple(range(31))),
                (28_181_999_104, ALL_FORMS, True, (*range(29), 48)),
                (28_184_097_792, SERVER_FORMS, True, (*range(30), 48)),
                (28_184_174_080, ("fused",), False, tuple(range(31))),
            ],
        },
        {  # U4 follow-up on 1c478cfc: mtp-tp2-mine / mtp0-tp2-mine (U4 scratch, load 5-12)
            "forms_per_bank": {"fused": 3_280_192, "split": 4_292_608},
            "decode_and_chunks_per_bank": (10_435_584 + 18_536_960, 10_129_920 + 17_889_280),
            "placements": [
                (28_930_977_280, None, None, tuple(range(32))),
                (28_438_254_592, SERVER_FORMS, True, (*range(30), 48)),
            ],
        },
    ],
    1: [
        {  # c61f4987: tp1-g2 / tp1-base2 (load 10-13)
            "forms_per_bank": {"fused": 5_932_672, "split": 7_969_856, "sampled": 5_891_712},
            "decode_and_chunks_per_bank": (24_558_592 + 23_249_664, 24_090_112 + 22_534_400),
            "placements": [
                (23_904_931_328, None, None, tuple(range(11))),
                (22_938_637_824, ALL_FORMS, True, (*range(9), 48)),
            ],
        },
        {  # 234f3a4f: tp1-g3 / tp1-base3 / tp1-cpu3 / server-tp1-r3 (load 5-10)
            "forms_per_bank": {"fused": 3_776_128, "split": 5_813_312, "sampled": 3_735_168},
            "decode_and_chunks_per_bank": (16_063_744 + 22_346_496, 15_709_952 + 21_645_568),
            "placements": [
                (23_703_522_816, None, None, tuple(range(11))),
                (22_732_633_600, ALL_FORMS, True, (*range(9), 48)),
                (22_734_732_288, SERVER_FORMS, True, (*range(9), 48)),
                (22_734_804_480, ("fused",), False, tuple(range(10))),
            ],
        },
        {  # U4 follow-up on 1c478cfc: mtp-tp1-mine / mtp0-tp1-mine (U4 scratch, load 5-9)
            "forms_per_bank": {"fused": 3_776_128, "split": 5_813_312},
            "decode_and_chunks_per_bank": (16_063_744 + 21_969_664, 15_709_952 + 21_285_120),
            "placements": [
                (24_104_603_136, None, None, tuple(range(11))),
                (23_140_686_848, SERVER_FORMS, True, (*range(9), 48)),
            ],
        },
    ],
}


@pytest.mark.parametrize("tp", sorted(MEASURED_MTP_TRACES))
def test_the_mtp_trace_reserve_covers_the_measured_traces_and_sets_the_residency(tp: int, monkeypatch) -> None:
    """Every MTP reserve term covers what the chain opens measured, and with them the budget places what the chains
    placed, MTP on vs off: on 234f3a4f TP2 29 backbone + the MTP layer with all three verify forms (30 + 48 with the
    server's two) vs 31, the MTP layer on the CPU 31; TP1 9 + 48 vs 11, on the CPU 10."""

    for name in (hybrid.DECODE_ENV, hybrid.TRACE_RESERVE_ENV, hybrid.CHUNK_TRACES_ENV):
        monkeypatch.delenv(name, raising=False)
    table = hybrid.MTP_TRACE_RESERVE_BYTES_PER_DEVICE[tp]
    banks = 8
    workspace = hybrid.SLAB_WORKSPACE_BYTES_PER_DEVICE
    for measured in MEASURED_MTP_TRACES[tp]:
        for form, per_bank in measured["forms_per_bank"].items():
            assert table[form] >= per_bank * banks, form
        with_mtp, without = measured["decode_and_chunks_per_bank"]
        assert table["rows"] >= (with_mtp - without) * banks
        # the decode and chunk reserves still cover those traces with the MTP rows in them
        assert (
            hybrid.DECODE_TRACE_RESERVE_BYTES_PER_DEVICE[tp] + hybrid.CHUNK_TRACE_RESERVE_BYTES_PER_DEVICE[tp]
            >= with_mtp * banks
        )
        for free, forms, mtp_resident, resident in measured["placements"]:
            plan = hybrid.plan_residency(
                free_bytes_per_device=free,
                workspace_bytes_per_device=workspace,
                trace_bytes_per_device=hybrid.trace_reserve_bytes_per_device(tp, mtp_forms=forms or ()),
                tp_size=tp,
                mtp=forms is not None,
                mtp_resident=mtp_resident,
            )
            assert plan.resident == resident, (free, forms, mtp_resident)
            if forms is not None:
                assert plan.mtp_layer == ("resident" if mtp_resident else "offloaded")
