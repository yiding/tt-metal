# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""U6: MTP drafting at TP1 / TP2 without a device: the MTP layer's MoE (flat MoE layer 48) in the hybrid residency map,
the MTP input mixer's per-TP geometry and the hybrid owner's MTP namespace."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as mtp_module
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import moe_layer_number
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP4_ONLY_FEATURES, TP_SIZE


def test_the_mtp_layer_is_flat_moe_layer_48_and_mtp_drafting_is_not_tp4_only() -> None:
    assert hybrid.MTP_MOE_LAYER == moe_layer_number("mtp", 0) == 48
    assert "MTP drafting" not in TP4_ONLY_FEATURES and "concurrent lanes" in TP4_ONLY_FEATURES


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
        return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * scale.reshape(x.shape[-1])).to(BF16.torch)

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
