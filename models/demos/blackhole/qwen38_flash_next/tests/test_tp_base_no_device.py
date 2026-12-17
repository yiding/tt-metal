# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The TP base layer at the process width (``QWEN38_TP`` = 1, 2 or 4; run this file at each): the TP collectives'
TP1 identities, the fused-kernel TP admission, the decode-matmul program choices at TP != 4, the 1- and 2-chip routes
and the p150 x2 profiles, and the composed gated residual / final mixer chains on the torch fake against the ``tt/``
oracles (random weights, the real module code, the fake's collectives over 1 x TP shards).

    QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_tp_base_no_device.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    BF16,
    FP32,
    TILE,
    TP,
    FakeContract,
    FakeTensor,
    cat_shards,
    make_gr_ttnn,
    sharded,
    use_tile_padding,
)
from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles
from models.demos.blackhole.qwen38_flash_next.tools.physical_route import (
    PhysicalRouteError,
    derive_canonical_line_route,
    parse_chips_with_mmio,
    route_device_nodes,
)
from models.demos.blackhole.qwen38_flash_next.tt.gr import Qwen38GatedResidual, Qwen38GatedResidualWeights
from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38FinalMixer
from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38FinalMixerWeights as FinalMixerSource
from models.demos.blackhole.qwen38_flash_next.ttnn import contracts
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as decode_matmul_module
from models.demos.blackhole.qwen38_flash_next.ttnn import final_mixer as final_mixer_module
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import gr as gr_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    Qwen38TPUnsupported,
    TPCollectives,
    mesh_cache_label,
    require_tp4,
)

HIDDEN = 2560
BRANCHES = 4
RANK = 320
LOCAL = HIDDEN // TP


def test_the_process_width_drives_the_mesh_and_the_fake() -> None:
    assert TP == TP_SIZE and MESH_SHAPE == (1, TP_SIZE)
    assert contracts.TP_COLLECTIVES == (TP_SIZE > 1)
    assert contracts.FABRIC_CONFIG_NAME == ("FABRIC_1D" if TP_SIZE > 1 else "DISABLED")
    contract = Qwen38MeshContract(tuple(range(TP_SIZE)))
    assert contract.mesh_shape == MESH_SHAPE and contract.physical_ids == tuple(range(TP_SIZE))
    with pytest.raises(ValueError, match=f"expected {TP_SIZE} distinct physical IDs"):
        Qwen38MeshContract(tuple(range(TP_SIZE + 1)))
    # TP4 keeps the cache path every existing cache was written under
    assert mesh_cache_label((3, 1, 0, 2)[:TP_SIZE]) == f"mesh-1x{TP_SIZE}-physical-" + "-".join(
        str(value) for value in (3, 1, 0, 2)[:TP_SIZE]
    )
    if TP_SIZE == 4:
        assert mesh_cache_label((0, 1, 2, 3)) == "mesh-1x4-physical-0-1-2-3"


def test_tp4_only_features_refuse_elsewhere() -> None:
    # MTP drafting serves at every TP (U6), the plain concurrent lanes too (M4 W14a); the MTP lanes stay TP4 only.
    if TP_SIZE == 4:
        require_tp4("MTP lanes")
    else:
        with pytest.raises(Qwen38TPUnsupported, match=rf"MTP lanes runs only on the TP4 .* TP{TP_SIZE}"):
            require_tp4("MTP lanes")


def test_vision_splice_serves_at_every_tp_and_the_device_tower_stays_tp4(monkeypatch) -> None:
    """VS3: the text side of an image prompt (the chunk's feature rows) is TP-generic; the device tower is TP4 only."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import builder as builder_module
    from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module

    assert contracts.TP4_ONLY_FEATURES == ("MTP lanes", "vision tower")
    assert "vision splice" in contracts.TP_GENERIC_FEATURES
    seen = {}

    def from_torch(tensor, **kwargs):
        seen.update(kwargs, tensor=tensor)
        return "host-rows"

    monkeypatch.setattr(model_module.ttnn, "from_torch", from_torch)
    monkeypatch.setattr(
        model_module.ttnn, "ShardTensor2dMesh", lambda mesh, mesh_shape, dims: ("shard", mesh_shape, dims)
    )
    image = torch.zeros((1, 1, 32, 2560), dtype=torch.bfloat16)
    model = SimpleNamespace(mesh_device="mesh")
    assert model_module.Qwen38TTNNTextModel.host_chunk_feature_rows(model, image) == "host-rows"
    assert seen["tensor"] is image and seen["mesh_mapper"] == ("shard", contracts.MESH_SHAPE, (None, 3))
    builder = SimpleNamespace(_assert_resident_builder_usable=lambda: None, vision_residency=None)
    if TP_SIZE != 4:
        with pytest.raises(Qwen38TPUnsupported, match=rf"vision tower runs only on the TP4 .* TP{TP_SIZE}"):
            builder_module.Qwen38TTNNBuilder.enable_vision(builder, dram_view=None)


def test_tp_collectives_are_the_identity_at_tp1_and_the_collective_elsewhere() -> None:
    fake = make_gr_ttnn()
    collectives = TPCollectives({"ttnn": fake})
    x = sharded(torch.randn(1, 1, 32, 64 * TP))
    gathered = collectives.all_gather(x, dim=3, memory_config=fake.DRAM_MEMORY_CONFIG)
    assert gathered is not x and x.alive
    if TP_SIZE == 1:
        assert torch.equal(gathered.torch_shards()[0], x.torch_shards()[0])
        assert collectives.all_reduce(x, consume=True) is x  # consumed in place: no copy
        assert collectives.mesh_partition(x, dim=3, consume=True) is x
        with pytest.raises(RuntimeError, match="TP1 runs no collective"):
            fake.all_gather(x, dim=3, cluster_axis=1)
    else:
        full = cat_shards(x)
        assert all(torch.equal(shard, full) for shard in gathered.torch_shards())
        reduced = collectives.all_reduce(x, consume=True)
        assert not x.alive and reduced.shape == (1, 1, 32, 64)


def test_fused_kernels_serve_only_where_admitted() -> None:
    # every default serves at TP4 except the W26 / W33 / W34 / W39 prefill-slab kernels, admitted at TP1 / TP2 only
    # (validated there; TP4 keeps the slab chain), and T3's / T4's row-group GR and GDN programs and T5's slab score
    # block (TP2, where row groups run), and T9's prefill QSA glue programs (TP2), and D37's DRAM-sharded MTP mixer fc
    # (a TP2 decode program), and D40 C's verify index tail (TP2), and D44's draft derive (TP2, the fused rows main tail),
    # and D45's fused MTP input mixer (a TP2 decode program; TP1 / TP4 keep the D19 fast forms / DS chain), and DQ1's
    # verify derive (TP2, as D44's), and MT1's packed rows P2 (a form of D45's programs), and AG1's decode gather in
    # the GR read (a TP2 fabric transport), and HT3's fused draft LM head (TP2, proven on the served TP2 chunks)
    tp4_excluded = frozenset(
        {
            "mtp_mixer",
            "mtp_mixer_packed",
            "mtp_mixer_ds",
            "mtp_draft_derive",
            "mtp_verify_derive",
            "qsa_rows_index_tail",
            "gdn_body",
            "gdn_slab_rows",
            "gr_rows",
            "gr_slab",
            "line_gather",
            "gr_gather",
            "moe_slab_reduce",
            "ple_slab",
            "qsa_slab",
            "qsa_slab_score",
            "qsa_score_block",
            "qsa_prefill_gate",
            "qsa_prefill_qk_tail",
            "qsa_prefill_row_group",
            "lm_head_topk",
        }
    )
    assert frozenset(name for name in fused.default_names() if 4 not in fused.registry.tp_admitted(name)) == tp4_excluded
    assert fused.enabled_names({}, tp=4) == fused.default_names() - tp4_excluded
    for tp in (1, 2):
        # exactly the defaults TP_ADMITTED names at this width (each task's labelled block); a refused one raises
        admitted = frozenset(name for name in fused.default_names() if tp in fused.registry.tp_admitted(name))
        assert fused.enabled_names({}, tp=tp) == admitted
        refused = sorted(name for name in fused.kernels() if tp not in fused.registry.tp_admitted(name))
        for name in refused[:1]:
            with pytest.raises(ValueError, match=f"not admitted at TP{tp}"):
                fused.enabled_names({"QWEN38_FUSED": name}, tp=tp)
    assert fused.enabled("gr_read") == (TP_SIZE in fused.registry.tp_admitted("gr_read"))


def _fake_mesh(banks: int = 8):
    return SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=banks, y=1))


def test_decode_matmul_programs_at_this_width(monkeypatch) -> None:
    captured = []

    def program_config(**fields):
        captured.append(fields)
        return fields

    monkeypatch.setattr(
        decode_matmul_module.ttnn, "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig", program_config
    )
    monkeypatch.setattr(decode_matmul_module.ttnn, "create_sharded_memory_config", lambda *a, **k: "sharded")
    mesh = _fake_mesh()
    # the LM-head chunks keep the pipeline at every width; the TP2 QSA merged projection (2560 x 7040 on 8 storage
    # cores) takes the ordered (unrotated, bitwise) pipeline since QS1 (qsa.MERGED_ONLY_TP; the TP1 / TP2 tables key by
    # shape and TP1 has no such call site); TP4 keeps its rules
    decode_matmul_module.dram_sharded_matmul_configs(mesh, 2560, 7040, num_cores=40)
    assert captured[-1].get("use_multicore_pipeline") is True
    decode_matmul_module.dram_sharded_matmul_configs(mesh, 2560, 7040, num_cores=8)
    if TP_SIZE != 4:
        assert captured[-1].get("use_multicore_pipeline") is True and captured[-1].get("rotate_k_blocks") is False
    else:
        assert "use_multicore_pipeline" not in captured[-1]
    # GR up (K = 384 over two cores, N = 4 x the local hidden): the in1 buffer stays under the TP1/TP2 budget
    decode_matmul_module.dram_sharded_matmul_configs(mesh, 384, 4 * LOCAL, num_cores=2)
    width = captured[-1]["in0_block_w"]
    sender = math.ceil(4 * LOCAL / 32 / 8)
    if TP_SIZE == 4:
        assert width == 6  # the qualified TP4 program
    else:
        assert sender * width * 3 * 2048 <= decode_matmul_module.TP_WIDE_IN1_CB_BUDGET_BYTES and 6 % width == 0
    # two readers per bank only on the qualified shapes; elsewhere at TP1/TP2 one reader, at TP4 a refusal
    assert decode_matmul_module.qualified_workers_per_dram_bank(2560, 8192, 2) == 2
    if TP_SIZE == 4:
        with pytest.raises(ValueError, match="two readers per DRAM bank are not qualified"):
            decode_matmul_module.bank_tiles(mesh, 2560, 6144, 2)
    else:
        assert decode_matmul_module.qualified_workers_per_dram_bank(2560, 6144, 2) == 1
        assert decode_matmul_module.bank_tiles(mesh, 2560, 6144, 2) == decode_matmul_module.bank_tiles(
            mesh, 2560, 6144, 1
        )


def _links(pairs):
    return [[{"chip": a, "chan": ca}, {"chip": b, "chan": cb}] for (a, ca), (b, cb) in pairs]


def test_one_and_two_chip_routes_of_the_p150_x2_box() -> None:
    # As read on this box: logical chip 0 is KMD node 1, two 200G channels between the pair.
    descriptor = {
        "chips_with_mmio": [{0: 1}, {1: 0}],
        "ethernet_connections": _links([((0, 4), (1, 4)), ((0, 6), (1, 6))]),
    }
    chips = parse_chips_with_mmio(descriptor, expected_device_nodes={0, 1}, count=2)
    route = derive_canonical_line_route(descriptor, chips)
    assert route == (0, 1) and route_device_nodes(route, chips) == (1, 0)
    with pytest.raises(PhysicalRouteError, match="expected four distinct local chips"):
        parse_chips_with_mmio(descriptor)
    single = {"chips_with_mmio": [{0: 0}], "ethernet_connections": []}
    chips = parse_chips_with_mmio(single, expected_device_nodes={0}, count=1)
    assert derive_canonical_line_route(single, chips) == (0,) and route_device_nodes((0,), chips) == (0,)
    two_profile = hardware_profiles.HARDWARE_PROFILES["p150-x2-tp2"]
    one_profile = hardware_profiles.HARDWARE_PROFILES["p150-x2-tp1"]
    assert two_profile.tp_size == 2 and two_profile.system_mesh_local_shape == (1, 2)
    assert hardware_profiles.mesh_graph_descriptor_path(two_profile).is_file()
    assert one_profile.tp_size == 1 and one_profile.mesh_graph_descriptor is None
    # UMD's first card (TT_VISIBLE_DEVICES=0) is KMD node 1 on that box
    assert one_profile.ethernet_graph == "single" and one_profile.visible_devices == "0"
    assert one_profile.device_nodes == (1,)


# --------------------------------------------------------------------------- the composed chains on the fake


def _placement() -> Qwen38Placement:
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        residual_branches=BRANCHES,
        residual_rank=RANK,
        residual_width=BRANCHES * HIDDEN,
        rms_norm_eps=1e-6,
        vocab_size=248320,
        num_experts=512,
    )
    return Qwen38Placement(config, mesh_shape=MESH_SHAPE, physical_ids=tuple(range(TP_SIZE)))


def _bf16(*shape, scale=1.0):
    return (torch.randn(*shape) * scale).to(torch.bfloat16)


def _gr_source(placement) -> Qwen38GatedResidualWeights:
    torch.manual_seed(5)
    width = BRANCHES * HIDDEN
    return Qwen38GatedResidualWeights(
        placement=placement,
        layer_index=0,
        block="attn",
        norm=_bf16(width, scale=0.1),
        down=_bf16(RANK, width, scale=width**-0.5),
        up=_bf16(width, RANK, scale=RANK**-0.5),
        inject=_bf16(BRANCHES, width, scale=width**-0.5),
    )


def _device(host: torch.Tensor, dim: int, dtype=BF16) -> FakeTensor:
    return sharded(host, dim=dim, dtype=dtype)


def _pcc(actual: torch.Tensor, expected: torch.Tensor) -> float:
    stacked = torch.stack((actual.float().flatten(), expected.float().flatten()))
    return float(torch.corrcoef(stacked)[0, 1])


@pytest.fixture
def chain_fake(monkeypatch):
    use_tile_padding(monkeypatch)
    fake = make_gr_ttnn()
    for module in (gr_module, final_mixer_module, decode_matmul_module):
        monkeypatch.setattr(module, "ttnn", fake)
    return fake


def test_gated_residual_chain_matches_the_oracle_at_this_width(chain_fake) -> None:
    placement = _placement()
    source = _gr_source(placement)
    prepared = gr_module._prepare_host_weights(source)
    flat = gr_module.FLAT_LOCAL_WIDTH
    weights = gr_module.Qwen38TTNNGatedResidualWeights(
        norm_scale=_device(prepared["norm_scale"].float(), 3, FP32),
        down_inject=_device(prepared["down_inject"], 2),
        up=_device(prepared["up"], 3),
        replicated_anchor=FakeTensor([torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16)] * TP, BF16, TILE),
        epsilon=1e-6,
        layer_index=0,
        block="attn",
        namespace="backbone",
    )
    module = object.__new__(gr_module.Qwen38TTNNGatedResidual)
    module.mesh_device, module.mesh_contract, module.weights = "mesh", FakeContract(), weights
    module.tt_ccl = SimpleNamespace(
        get_num_links=lambda axis: 1,
        get_and_cycle_ag_semaphore_handles=lambda axis: "ag",
        get_and_cycle_barrier_semaphore_handle=lambda axis: "barrier",
    )
    module.collective_topology, module.compute_config = "linear", "compute"
    module.down_inject_act_memory_config = module.up_act_memory_config = chain_fake.DRAM_MEMORY_CONFIG
    module.down_inject_program_config, module.up_program_config = "down", "up"
    # the interleaved down_inject (TP2) takes the slab's 2D-multicast config
    module.prefill_dense = SimpleNamespace(program_config=lambda rows, k, n: "down")
    module._row_tile_config = "down"  # its one-tile-row 1D config (built once from the device grid)
    module.norm_scale_flat = chain_fake.experimental.view(weights.norm_scale, (1, 1, 1, flat))
    reference = Qwen38GatedResidual(source)

    torch.manual_seed(9)
    residual = _bf16(1, 1, BRANCHES * HIDDEN)
    block_output = _bf16(1, 1, HIDDEN)
    device_residual = _device(residual.reshape(1, BRANCHES, 1, HIDDEN), 3)
    block_input, state = module.read(device_residual)
    expected_input, expected_state = reference.read(residual)
    assert block_input.shape == (1, 1, 1, LOCAL)
    assert _pcc(cat_shards(block_input), expected_input) > 0.9999
    written = module.write(_device(block_output.reshape(1, 1, 1, HIDDEN), 3), state)
    expected_written = reference.write(block_output, expected_state)
    got = cat_shards(written).reshape(1, 1, BRANCHES * HIDDEN)
    assert _pcc(got - residual.float(), expected_written.float() - residual.float()) > 0.9999


def test_final_mixer_chain_matches_the_oracle_at_this_width(chain_fake) -> None:
    placement = _placement()
    torch.manual_seed(13)
    width = BRANCHES * HIDDEN
    source = FinalMixerSource(
        placement=placement,
        norm=_bf16(width, scale=0.1),
        down=_bf16(RANK, width, scale=width**-0.5),
        up=_bf16(width, RANK, scale=RANK**-0.5),
    )
    prepared = final_mixer_module._prepare(source)
    weights = SimpleNamespace(
        norm_scale=_device(prepared["norm_scale"].float(), 3, FP32),
        down=_device(prepared["down"], 2),
        up=_device(prepared["up"], 3),
        replicated_anchor=FakeTensor([torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16)] * TP, BF16, TILE),
    )
    module = object.__new__(final_mixer_module.Qwen38TTNNFinalMixer)
    module.mesh_device, module.mesh_contract, module.weights = "mesh", FakeContract(), weights
    module.collective_topology, module.compute_config, module.weight_compute_config = "linear", "c", "c"
    module.down_act_memory_config = module.up_act_memory_config = chain_fake.DRAM_MEMORY_CONFIG
    module.down_program_config, module.up_program_config = "down", "up"
    module.norm_scale_flat = chain_fake.experimental.view(
        weights.norm_scale, (1, 1, 1, final_mixer_module.FLAT_LOCAL_WIDTH)
    )
    reference = Qwen38FinalMixer(source)

    residual = _bf16(1, 1, width)
    output = module(_device(residual.reshape(1, BRANCHES, 1, HIDDEN), 3))
    assert output.shape == (1, 1, 1, LOCAL)
    assert _pcc(cat_shards(output), reference(residual)) > 0.9999
    rows = _bf16(1, 8, width)
    device_rows = _device(rows.reshape(8, BRANCHES, HIDDEN).permute(1, 0, 2).reshape(1, BRANCHES, 8, HIDDEN), 3)
    rows_output = module.rows(device_rows)
    assert rows_output.shape == (1, 1, 8, LOCAL)
    assert _pcc(cat_shards(rows_output).reshape(1, 8, HIDDEN), reference(rows)) > 0.9999


def test_reduce_scatters_take_l1_small_semaphores_and_all_reduce_composes_them() -> None:
    """At TP2 and TP4 every reduce-scatter allocates its semaphores in L1_SMALL (the chain race: semaphores allocated
    in L1 at enqueue over temporaries earlier ops still read), and an all-reduce whose last dim splits into whole tiles
    per device is that reduce-scatter + an all-gather; any other all-reduce stays ``ttnn.all_reduce``."""

    calls = []

    def record(name):
        def op(tensor, **kwargs):
            calls.append((name, kwargs))
            return SimpleNamespace(shape=tensor.shape, name=name)

        return op

    fake = SimpleNamespace(
        reduce_scatter=record("reduce_scatter"),
        all_gather=record("all_gather"),
        all_reduce=record("all_reduce"),
        deallocate=lambda tensor: calls.append(("deallocate", {})),
    )
    collectives = TPCollectives({"ttnn": fake})
    if TP_SIZE == 1:
        return  # no collective runs at TP1 (the identity tests above)
    partial = SimpleNamespace(shape=(1, 1, 1, 320))  # the final mixer's partial: 160 columns at TP2, 80 at TP4
    collectives.reduce_scatter(partial, dim=3, memory_config="dram")
    collectives.all_reduce(partial, memory_config="dram", topology="linear")
    names = [name for name, _ in calls]
    assert calls[0][1]["use_l1_small_for_semaphores"] is True
    if TP_SIZE == 2:
        assert names[1:] == ["reduce_scatter", "all_gather", "deallocate"]
        assert calls[1][1]["use_l1_small_for_semaphores"] is True and calls[2][1]["dim"] == 3
    else:
        assert names[1:] == ["all_reduce"]  # 320 / 4 is no whole tile: ttnn.all_reduce's gather + local sum
        assert "use_l1_small_for_semaphores" not in calls[1][1]
    # the embedding's owner-select partial splits into whole tiles at both widths (640 / 1280 columns per device)
    del calls[:]
    collectives.all_reduce(SimpleNamespace(shape=(1, 1, 1, 2560)), memory_config="dram", topology="linear")
    assert [name for name, _ in calls] == ["reduce_scatter", "all_gather", "deallocate"]
    assert calls[0][1]["use_l1_small_for_semaphores"] is True and calls[0][1]["dim"] == 3
    assert calls[1][1]["dim"] == 3 and calls[1][1]["topology"] == "linear"
    # a caller's explicit choice stands
    del calls[:]
    collectives.reduce_scatter(partial, dim=3, memory_config="dram", use_l1_small_for_semaphores=False)
    assert calls[0][1]["use_l1_small_for_semaphores"] is False
