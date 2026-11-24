# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""U4's fused kernels at the process's TP width (``QWEN38_TP``): the registry admissions and each kernel's TP geometry.

TP4's values are pinned literally (the validated release path must stay identical); TP2 / TP1 get the geometry the
device proofs ran with (lab note ``2026-11-18 - q38fn fused dense``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_chain
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry

# The U4 block of registry.TP_ADMITTED: kernel -> widths (TP4 always).
ALL_WIDTHS = {1, 2, 4}
U4_ADMITTED = {
    name: ALL_WIDTHS
    for name in (
        "router_tail",
        "gr_read",
        "gr_write",
        "shared_expert",
        "moe_post",
        "moe_dense",
        "greedy_tail",
        "candidate_row",
        "sampler_tail",
        "ple",
        "position_derive",
    )
}
U4_ADMITTED["gr_recip_last"] = {2, 4}  # gr_fold's line transports: TP4's four devices, TP2's two; TP1 has no line
U4_KERNELS = (
    "gr_read",
    "gr_write",
    "gr_recip_last",
    "ple",
    "greedy_tail",
    "candidate_row",
    "sampler_tail",
    "router_tail",
    "position_derive",
    "shared_expert",
    "moe_post",
    "moe_dense",
)


def test_u4_admissions_are_the_proven_widths() -> None:
    for name in U4_KERNELS:
        expected = U4_ADMITTED.get(name, {4})
        assert set(registry.tp_admitted(name)) == expected, name
        assert (name in fused.enabled_names({}, tp=TP_SIZE)) == (TP_SIZE in expected and name in fused.default_names())


def test_gr_read_geometry() -> None:
    g = fused.gr_read
    assert g.TP_SIZE == TP_SIZE
    assert g.AVG_SCALER_BITS == 0x39CCCCCD  # 1/2560: the RMS mean over the global hidden at every width
    assert (g.DOWN_SPILL, g.UP_SPILL, g.PARTIAL_TILES, g.LOW_RANK_CORES, g.GATE_COLUMNS) == (8, 6, 12, 4, 5)
    expected = {
        4: (640, 2560, 20, 80, 4, 4, {}),
        2: (1280, 5120, 40, 160, 2, 8, {"defines": [("GR_EXACT_FP32_SUM", "1")], "unpack_to_dest_fp32": (0,)}),
        1: (2560, 10240, 80, 320, 1, 8, {"defines": [("GR_EXACT_FP32_SUM", "1")], "unpack_to_dest_fp32": (0,)}),
    }[TP_SIZE]
    got = (
        g.LOCAL_HIDDEN,
        g.FLAT_WIDTH,
        g.HIDDEN_TILES,
        g.FLAT_TILES,
        g.STATS_TILES,
        g.GATE_ROWS,
        g.LOWRANK_SUM,
    )
    assert got == expected


class _Config:
    def __init__(self, in0_block_w: int) -> None:
        self.in0_block_w = in0_block_w


class _Module:
    def __init__(self, down: int, up: int) -> None:
        self.down_inject_program_config = _Config(down)
        self.up_program_config = _Config(up)


def test_gr_read_spills_follow_the_validated_tp4_values_and_none_elsewhere() -> None:
    g = fused.gr_read
    if TP_SIZE == 4:
        assert g.chain_spills(_Module(8, 6)) == (8, 6)
        with pytest.raises(RuntimeError, match="validated with spills"):
            g.chain_spills(_Module(8, 3))
    else:
        # the current chain reloads its fp32 partials exactly: the whole K is one block
        assert g.chain_spills(_Module(8, 3)) == (g.FLAT_TILES, g.PARTIAL_TILES)


def test_gr_read_tp1_split_and_tp4_untouched() -> None:
    g = fused.gr_read
    expected = {
        4: (1, 20, 1, 80, 8, 12, (), (), {}),
        2: (1, 40, 1, 160, 32, 48, (), (), None),
        1: (2, 40, 2, 64, 32, 48, (("GR_GATE_TILES", "2"),), (("GR_STREAM_REPEAT", "1"),), None),
    }[TP_SIZE]
    got = (
        g.NORM_SPLIT,
        g.NORM_TILES,
        g.GATE_TILES_PER_CORE,
        g.DOWN_WEIGHT_CB_TILES,
        g.DOWN_WEIGHT_BATCH,
        g.UP_WEIGHT_BATCH,
        g.GATE_DEFINES,
        g.GATE_READER_DEFINES,
    )
    assert got == expected[:8]
    if TP_SIZE == 4:
        assert g.LOWRANK_SUM == {}  # TP4's validated programs: no define, no UnpackToDest


def test_shared_expert_geometry() -> None:
    se = fused.shared_expert
    assert (se.DEVICES, se.LOCAL_INTERMEDIATE, se.GATE_TILES, se.CAT_WIDTH, se.TILES_PER_CORE) == {
        4: (4, 160, 5, 352, 1),
        2: (2, 320, 10, 672, 2),
        1: (1, 640, 20, 1312, 4),
    }[TP_SIZE]
    assert se.DEFINES == (() if TP_SIZE == 4 else (("SHARED_TILES_PER_CORE", str(se.TILES_PER_CORE)),))


def test_ple_geometry() -> None:
    ple = fused.ple
    assert (ple.LOCAL_HIDDEN, ple.LOCAL_TILES, ple.STATS_TILES) == {
        4: (640, 20, 4),
        2: (1280, 40, 2),
        1: (2560, 80, 1),
    }[TP_SIZE]
    assert ple.CONV_DEFINES == (() if TP_SIZE == 4 else (("PLE_BRANCH_TILES", str(ple.LOCAL_TILES)),))


def test_ple_norm_gamma_per_branch(monkeypatch) -> None:
    """The group norms scale branch r by gamma row r (the chain's per-branch form, U5's fix) at every TP width (TP4
    since the user's decision); the flag off gives the old FUSE_GAMMA broadcast program (no define, no UnpackToDest)."""

    ple = fused.ple
    assert ple.per_branch_gamma()

    def norm_program():
        captured = []
        monkeypatch.setattr(ple.fp, "compute_kernel", lambda *args, **kwargs: captured.append((args, kwargs)))
        ple._norm_compute("cores")
        ((args, kwargs),) = captured
        assert args == (ple.NORM_COMPUTE, "cores", [ple.LOCAL_TILES, ple.STATS_TILES, 4, 16])
        return kwargs

    assert norm_program() == {"defines": (("PLE_PER_BRANCH_GAMMA", "1"),), "fp32_dest": True, "unpack_to_dest_fp32": (4, 7)}
    monkeypatch.setattr(ple_chain, "PER_BRANCH_NORM_GAMMA", False)
    assert norm_program() == {"defines": (), "fp32_dest": True, "unpack_to_dest_fp32": ()}


def test_greedy_tail_scan_staging() -> None:
    gt = fused.greedy_tail
    assert gt.SCAN_CORES == {4: 40, 2: 80, 1: 160}[TP_SIZE]
    # TP4: 1940 tiles over 40 cores (49 at most per core): the validated 4 pages, with and without the candidate list
    assert gt.scan_stage_pages(49) == gt.scan_stage_pages(49, gt.CANDIDATES) == 4
    # TP2: 3880 tiles over 80 cores (49 per core); TP1: 7760 tiles over the 110-core grid (71 per core)
    assert gt.scan_stage_pages(71, gt.CANDIDATES) == 5
    assert gt.scan_stage_pages(97, gt.CANDIDATES) == 7  # 40 cores at TP2 would need 7 pages, not 4


def test_sampler_tail_lanes() -> None:
    st = fused.sampler_tail
    assert (st.LANES, st.ROW_LANES) == (32 * TP_SIZE, 64 * TP_SIZE)


def test_gr_write_geometry() -> None:
    w = fused.gr_write
    assert (w.LOCAL_HIDDEN, w.HIDDEN_TILES, w.UNITS) == {4: (640, 20, 80), 2: (1280, 40, 160), 1: (2560, 80, 320)}[
        TP_SIZE
    ]


def test_gr_write_stages_the_injection_only_off_tp4() -> None:
    """On the p150's 110-core grid TP4's 80 units are one per core (the program keeps its single per-unit injection
    read: no define, CB or named args); TP2's 160 / TP1's 320 put 2 / 3 on a core, which stage the tile once."""

    w = fused.gr_write
    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    work = fused.program.split_work(w.UNITS, mesh, cores=min(w.UNITS, 110))
    assert (max(c.count for c in work), w.staged(work)) == {4: (1, False), 2: (2, True), 1: (3, True)}[TP_SIZE]
    assert w.CB_INJECTION not in dict(w.CBS).values()


def test_moe_fused_gates() -> None:
    assert moe_module.FUSED_MOE_TP_SIZES == {
        "router_tail": (1, 2, 4),
        "moe_post": (1, 2, 4),
        "shared_expert": (1, 2, 4),
        "moe_dense": (1, 2, 4),
        "moe_slab_reduce": (1, 2),
    }
    for name, widths in moe_module.FUSED_MOE_TP_SIZES.items():
        assert moe_module.moe_fused_admitted(name) == (TP_SIZE in widths)


def _uploaded_shared_weights(monkeypatch, tmp_path):
    """``Qwen38TTNNMoEWeights.from_checkpoint`` on a fake checkpoint source with the device calls stubbed: the
    tensorbin names it uploads (with their host shapes) and the weights object."""

    import torch

    import ttnn

    hidden, inter = moe_module.HIDDEN_SIZE, moe_module.INTERMEDIATE_SIZE
    source = SimpleNamespace(
        router_weight=torch.zeros(moe_module.ROUTED_EXPERTS, hidden),
        shared_gate_proj=torch.zeros(inter, hidden),
        shared_up_proj=torch.zeros(inter, hidden),
        shared_down_proj=torch.zeros(hidden, inter),
        shared_scalar_gate=torch.zeros(1, hidden),
    )
    uploads = {}

    def as_tensor(value, *, cache_file_name, **_kwargs):
        uploads[cache_file_name.name] = tuple(value.shape)
        return cache_file_name.name

    monkeypatch.setattr(moe_module, "Qwen38MoEWeights", lambda *args, **kwargs: source)
    monkeypatch.setattr(moe_module, "_layer_cache_dir", lambda *args: tmp_path)
    monkeypatch.setattr(moe_module, "dram_sharded_weight_memory_config", lambda *args: "dram-sharded")
    monkeypatch.setattr(moe_module, "replicate_tensor_2d_mesh_mapper", lambda mesh: "replicate")
    monkeypatch.setattr(ttnn, "ShardTensor2dMesh", lambda *args, **kwargs: "shard")
    monkeypatch.setattr(ttnn, "as_tensor", as_tensor)
    contract = SimpleNamespace(validate_mesh=lambda mesh: None, validate_tensor=lambda tensor, **kwargs: None)
    weights = moe_module.Qwen38TTNNMoEWeights.from_checkpoint(
        "checkpoint",
        "placement",
        "mesh",
        contract,
        tmp_path,
        layer_index=0,
        tt_metal_sha="sha",
        shared_dtype=ttnn.bfloat8_b,
    )
    return uploads, weights


def test_shared_expert_weights_are_the_merged_one_off_tp4(monkeypatch, tmp_path) -> None:
    """Off TP4 the [gate | up | scalar | 0] weight is the shared expert's only gate / up / scalar copy (every form reads
    it); TP4 keeps the separate weights (and the merged one beside them with the fused shared expert on)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import prefill_dense

    uploads, weights = _uploaded_shared_weights(monkeypatch, tmp_path)
    cat = fused.shared_expert.CAT_WIDTH
    merged = {"shared_gate_up_scalar_dram_sharded.bf8b": (1, 1, 2560, TP_SIZE * cat)}
    common = {"router_replicated_dram_sharded": (1, 1, 2560, 512), "shared_down_dram_sharded.bf8b": (1, 1, 640, 2560)}
    separate = {
        "shared_gate_dram_sharded.bf8b": (1, 1, 2560, 640),
        "shared_up_dram_sharded.bf8b": (1, 1, 2560, 640),
        "shared_scalar_gate_replicated_dram_sharded.bf8b": (1, 1, 2560, 1),
    }
    assert moe_module.SHARED_MERGED_ONLY == (TP_SIZE != 4)
    if TP_SIZE == 4:
        assert uploads == {**common, **separate, **merged}
        (sibling,) = prefill_dense.resident_plan("moe", "bf8")
        assert (sibling.name, sibling.n, sibling.columns) == ("shared_gate_up", 320, prefill_dense.SHARED_COLUMNS)
    else:
        assert uploads == {**common, **merged}
        assert (weights.shared_gate, weights.shared_up, weights.shared_scalar_gate) == (None, None, None)
        assert weights.shared_gate_up_scalar == "shared_gate_up_scalar_dram_sharded.bf8b"
        # no resident [gate | up] slab sibling either: the slab reads the merged weight's per-slab copy
        assert prefill_dense.resident_plan("moe", "bf8") == ()
        assert prefill_dense.plan_bytes_per_device({"qsa": "bf8", "moe": "bf8"}) == sum(
            12 * spec.bytes for spec in prefill_dense.resident_plan("qsa", "bf8")
        )


def test_shared_expert_weights_merged_off_tp4_even_with_the_fused_form_off(monkeypatch, tmp_path) -> None:
    """``QWEN38_FUSED_OFF=shared_expert``: the composed chain serves; off TP4 it reads the merged weight too."""

    monkeypatch.setenv(registry.OFF_ENV, "shared_expert")
    uploads, weights = _uploaded_shared_weights(monkeypatch, tmp_path)
    assert ("shared_gate_up_scalar_dram_sharded.bf8b" in uploads) == (TP_SIZE != 4)
    assert ("shared_gate_dram_sharded.bf8b" in uploads) == (TP_SIZE == 4)


def test_gr_fold_line_geometry() -> None:
    """The line transport's devices are the process's TP width (4 validated, 2 admitted); TP1 has none."""

    g = fused.gr_fold
    assert g.TP_SIZE == TP_SIZE == fused.gr_recip_last.TP_SIZE
    assert dict(g.neighbour_histogram(4)) == {1: 2, 2: 2}  # TP4's validated check, unchanged
    assert dict(g.neighbour_histogram(2)) == {1: 2}
    assert g.TRANSPORT == {"partials": (fused.program.ttnn.CoreCoord(6, 0), fused.program.ttnn.CoreCoord(7, 0))}
    if TP_SIZE == 1:
        with pytest.raises(ValueError, match="two or more devices"):
            g.Line(SimpleNamespace(shape=(1, 1)))
