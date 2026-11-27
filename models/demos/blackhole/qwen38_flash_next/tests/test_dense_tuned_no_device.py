# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""T13 without a device: ``prefill_dense.tuned_row_group_config`` (the row-group linears' K / M blocks) changes only
``in0_block_w``, the M block and the per-core M of a row group's config, fits the slab L1 budget, never ranks worse than
main's config, and is off for a slab's rows and under ``QWEN38_DENSE_PROJ_TUNED=0``; the modules' call sites take it.
The bitwise argument (fp32 DEST, no packer L1 acc: exact K-block reloads) is checked on the device by
validation/dense-t13 probes; here the compute configs the call sites run are checked for those two flags."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn, prefill_dense as pd
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MAX_SLAB_ROWS
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import prefill_matmul_program_config


class _Mesh:
    def __init__(self, x: int = 13, y: int = 10) -> None:
        self.grid = SimpleNamespace(x=x, y=y)

    def compute_with_storage_grid_size(self):
        return self.grid


# (k, n, weight dtype, out dtype, cap, base rule): the TP2 row-group linears
SHAPES = (
    (2560, 6144, ttnn.bfloat8_b, ttnn.bfloat16, 20, pd.wide_prefill_matmul_program_config),  # QSA qg (wide form)
    (2560, 512, ttnn.bfloat8_b, ttnn.bfloat16, 40, pd.wide_prefill_matmul_program_config),  # QSA [k | v]
    (3072, 2560, ttnn.bfloat8_b, ttnn.bfloat16, 32, pd.wide_prefill_matmul_program_config),  # QSA / GDN out
    (2560, 672, ttnn.bfloat8_b, ttnn.bfloat16, 40, pd.wide_prefill_matmul_program_config),  # MoE [gate | up | s]
    (320, 2560, ttnn.bfloat8_b, ttnn.bfloat16, 40, pd.wide_prefill_matmul_program_config),  # MoE shared down
    (2560, 512, ttnn.bfloat16, ttnn.bfloat16, 20, prefill_matmul_program_config),  # MoE router (exact)
    (5120, 384, ttnn.bfloat16, ttnn.float32, 32, pd.wide_prefill_matmul_program_config),  # GR down (chain)
)
ROWS = (2176, 3200, 4096, 6144, 8192, 12288, 15616, 16384)


def _estimate(config, weight_dtype, out_dtype):
    return pd.slab_linear_l1_bytes(
        config,
        activation_tile_bytes=pd.TILE_BYTES_BY_DTYPE[ttnn.bfloat16],
        weight_tile_bytes=pd.TILE_BYTES_BY_DTYPE[weight_dtype],
        out_tile_bytes=pd.TILE_BYTES_BY_DTYPE[out_dtype],
    )


@pytest.mark.parametrize("grid", ((13, 10), (11, 10)))
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("k,n,weight_dtype,out_dtype,cap,rule", SHAPES)
def test_tuned_changes_only_k_and_m_blocks(monkeypatch, grid, rows, k, n, weight_dtype, out_dtype, cap, rule) -> None:
    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", True)
    mesh = _Mesh(*grid)
    base = pd.row_group_program_config(rule, mesh, rows, k, n)
    tuned = pd.tuned_row_group_config(mesh, base, rows, k, k_cap=cap, weight_dtype=weight_dtype, out_dtype=out_dtype)
    for field in ("out_subblock_h", "out_subblock_w", "per_core_N", "transpose_mcast", "fuse_batch"):
        assert getattr(tuned, field) == getattr(base, field), field
    assert (tuned.out_block_w or tuned.per_core_N) == (base.out_block_w or base.per_core_N)
    assert tuned.compute_with_storage_grid_size.x == base.compute_with_storage_grid_size.x
    k_tiles, m_tiles = k // 32, rows // 32
    assert k_tiles % tuned.in0_block_w == 0
    block_h = tuned.out_block_h or tuned.per_core_M
    assert tuned.per_core_M % block_h == 0 and block_h % tuned.out_subblock_h == 0
    assert tuned.per_core_M * tuned.compute_with_storage_grid_size.y >= m_tiles
    assert tuned.compute_with_storage_grid_size.y <= grid[1]
    if tuned is not base:
        assert tuned.in0_block_w <= cap and 2 <= block_h <= 8
        assert _estimate(tuned, weight_dtype, out_dtype) <= pd.SLAB_L1_BUDGET_BYTES
        main_h = base.out_block_h or base.per_core_M
        assert pd._row_group_cost(tuned.per_core_M, block_h, tuned.in0_block_w) < pd._row_group_cost(
            base.per_core_M, main_h, base.in0_block_w
        )


def test_tuned_is_off_for_slabs_and_by_switch(monkeypatch) -> None:
    mesh = _Mesh()
    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", True)
    slab = pd.row_group_program_config(pd.wide_prefill_matmul_program_config, mesh, MAX_SLAB_ROWS, 3072, 2560)
    assert pd.tuned_row_group_config(mesh, slab, MAX_SLAB_ROWS, 3072, k_cap=32, weight_dtype=ttnn.bfloat8_b) is slab
    group = pd.row_group_program_config(pd.wide_prefill_matmul_program_config, mesh, 16384, 3072, 2560)
    assert pd.tuned_row_group_config(mesh, group, 16384, 3072, k_cap=32, weight_dtype=ttnn.bfloat8_b) is not group
    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", False)
    assert pd.tuned_row_group_config(mesh, group, 16384, 3072, k_cap=32, weight_dtype=ttnn.bfloat8_b) is group
    dense = pd.Qwen38TTNNPrefillDense(mesh)
    assert dense.tuned_program_config(16384, 3072, 2560, k_cap=32, weight_dtype=ttnn.bfloat8_b) is dense.program_config(
        16384, 3072, 2560
    )


def test_switch_env_name() -> None:
    assert pd.DENSE_PROJ_TUNED_ENV == "QWEN38_DENSE_PROJ_TUNED"


@pytest.mark.parametrize("rows", range(2176, 16385, 128))
def test_gdn_projections_take_the_shared_rule(monkeypatch, rows) -> None:
    """GDN's T11 configs are the shared helper's at caps 20 / 32 (and main's config with QWEN38_GDN_PROJ_TUNED=0)."""

    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", True)
    monkeypatch.setattr(gdn, "ROW_GROUP_PROJECTION_TUNED", True)
    mesh = _Mesh()
    blocks = gdn.slab_linear_column_blocks(gdn.PROJECTION_WIDTH_PER_DEVICE)
    block_n = blocks[0][1] - blocks[0][0]
    base_in = pd.row_group_blocked_program_config(
        pd.wide_prefill_matmul_program_config, mesh, rows, gdn.HIDDEN_SIZE, gdn.PROJECTION_WIDTH_PER_DEVICE, block_n
    )
    tuned = gdn.tuned_row_group_config(mesh, base_in, rows, gdn.HIDDEN_SIZE, which="in", weight_dtype=ttnn.bfloat8_b)
    assert repr(tuned) == repr(
        pd.tuned_row_group_config(mesh, base_in, rows, gdn.HIDDEN_SIZE, k_cap=20, weight_dtype=ttnn.bfloat8_b)
    )
    assert tuned.in0_block_w > base_in.in0_block_w  # T11: wider K blocks at every row group
    monkeypatch.setattr(gdn, "ROW_GROUP_PROJECTION_TUNED", False)
    assert gdn.tuned_row_group_config(mesh, base_in, rows, gdn.HIDDEN_SIZE, which="in", weight_dtype=ttnn.bfloat8_b) is base_in


def _qsa(mesh):
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    module = object.__new__(qsa.Qwen38TTNNQSA)
    module.mesh_device = mesh
    module.prefill_dense = pd.Qwen38TTNNPrefillDense(mesh)
    module.weights = SimpleNamespace(weight_dtype=ttnn.bfloat8_b)
    return qsa, module


@pytest.mark.parametrize("exact", (False, True))
@pytest.mark.parametrize("rows", (4096, 8192, 16384))
def test_qsa_one_call_config(monkeypatch, rows, exact) -> None:
    """The QSA row group's one-call config (qg, index_q, index_k): main's T9 config tuned; off by switch."""

    qsa, module = _qsa(_Mesh())
    k = qsa.HIDDEN_SIZE
    n = 2 * qsa.LOCAL_QUERY_WIDTH if not exact else qsa.INDEX_QUERY_HEADS_PER_DEVICE * qsa.INDEX_HEAD_DIM
    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", False)
    main = module._one_call_config(rows, k, n, exact=exact)
    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", True)
    tuned = module._one_call_config(rows, k, n, exact=exact)
    assert main is not None and tuned is not None
    assert repr(tuned) == repr(
        pd.tuned_row_group_config(module.mesh_device, main, rows, k, k_cap=qsa.ROW_GROUP_K_CAP, weight_dtype=ttnn.bfloat8_b)
    )
    for field in ("out_subblock_h", "out_subblock_w", "per_core_N"):
        assert getattr(tuned, field) == getattr(main, field)
    # a slab keeps its own path / config
    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", True)
    slab = module._one_call_config(MAX_SLAB_ROWS, k, n, exact=exact)
    monkeypatch.setattr(pd, "ROW_GROUP_TUNED", False)
    assert repr(slab) == repr(module._one_call_config(MAX_SLAB_ROWS, k, n, exact=exact))


def test_compute_configs_reload_exactly() -> None:
    """The bitwise argument's premise at every tuned call site: fp32 DEST and packer_l1_acc off (source check: the
    modules build these configs from a device arch at construction)."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.ttnn import gr, moe, qsa

    for module, names in (
        (qsa.Qwen38TTNNQSA, ("projection_compute_config",)),
        (moe.Qwen38TTNNMoE, ("compute_config", "shared_compute_config")),
        (gr.Qwen38TTNNGatedResidual, ("compute_config",)),
        (gdn.Qwen38TTNNGDN, ("projection_compute_config",)),
    ):
        source = inspect.getsource(module.__init__)
        for name in names:
            start = source.index(f"self.{name} = ttnn.init_device_compute_kernel_config(")
            block = source[start : source.index(")", source.index("packer_l1_acc", start)) + 1]
            assert "fp32_dest_acc_en=True" in block, (module.__name__, name)
            assert "packer_l1_acc=False" in block, (module.__name__, name)
