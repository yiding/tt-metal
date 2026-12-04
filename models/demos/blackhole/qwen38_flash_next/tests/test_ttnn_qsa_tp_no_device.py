# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The QSA layer at the process's TP (``QWEN38_TP`` 4, 2 or 1) against the CPU oracle, without a device.

The real :class:`Qwen38TTNNQSA` op chains run on the torch-backed ttnn (``helpers/torch_ttnn.make_qsa_ttnn``, a 1 x TP
mesh; every float op in fp64 rounded once to its dtype) with random checkpoint-shaped weights packed by the loader's
own :func:`qsa_device_weight_blocks`, and are compared with ``tt/qsa.py``'s dense oracle over the same tokens: the
eager and the position-generic decode from position 0, and a prefill of 32/128-row chunks or 1024-row slabs handed off
to the generic decode, the long plan past the 2048-token index budget (the top-k then drops blocks).

Run per TP:  ``QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_ttnn_qsa_tp_no_device.py``
(``QWEN38_QSA_TP_LONG=1`` adds the plan past the index budget, a few minutes of CPU reference per TP)
"""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

from models.demos.blackhole.qwen36.tt.attention import rope_tp as rope_module
from models.demos.blackhole.qwen38_flash_next.tests.helpers.model import qsa_causal_mask, qsa_position_embeddings
from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    BF16,
    ROW_MAJOR,
    TP,
    FakeContract,
    FakeTensor,
    cat_shards,
    hidden_sharded,
    make_qsa_ttnn,
    patch_ttnn,
    replicated,
    sharded,
    u32_scalar,
    use_tile_padding,
)
from models.demos.blackhole.qwen38_flash_next.tt.qsa import Qwen38QSA, Qwen38QSADimensions, Qwen38QSAWeights
from models.demos.blackhole.qwen38_flash_next.ttnn import contracts as contracts_module
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as decode_matmul_module
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import prefill_dense as prefill_dense_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE, is_slab_rows
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import (
    COMPRESS_RATIO,
    HEAD_DIM,
    HIDDEN_SIZE,
    INDEX_HEAD_DIM,
    INDEX_QUERY_HEADS_PER_DEVICE,
    KV_ROW_WIDTH,
    LOCAL_KV_HEADS,
    LOCAL_KV_WIDTH,
    LOCAL_QUERY_WIDTH,
    QUERY_HEADS_PER_DEVICE,
    Qwen38TTNNQSA,
    Qwen38TTNNQSAChunkConstants,
    Qwen38TTNNQSAPositionConstants,
    Qwen38TTNNQSAWeights,
    chunk_handoff_ring_select_rows,
    derive_qsa_chunk_inputs,
    derive_qsa_position_inputs,
)

ALLOCATED_CONTEXT = 4096
BLOCKS = ALLOCATED_CONTEXT // COMPRESS_RATIO
LAYER = 3
# The fake's float ops are fp64 rounded once per op, the oracle's torch BF16: rows agree to a few BF16 ulps except where
# a near-tie at the top-k boundary picks another block.
PCC_FLOOR = 0.999
QSA_FUSED = (
    "qsa_index_tail",
    "qsa_main_tail",
    "qsa_post_attention",
    "qsa_widen_partial",
    "qsa_selection_row",
    "qsa_score_merge",
    "qsa_rows",
    "qsa_rows_post_attention",
    "qsa_slab",
    "qsa_slab_score",
)
# The per-TP layout: local query heads, local K/V heads (their checkpoint heads per device), index heads, packed row.
LAYOUTS = {
    4: (6, ((0,), (0,), (1,), (1,)), 1, 512),
    2: (12, ((0,), (1,)), 2, 512),
    1: (24, ((0, 1),), 4, 1024),
}


class FakeMesh:
    def arch(self):
        return "BLACKHOLE"

    def dram_grid_size(self):
        return SimpleNamespace(x=8, y=1)

    def compute_with_storage_grid_size(self):
        return SimpleNamespace(x=11, y=10)


def _linear_fp64(a, w, *, memory_config=None, program_config=None, compute_kernel_config=None, dtype=None):
    """``ttnn.linear`` as one fp64 product per shard, rounded once (the fake's row-serial linear, batched)."""

    out_dtype = dtype or a.dtype
    results = []
    for x, wt in zip(a.torch_shards(), w.torch_shards()):
        weight = wt.reshape(wt.shape[-2], wt.shape[-1]).double()
        results.append((x.double() @ weight).to(out_dtype.torch))
    return FakeTensor(results, out_dtype, a.layout)


@pytest.fixture
def fake(monkeypatch):
    # The fake runs the op chains only: at TP4 the QSA programs (on by default) are switched off; at TP2/TP1 the module
    # refuses them itself.
    monkeypatch.setenv("QWEN38_FUSED_OFF", ",".join(QSA_FUSED))
    use_tile_padding(monkeypatch)
    # a tensor's buffer is its first shard's storage: the aliasing block view of the compressed cache (the 128-row and
    # slab tile writes) shares it, a copy does not
    monkeypatch.setattr(
        FakeTensor, "buffer_address", lambda self: self.locals[0].untyped_storage().data_ptr(), raising=False
    )
    fake = make_qsa_ttnn()
    fake.linear = _linear_fp64
    # the slab's 2D-multicast config with its fields readable (the row-block split reads per_core_M / per_core_N)
    fake.MatmulMultiCoreReuseMultiCastProgramConfig = lambda **fields: SimpleNamespace(**fields)
    patch_ttnn(monkeypatch, fake, qsa_module, contracts_module, rope_module, decode_matmul_module, prefill_dense_module)
    monkeypatch.setitem(decode_matmul_module.DENSE_DTYPE_TAGS, BF16, "bf16")
    monkeypatch.setitem(decode_matmul_module.DENSE_MATH_FIDELITY_NAMES, BF16, "HiFi4")
    # the slab's hoist decision on the numbers alone (no allocator to ask)
    monkeypatch.setattr(
        qsa_module,
        "slab_hoisted_mask_admission",
        lambda mesh, rows, blocks: qsa_module.admit_hoisted_masks(rows, blocks) if is_slab_rows(rows) else None,
    )
    return fake


# --------------------------------------------------------------------------- the layer and its oracle


def _oracle_weights(generator) -> Qwen38QSAWeights:
    def randn(*shape, scale):
        return (torch.randn(*shape, generator=generator) * scale).to(torch.bfloat16)

    dims = Qwen38QSADimensions(
        hidden_size=HIDDEN_SIZE,
        query_heads=24,
        kv_heads=2,
        head_dim=HEAD_DIM,
        rope_dim=64,
        index_query_heads=4,
        index_kv_heads=1,
        index_head_dim=INDEX_HEAD_DIM,
        token_budget=2048,
        compress_ratio=COMPRESS_RATIO,
        tp_size=TP_SIZE,
    )
    return Qwen38QSAWeights(
        layer_idx=LAYER,
        dimensions=dims,
        rms_norm_eps=1e-6,
        qg=randn(2 * 24 * HEAD_DIM, HIDDEN_SIZE, scale=0.02),
        k=randn(2 * HEAD_DIM, HIDDEN_SIZE, scale=0.02),
        v=randn(2 * HEAD_DIM, HIDDEN_SIZE, scale=0.02),
        out=randn(HIDDEN_SIZE, 24 * HEAD_DIM, scale=0.02),
        # zero-centred norms: the checkpoint stores delta-gamma
        q_norm=randn(HEAD_DIM, scale=0.1),
        k_norm=randn(HEAD_DIM, scale=0.1),
        index_qk=randn(5 * INDEX_HEAD_DIM, HIDDEN_SIZE, scale=0.02),
        index_q_norm=randn(INDEX_HEAD_DIM, scale=0.1),
        index_k_norm=randn(INDEX_HEAD_DIM, scale=0.1),
    )


def _device_weights(oracle: Qwen38QSAWeights) -> Qwen38TTNNQSAWeights:
    blocks = qsa_module.qsa_device_weight_blocks(oracle.qg, oracle.k, oracle.v, oracle.out, oracle.index_qk)

    def weight(name: str, layout_kn=None) -> FakeTensor:
        host, dim = blocks[name]
        tensor = replicated(host, BF16) if dim is None else sharded(host.to(torch.bfloat16), dim)
        if layout_kn is not None:  # the decode linear's one-reader DRAM bank layout the module validates
            tensor.memory_config_value = decode_matmul_module.dram_sharded_weight_memory_config(FakeMesh(), *layout_kn)
        return tensor

    def norm(value: torch.Tensor) -> FakeTensor:
        return replicated((value.float() + 1.0).reshape(1, 1, 1, -1), BF16)

    return Qwen38TTNNQSAWeights(
        source_kind="backbone",
        layer_index=LAYER,
        qg=weight("qg", (HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH)),
        k_pair_grouped=weight("k"),
        v_pair_grouped=weight("v"),
        out=weight("out", (LOCAL_QUERY_WIDTH, HIDDEN_SIZE)),
        q_norm=norm(oracle.q_norm),
        k_norm=norm(oracle.k_norm),
        index_q=weight("index_q"),
        index_k=weight("index_k"),
        index_q_norm=norm(oracle.index_q_norm),
        index_k_norm=norm(oracle.index_k_norm),
        weight_dtype=BF16,
    )


class _Layer:
    def __init__(self, length: int, seed: int = 20261118) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.oracle_weights = _oracle_weights(generator)
        self.mesh, self.contract = FakeMesh(), FakeContract()
        self.qsa = Qwen38TTNNQSA(
            self.mesh,
            self.contract,
            _device_weights(self.oracle_weights),
            layer_index=LAYER,
            allocated_context=ALLOCATED_CONTEXT,
        )
        self.length = length
        self.hidden = torch.randn(1, length, HIDDEN_SIZE, generator=generator).to(torch.bfloat16)
        self.cos, self.sin = qsa_position_embeddings(length)  # [1, L, 64] bf16 each
        self.position_constants = Qwen38TTNNQSAPositionConstants.build(self.mesh, self.contract, BLOCKS)

    def oracle(self) -> torch.Tensor:
        """Every row of the dense oracle over the whole sequence, ``[L, 2560]`` fp32."""

        output, _, _ = Qwen38QSA(self.oracle_weights).forward(
            self.hidden, (self.cos, self.sin), qsa_causal_mask(self.length)
        )
        return output[0].float()

    def rope_row(self, table: torch.Tensor, position: int) -> FakeTensor:
        return replicated(table[:, position].reshape(1, 1, 1, 64), BF16)

    def rope_rows(self, table: torch.Tensor, positions) -> FakeTensor:
        return replicated(table[0, list(positions)].reshape(1, 1, -1, 64), BF16)


def _pcc(got: torch.Tensor, expected: torch.Tensor) -> float:
    return float(torch.corrcoef(torch.stack((got.flatten().float(), expected.flatten().float())))[0, 1])


def _check(label: str, got: torch.Tensor, expected: torch.Tensor, floor: float = PCC_FLOOR) -> float:
    assert torch.isfinite(got).all(), f"{label}: non-finite output"
    score = _pcc(got, expected)
    logger.info(f"TP{TP_SIZE} {label}: PCC {score:.6f}")
    assert score >= floor, f"TP{TP_SIZE} {label}: PCC {score:.6f} < {floor}"
    return score


def _decode_generic(layer: _Layer, state, positions, expected: torch.Tensor, floor: float = PCC_FLOOR) -> None:
    for position in positions:
        inputs = derive_qsa_position_inputs(u32_scalar(position), layer.position_constants)
        token = hidden_sharded(layer.hidden[:, position : position + 1])
        output = layer.qsa.forward_decode_generic(
            token,
            state,
            cos=layer.rope_row(layer.cos, position),
            sin=layer.rope_row(layer.sin, position),
            block_start_cos=layer.rope_row(layer.cos, position & ~3),
            block_start_sin=layer.rope_row(layer.sin, position & ~3),
            position=inputs,
        )
        assert output.shape == (1, 1, 1, HIDDEN_SIZE // TP)
        _check(f"generic decode P={position}", cat_shards(output).reshape(-1), expected[position], floor)


# --------------------------------------------------------------------------- the tests


def test_tp_layout_of_the_qsa_constants_and_weights(fake) -> None:
    query_heads, kv_heads, index_heads, row_width = LAYOUTS[TP_SIZE]
    assert (QUERY_HEADS_PER_DEVICE, INDEX_QUERY_HEADS_PER_DEVICE, KV_ROW_WIDTH) == (query_heads, index_heads, row_width)
    assert LOCAL_KV_HEADS == len(kv_heads[0]) and LOCAL_KV_WIDTH == HEAD_DIM * LOCAL_KV_HEADS
    assert (
        tuple(tuple(qsa_module.kv_head_of(device, slot) for slot in range(LOCAL_KV_HEADS)) for device in range(TP_SIZE))
        == kv_heads
    )
    generator = torch.Generator().manual_seed(7)
    oracle = _oracle_weights(generator)
    blocks = qsa_module.qsa_device_weight_blocks(oracle.qg, oracle.k, oracle.v, oracle.out, oracle.index_qk)
    for device in range(TP_SIZE):
        shard = oracle.device_shard(device)
        assert shard.kv_head_indices == kv_heads[device]
        # the device's local K/V/index/qg/out blocks are the oracle's shard of the same heads
        for name, expected in (("k", shard.k), ("v", shard.v), ("index_q", shard.index_q), ("qg", shard.qg)):
            local = torch.chunk(blocks[name][0], TP_SIZE, dim=3)[device][0, 0]
            assert torch.equal(local, expected.transpose(0, 1)), name
        assert torch.equal(torch.chunk(blocks["out"][0], TP_SIZE, dim=2)[device][0, 0], shard.out.transpose(0, 1))
    layer = _Layer(8)
    qsa = layer.qsa
    assert tuple(qsa.index_gate.shape) == (1, 1, 32, INDEX_QUERY_HEADS_PER_DEVICE)
    state = qsa.allocate_generic_state()
    assert state.packed_kv_cache.shape == (1, 1, ALLOCATED_CONTEXT, KV_ROW_WIDTH)
    assert state.kv_staging.shape == (1, 1, 32, KV_ROW_WIDTH)
    qsa.release_generic_state(state)
    # The fused programs follow the TP geometry (registry TP_ADMITTED: the tails at every TP, the score merge where
    # there is something to merge); the merged projection weight is TP4's; the plain lane body allocates its state at
    # every TP (M4 W14a), the MTP lanes verify body refuses its state at TP2/TP1.
    # U6 (MTP): the composed verify body serves every TP, so its state allocates at TP2/TP1 too.
    assert fused.qsa_block.tp_admitted("qsa_main_tail")
    assert fused.qsa_block.tp_admitted("qsa_score_merge") == (TP_SIZE > 1)
    assert (qsa_module.FUSED_TP_ADMITTED, qsa_module.TP_COLLECTIVES) == (TP_SIZE == 4, TP_SIZE > 1)
    # the output reduce-scatter keeps its semaphores out of the L1 the chain's temporaries recycle (TP2 and TP4)
    assert qsa_module.REDUCE_SCATTER_KWARGS == ({"use_l1_small_for_semaphores": True} if TP_SIZE > 1 else {})
    verify = qsa.allocate_verify_state()
    for tensor in (verify.raw_history, verify.raw_rows):
        assert tuple(tensor.shape) == (1, 1, qsa_module.CACHE_WRITE_ROWS, INDEX_HEAD_DIM)
    qsa.release_verify_state(verify)
    lane_state = qsa.allocate_lane_state(2)
    assert tuple(lane_state.packed_kv_cache.shape) == (1, 1, 2 * qsa.allocated_context, qsa_module.KV_ROW_WIDTH)
    qsa.release_lane_state(lane_state)
    if TP_SIZE != 4:
        with pytest.raises(NotImplementedError, match="TP4 only"):
            qsa.allocate_lane_verify_state(2)


def _call_with_nones(program):
    """``program`` with None for every parameter that has no default (the TP refusal is its first statement)."""

    parameters = inspect.signature(program).parameters.values()
    positional = [None for p in parameters if p.default is p.empty and p.kind is p.POSITIONAL_OR_KEYWORD]
    keywords = {p.name: None for p in parameters if p.default is p.empty and p.kind is p.KEYWORD_ONLY}
    return program(*positional, **keywords)


def test_tp_fused_programs_admission(fake, monkeypatch) -> None:
    """With the fused defaults on, the module binds every QSA program the registry admits at this TP (TP_ADMITTED) and
    no other: TP2 all of them; TP4 all but the verify index tail (program 6, D40 C: proven at TP2 only); TP1 also
    without the verify rows' post-attention (program 5), the widened partial and the score merge (no collective to
    feed, nothing to merge). The programs with no form at TP1 refuse a direct call, and the rows post-attention
    admission refuses a shard it would gate only partly."""

    monkeypatch.delenv("QWEN38_FUSED_OFF", raising=False)
    monkeypatch.delenv("QWEN38_FUSED", raising=False)
    qsa = _Layer(8).qsa
    handles = {
        "qsa_index_tail": qsa._index_tail_fused,
        "qsa_main_tail": qsa._main_tail_fused,
        "qsa_post_attention": qsa._post_attention_fused,
        "qsa_widen_partial": qsa._widen_partial_fused,
        "qsa_selection_row": qsa._selection_row_fused,
        "qsa_score_merge": qsa._score_merge_fused,
        "qsa_rows": qsa._rows_fused,
        "qsa_rows_post_attention": qsa._post_attention_rows,
        "qsa_rows_index_tail": qsa._index_tail_rows,
    }
    expected = {
        4: set(handles) - {"qsa_rows_index_tail"},  # D40 C's program 6 is proven at TP2 only
        2: set(handles),
        1: set(handles) - {"qsa_rows_post_attention", "qsa_widen_partial", "qsa_score_merge", "qsa_rows_index_tail"},
    }[TP_SIZE]
    assert {name for name, handle in handles.items() if handle is not None} == expected
    assert qsa.merged_projections == (TP_SIZE == 4 and qsa.weights.projections is not None)
    assert ("forward_decode_generic" in vars(qsa)) is True  # the fused partial, bound at every TP now
    if TP_SIZE != 1:
        return
    # an explicit request for a program not admitted here raises (the registry's refusal), whatever the defaults
    monkeypatch.setenv("QWEN38_FUSED", "qsa_rows_post_attention")
    with pytest.raises(ValueError, match="not admitted"):
        _Layer(8)
    monkeypatch.delenv("QWEN38_FUSED")
    # the verify rows' KV stage packs one K/V head (TP4 / TP2)
    refusing = [fused.qsa_rows.main_tail_rows]
    refusing += [fused.qsa_block.score_merge, fused.qsa_rows.score_blocks_rows, fused.qsa_rows.post_attention_rows]
    for program in refusing:
        with pytest.raises(ValueError, match="has no form at QWEN38_TP"):
            _call_with_nones(program)
    # program 5 is not admitted at TP1: a bare qg shard of this TP's width is refused, so no head goes ungated
    width = fused.qsa_block.QG_WIDTH
    qg = SimpleNamespace(shape=(1, 1, 1, width), padded_shape=(1, 1, 32, width), layout="TILE_LAYOUT")
    attention = SimpleNamespace(shape=(1, 32, 1, 256), dtype="bf16", layout="ROW_MAJOR_LAYOUT")
    assert not fused.qsa_rows.post_attention_rows_admits(attention, qg)


def test_fused_qsa_geometry_matches_the_module() -> None:
    """fused/qsa_block's per-device geometry is ttnn/qsa.py's at this TP, and TP4's is the layout its programs were
    written with (six heads on core rows 0 / 1, the key at column 6, staging from row 2, no defines)."""

    qb = fused.qsa_block
    assert (qb.LOCAL_HEADS, qb.LOCAL_KV_HEADS, qb.GROUP_HEADS, qb.LOCAL_INDEX_HEADS, qb.DEVICES) == (
        QUERY_HEADS_PER_DEVICE,
        LOCAL_KV_HEADS,
        qsa_module.LOCAL_GROUP_QUERY_HEADS,
        INDEX_QUERY_HEADS_PER_DEVICE,
        TP_SIZE,
    )
    assert (qb.KV_WIDTH, qb.V_WIDTH, qb.QG_WIDTH, qb.OUT_WIDTH) == (
        KV_ROW_WIDTH,
        LOCAL_KV_WIDTH,
        2 * LOCAL_QUERY_WIDTH,
        LOCAL_QUERY_WIDTH,
    )
    layout = qb.MAIN_TAIL_LAYOUT
    cores = [(c.x, c.y) for c in (*layout.q_norm, *layout.q_rope, *layout.k_norm, *layout.k_rope)]
    assert len(set(cores)) == len(cores), "main_tail places two roles on one core"
    assert all(x < layout.columns and y < layout.staging_row for x, y in cores)
    if TP_SIZE == 4:
        assert [(c.x, c.y) for c in layout.q_norm] == [(h, 0) for h in range(6)]
        assert [(c.x, c.y) for c in layout.q_rope] == [(h, 1) for h in range(6)]
        assert [(c.x, c.y) for c in layout.k_norm + layout.k_rope] == [(6, 0), (6, 1)]
        assert (layout.staging_row, layout.columns) == (2, 8)
        assert qb.MAIN_TAIL_DEFINES == qb.POST_ATTENTION_DEFINES == qb.SCORE_MERGE_DEFINES == []
    else:
        assert ("QSA_LOCAL_HEADS", str(QUERY_HEADS_PER_DEVICE)) in qb.MAIN_TAIL_DEFINES


@pytest.mark.parametrize("body", ["eager", "generic"])
def test_tp_decode_from_position_zero_matches_the_oracle(fake, body: str) -> None:
    """Positions 0..8 (two four-token index blocks closed, the budget covers every token) from an empty state."""

    positions = 9
    layer = _Layer(positions)
    expected = layer.oracle()
    qsa = layer.qsa
    if body == "generic":
        state = qsa.allocate_generic_state()
        _decode_generic(layer, state, range(positions), expected)
        qsa.release_generic_state(state)
        return
    state = qsa.allocate_state()
    for position in range(positions):
        closing = position % COMPRESS_RATIO == COMPRESS_RATIO - 1
        result = qsa.forward_decode(
            hidden_sharded(layer.hidden[:, position : position + 1]),
            state,
            cos=layer.rope_row(layer.cos, position),
            sin=layer.rope_row(layer.sin, position),
            block_start_cos=layer.rope_row(layer.cos, position - 3) if closing else None,
            block_start_sin=layer.rope_row(layer.sin, position - 3) if closing else None,
            position=position,
        )
        state = result.state
        assert (state.compressed_blocks, state.raw_tail_count) == divmod(position + 1, COMPRESS_RATIO)
        _check(f"eager decode P={position}", cat_shards(result.hidden_sharded).reshape(-1), expected[position])
    qsa.release_state(state)


# (rows, start) passes of a prefill and the decode steps after its hand-off; the long plan ends past the 2048-token
# budget: from position 2052 on the top-k keeps 512 of more complete blocks. Its dense CPU oracle over 2214 tokens takes
# minutes, so it is opt-in (QWEN38_QSA_TP_LONG=1); test_qsa_tp.py runs the same plan on the device.
PLANS = {
    "chunks": ([(32, 0), (128, 32), (32, 160)], 5),
    "slab": ([(512, 0), (32, 512)], 4),
    "slabs-past-budget": ([(1024, 0), (1024, 1024), (128, 2048), (32, 2176)], 6),
}
LONG_PLANS = ("slabs-past-budget",)
# Past the budget the random index weights put the top-k boundary inside exact ties: about 1/16 of the blocks score an
# exact 0 (every head's ReLU zero), 29-32 of them at rows 2052..2200, while those rows drop only 1-38 blocks, so which
# zero-score blocks drop is a tie order neither side specifies. The plan compares at the device tests' floor
# (pcc_thresholds.json); test_qsa_tp.py's run of it on the checkpoint's weights is >= 0.9998.
PAST_BUDGET_FLOOR = 0.99


@pytest.mark.parametrize("plan", sorted(PLANS))
def test_tp_prefill_then_generic_decode_matches_the_oracle(fake, plan: str) -> None:
    if plan in LONG_PLANS and os.environ.get("QWEN38_QSA_TP_LONG") != "1":
        pytest.skip("the past-budget plan's CPU oracle takes minutes: set QWEN38_QSA_TP_LONG=1")
    passes, decode_steps = PLANS[plan]
    floor = PAST_BUDGET_FLOOR if plan in LONG_PLANS else PCC_FLOOR
    prefilled = sum(rows for rows, _ in passes)
    layer = _Layer(prefilled + decode_steps)
    expected = layer.oracle()
    qsa = layer.qsa
    state = qsa.allocate_generic_state()
    chunk_states, constants = {}, {}
    for rows, start in passes:
        if rows not in constants:
            constants[rows] = Qwen38TTNNQSAChunkConstants.build(layer.mesh, layer.contract, BLOCKS, rows=rows)
            chunk_states[rows] = qsa.allocate_chunk_state(rows)
        chunk = derive_qsa_chunk_inputs(u32_scalar(start), layer.position_constants, constants[rows])
        block_rows = constants[rows].block_tiles * 32
        block_positions = [min(start + 4 * i, start + rows - 4) for i in range(block_rows)]
        output = qsa.forward_chunk_generic(
            hidden_sharded(layer.hidden[:, start : start + rows]),
            state,
            chunk_states[rows],
            cos=layer.rope_rows(layer.cos, range(start, start + rows)),
            sin=layer.rope_rows(layer.sin, range(start, start + rows)),
            block_start_cos=layer.rope_rows(layer.cos, block_positions),
            block_start_sin=layer.rope_rows(layer.sin, block_positions),
            chunk=chunk,
            constants=constants[rows],
        )
        chunk.deallocate()
        got = cat_shards(output).reshape(rows, HIDDEN_SIZE)
        _check(f"{plan} {rows}-row pass at P={start}", got, expected[start : start + rows], floor)
        if rows >= 128:  # the rows the selection drops past the budget, by themselves
            tail = slice(max(0, 2052 - start), rows)
            if tail.start < rows:
                past = expected[start : start + rows][tail]
                _check(f"{plan} rows past the budget at P={start}", got[tail], past, floor)
    qsa.handoff_chunk_state(
        state,
        chunk_states[32],
        ring_select=replicated(chunk_handoff_ring_select_rows(prefilled), BF16),
        open_block=prefilled % 32 != 0,
    )
    _decode_generic(layer, state, range(prefilled, prefilled + decode_steps), expected, floor)
    # the packed cache rows are [V_0 .. | K_0 ..] of the device's K/V heads: V straight from the oracle's projection
    assert state.packed_kv_cache.layout == ROW_MAJOR
    values = torch.nn.functional.linear(layer.hidden[0], layer.oracle_weights.v)  # [L, 512] = [V_0 | V_1]
    for device, cache in enumerate(state.packed_kv_cache.torch_shards()):
        heads = layer.oracle_weights.device_shard(device).kv_head_indices
        want = torch.cat([values[:, 256 * head : 256 * (head + 1)] for head in heads], dim=-1)
        got = cache[0, 0, : prefilled + decode_steps, :LOCAL_KV_WIDTH]
        assert _pcc(got, want) > 0.9999, f"device {device} V cache"
    for rows, chunk_state in chunk_states.items():
        qsa.release_chunk_state(chunk_state)
    qsa.release_generic_state(state)


def test_tp_slab_score_width_is_bitwise_the_allocated_row(fake) -> None:
    """W24: a slab's selection on the first ``score_blocks`` columns (SLAB_SCORE_BOUND: narrowed scores, masks and
    top-k, the indexer bounded by its score block's top-k bound) gives the allocated row's outputs and caches bitwise."""

    passes, width = [(512, 0), (512, 512)], BLOCKS // 2
    assert all(qsa_module.topk_bound_value(start + rows - 1, BLOCKS) <= width for rows, start in passes)
    runs = []
    for score_blocks in (None, width):
        layer = _Layer(sum(rows for rows, _ in passes))
        qsa = layer.qsa
        state = qsa.allocate_generic_state()
        constants = Qwen38TTNNQSAChunkConstants.build(layer.mesh, layer.contract, BLOCKS, rows=512)
        chunk_state = qsa.allocate_chunk_state(512)
        outputs = []
        for rows, start in passes:
            chunk = derive_qsa_chunk_inputs(
                u32_scalar(start), layer.position_constants, constants, score_blocks=score_blocks
            )
            assert chunk.score_blocks == score_blocks
            block_positions = [min(start + 4 * i, start + rows - 4) for i in range(constants.block_tiles * 32)]
            output = qsa.forward_chunk_generic(
                hidden_sharded(layer.hidden[:, start : start + rows]),
                state,
                chunk_state,
                cos=layer.rope_rows(layer.cos, range(start, start + rows)),
                sin=layer.rope_rows(layer.sin, range(start, start + rows)),
                block_start_cos=layer.rope_rows(layer.cos, block_positions),
                block_start_sin=layer.rope_rows(layer.sin, block_positions),
                chunk=chunk,
                constants=constants,
            )
            chunk.deallocate()
            outputs.append(cat_shards(output))
        caches = [shard.clone() for shard in state.compressed_index_cache.torch_shards()]
        caches += [shard.clone() for shard in state.packed_kv_cache.torch_shards()]
        runs.append((outputs, caches))
        qsa.release_chunk_state(chunk_state)
        qsa.release_generic_state(state)
    (full, full_caches), (narrow, narrow_caches) = runs
    for index, (want, got) in enumerate(zip(full, narrow)):
        assert torch.equal(want, got), f"slab pass {index}: the narrowed selection changed the output"
    assert all(torch.equal(want, got) for want, got in zip(full_caches, narrow_caches))


def test_tp_slab_linears_over_row_blocks_are_the_one_call(fake) -> None:
    """A slab linear whose per-core output block outgrows L1 runs over row blocks: the same rows, bitwise. On the fake's
    11 x 10 grid the 1024-row query-gate projection splits at TP1 (39-tile columns) and stays one call at TP2/TP4."""

    qsa = _Layer(8).qsa
    rows, width = 1024, 2 * LOCAL_QUERY_WIDTH
    blocks = qsa._slab_block_rows(rows, HIDDEN_SIZE, width, exact=False)
    assert blocks == {1: 512, 2: 1024, 4: 1024}[TP_SIZE]
    assert qsa._slab_block_rows(rows, LOCAL_QUERY_WIDTH, HIDDEN_SIZE, exact=False) == rows  # the out projection
    hidden = replicated(torch.randn(1, 1, rows, HIDDEN_SIZE, generator=torch.Generator().manual_seed(5)), BF16)
    got = qsa._linear_rows(hidden, qsa.weights.qg, None, None, exact=False)
    want = _linear_fp64(hidden, qsa.weights.qg)
    blocked = qsa._linear_row_blocks(hidden, qsa.weights.qg, 256, exact=False)
    for tensor in (got, blocked):
        assert all(torch.equal(a, b) for a, b in zip(tensor.torch_shards(), want.torch_shards()))


@pytest.mark.parametrize("chunks, rows", [(8, 1), (8, 32), (8, 128), (2, 5), (256, 32)])
def test_score_merge_row_items_cover_every_chunk_row_once(chunks: int, rows: int) -> None:
    """TP2's merge work (``score_merge_row_items``): every (chunk, row) of the gathered pages on exactly one core, no
    more cores than the grid, each core's rows contiguous."""

    grid = SimpleNamespace(x=11, y=10)
    items = fused.qsa_block.score_merge_row_items(chunks, rows, grid)
    assert 1 <= len(items) <= grid.x * grid.y
    covered = [(c, r) for first, count, row_first, row_count in items for c in range(first, first + count)
               for r in range(row_first, row_first + row_count)]
    assert sorted(covered) == [(c, r) for c in range(chunks) for r in range(rows)]
    if chunks * rows <= grid.x * grid.y:
        assert len(items) == chunks * rows  # one (chunk, row) per core when they fit
