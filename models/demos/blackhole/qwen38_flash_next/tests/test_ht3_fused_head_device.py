# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""HT3: ``fused/lm_head_topk`` (the LM head's chunk linears and greedy_tail's scans as one program) on the device.

Random LM-head chunks in the served layout (DRAM width-sharded, the chunk linears' multi-core pipeline programs), bf8
(HiFi2) and bf4 (LoFi), 1..4 rows:

- the logits form (MODE_TILES): every tile bitwise the chunk linears' outputs;
- the greedy form (pairs + merge.cpp under GT_ID_TIES): values, indices and packed rows bitwise greedy_tail's scan of
  the chunk linears' outputs (``LogitChunks``), and the ids the host's first maximum;
- the candidate form (lists + rows_merge.cpp under GT_ID_TIES): the candidate rows bitwise ``candidate_rows`` of the
  chunk outputs and the host's top 32 by (value desc, id asc).

Planted ties: three 16-column blocks with the same weights (one block of bf8 / bf4 shares its exponents, so a copied
block is bitwise its source) in different chunks and banks, scaled to the top of the row: each of its 16 values ties
three ways across items whose id order is not their item order, and the 32nd place cuts a tie group (32 = 10 x 3 + 2).
Row 1 is row 0 negated, row 3 is zero (every logit ties at +0.0: ids 0..31, the greedy id 0).

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_ht3_fused_head_device.py
    (the simulator runs two chunks: TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1)
"""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import LM_HEAD_CHUNK_COLUMNS
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lm_head_topk as lt

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

SIM = bool(os.environ.get("TT_METAL_SIMULATOR"))
K = greedy_tail.CANDIDATES
HIDDEN = 2560
START = 124160  # a second shard's first global id
WIDTHS = (8192, 7040) if SIM else LM_HEAD_CHUNK_COLUMNS


def _upload(mesh, host, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _first(tensor) -> torch.Tensor:
    shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]
    for shard in shards[1:]:
        assert torch.equal(
            shard.view(torch.int16 if shard.dtype == torch.bfloat16 else torch.int32),
            shards[0].view(torch.int16 if shard.dtype == torch.bfloat16 else torch.int32),
        ), "replicas"
    return shards[0]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def _weights(seed: int) -> torch.Tensor:
    """bf16 [2560, sum widths] with the planted tie blocks (16 aligned columns copied twice, scaled to the top)."""

    g = torch.Generator().manual_seed(seed)
    host = (torch.randn((HIDDEN, sum(WIDTHS)), generator=g) * 0.02).to(torch.bfloat16)
    offsets = [sum(WIDTHS[:c]) for c in range(len(WIDTHS))]
    last = len(WIDTHS) - 1
    # source: the last chunk's first bank; copies: chunk 0's last bank, and a middle chunk's / the first chunk's
    # second bank (ids below and above the source, items in another order)
    src = offsets[last] + 64
    copies = [offsets[0] + WIDTHS[0] - 256, offsets[min(1, last)] + 1024]
    host[:, src : src + 16] = (torch.randn((HIDDEN, 16), generator=g) * 0.2).to(torch.bfloat16)
    for c in copies:
        host[:, c : c + 16] = host[:, src : src + 16]
    return host


def _hidden(rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, HIDDEN), generator=g)
    if rows > 1:
        x[1] = -x[0]
    if rows > 3:
        x[3] = 0.0
    return x.to(torch.bfloat16).reshape(1, 1, rows, HIDDEN)


def _host_reference(logits: torch.Tensor, rows: int):
    """per row: the first maximum's id, and the top K [values | ids + START] by (value desc, id asc), -0.0 as +0.0"""

    ids, lists = [], torch.zeros((rows, 2 * K), dtype=torch.float32)
    for r in range(rows):
        v = logits[0, 0, r].float()
        v = torch.where(v == 0, torch.zeros_like(v), v)
        order = torch.sort(-v, stable=True).indices
        ids.append(int(order[0]))
        lists[r, :K] = v[order[:K]]
        lists[r, K:] = (order[:K] + START).float()
    return ids, lists


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("dtype", ["bf8", "bf4"])
def test_fused_head(mesh_device, dtype: str) -> None:
    mesh = mesh_device
    wdtype = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[dtype]
    fidelity = getattr(ttnn.MathFidelity, dm.dense_math_fidelity_name(wdtype))
    compute = ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    host_w = _weights(seed=17)
    weights, configs, offset = [], [], 0
    for width in WIDTHS:
        memory_config = dm.dram_sharded_weight_memory_config(mesh, HIDDEN, width)
        chunk = host_w[:, offset : offset + width].reshape(1, 1, HIDDEN, width)
        weights.append(_upload(mesh, chunk, wdtype, memory_config))
        configs.append(dm.dram_sharded_matmul_configs(mesh, HIDDEN, width, num_cores=HIDDEN // 64))
        offset += width
    del host_w
    act_config = configs[0][0]
    programs = [c[1] for c in configs]
    geometry = lt.head_geometry(weights, programs)
    head = SimpleNamespace(
        weights=SimpleNamespace(lm_head_chunks=tuple(weights)),
        fused_head_geometry=geometry,
        fused_head_fidelity=fidelity,
    )
    vocab_start = _upload(mesh, torch.full((1, 1, 1, 1), float(START)), ttnn.float32)
    failures = []
    for rows in (1, 2, 3, 4):
        hidden = _upload(mesh, _hidden(rows, seed=rows), ttnn.bfloat16)
        hidden_ws = ttnn.to_memory_config(hidden, act_config)
        ttnn.deallocate(hidden)
        # the reference: the chunk linears' DRAM outputs (the served logit_chunks) and greedy_tail's scans of them
        chunks = []
        for weight, program in zip(weights, programs):
            out = ttnn.linear(
                hidden_ws,
                weight,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=program,
                compute_kernel_config=compute,
            )
            chunks.append(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG))
            ttnn.deallocate(out)
        # the scans read the concat (bitwise the chunks' segmented reads; a segmented rows_scan program here can
        # meet generic_op's cache with another row count's per-core segment counts)
        reference = ttnn.concat(chunks, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        logits = _first(reference)
        want_ids, want_lists = _host_reference(logits, rows)
        ref_greedy = greedy_tail.greedy_candidates(reference, packed_lanes=greedy_tail.PACKED_LANES_ROWS)
        ref_rows = greedy_tail.candidate_rows(reference, vocab_start=vocab_start)

        # the logits form
        tiles = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, sum(WIDTHS)]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        lt.run(hidden_ws, weights, tiles, geometry, fidelity, mesh, mode=lt.MODE_TILES, rows=rows)
        if not torch.equal(_bits(_first(tiles)), _bits(logits)):
            failures.append(f"{dtype} rows {rows}: logits differ")

        # the greedy form (pairs only) and the candidate form (lists, then pairs from the same run)
        for prefer_lists in (False, True):
            form = lt.FusedHeadLogits(head, hidden_ws, rows, sum(WIDTHS))
            form.prefer_lists = prefer_lists
            got_greedy = greedy_tail.greedy_candidates(form, packed_lanes=greedy_tail.PACKED_LANES_ROWS)
            for name, got, want in zip(("values", "indices", "packed"), got_greedy, ref_greedy):
                if not torch.equal(_bits(_first(got)), _bits(_first(want))):
                    failures.append(f"{dtype} rows {rows} lists={prefer_lists}: greedy {name} differ")
            got_ids = _first(got_greedy[1]).reshape(-1).tolist()[:rows]
            if [int(v) for v in got_ids] != want_ids:
                failures.append(f"{dtype} rows {rows}: greedy ids {got_ids} != host {want_ids}")
            got_rows = greedy_tail.candidate_rows(form, vocab_start=vocab_start)
            got = _first(got_rows).reshape(rows, 2 * K)
            if not torch.equal(_bits(got), _bits(_first(ref_rows).reshape(rows, 2 * K))):
                failures.append(f"{dtype} rows {rows} lists={prefer_lists}: candidate rows differ from candidate_rows")
            if not torch.equal(_bits(got), _bits(want_lists)):
                failures.append(f"{dtype} rows {rows} lists={prefer_lists}: candidate rows differ from the host")
            for t in (*got_greedy, got_rows):
                ttnn.deallocate(t)
            form.hidden_ws = None  # the test keeps the activation
            form.release()
        for t in (*ref_greedy, ref_rows, tiles, reference, *chunks):
            ttnn.deallocate(t)
        ttnn.deallocate(hidden_ws)
    assert not failures, failures
