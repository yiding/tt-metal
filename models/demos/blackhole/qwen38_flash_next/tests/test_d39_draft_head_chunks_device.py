# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D39 on the device: the drafter-only bf4 LM head (LoFi) in the sampled-draft twins' scope, on the D37 forms.

The twins' tail and draft read the drafter head through ``mtp_v2.drafter_lm_head`` inside ``sampled_draft_head`` and,
with D37 item 3a, keep its logits as the column chunks the greedy_tail scans read. Here, on the checkpoint's LM head
converted to bf4, per row count (1: a draft row or the tail's row a; 2: the batch's rows a_u and draft rows; 5 / 10:
the B=1 / B=2 alignment rows):

- the scope selects the copy (``drafter_logits(drafter_lm_head(model), ...)`` is the bf4 head's), and outside it the
  verify head;
- every scan output over the bf4 head's chunks (the one-row scan with its candidate row; the candidate rows) is
  bitwise the same scan over its concat;
- the bf4 head's top-1 agreement with the verify head (informative: the sampled drafts' law moves, the verdict
  does not).

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 QWEN38_CHECKPOINT=... TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so \\
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest .../tests/test_d39_draft_head_chunks_device.py -s
"""

import dataclasses
import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_greedy_tail_tp_device import _model_io
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    FUSED_HEAD_MAX_ROWS,
    Qwen38IOCache,
    Qwen38TTNNLMHead,
    Qwen38TTNNModelIOWeights,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.lm_head_topk import FusedHeadLogits

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or not os.environ.get("QWEN38_CHECKPOINT"),
    reason="requires a held mesh and QWEN38_CHECKPOINT",
)


def _cache_identity(harness):
    """The model-I/O cache identity of the checkpoint and this runtime (the LM-head chunk caches' key)."""

    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.checkpoint import CHECKPOINT_FILE_MANIFEST_SHA256
    from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256
    from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import sha256_of
    from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
        PINNED_CHECKPOINT_REVISION,
        PINNED_TENSOR_MANIFEST_SHA256,
        Qwen38IOCacheIdentity,
    )

    return Qwen38IOCacheIdentity(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=PINNED_TENSOR_MANIFEST_SHA256,
        tt_metal_revision=harness.tt_metal_sha,
        ttnn_runtime_sha256=sha256_of(Path(ttnn._ttnn.__file__)),
        mesh_shape=MESH_SHAPE,
        physical_ids=harness.contract.physical_ids,
    )


def _first(tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


def _bits(tensor) -> torch.Tensor:
    host = _first(tensor)
    if host.dtype == torch.bfloat16:
        return host.view(torch.int16).to(torch.int32)
    if host.dtype == torch.float32:
        return host.view(torch.int32)
    return host.to(torch.int64)


def _equal(left, right, label):
    a, b = _bits(left), _bits(right)
    assert a.shape == b.shape and torch.equal(a, b), f"{label}: {torch.nonzero(a != b)[:8].tolist()}"


def _host_logits(tensor) -> torch.Tensor:
    host = torch.cat([ttnn.to_torch(shard).float() for shard in ttnn.get_device_tensors(tensor)], dim=3)
    return host.reshape(host.shape[2], -1)


def _release(*items):
    for item in items:
        if getattr(item, "fused_head_form", False):  # HT3: lm_head_topk's form (its outputs and its input copy)
            item.release()
        elif isinstance(item, greedy_tail.LogitChunks):
            for tensor in item.tensors:
                ttnn.deallocate(tensor)
        elif item is not None:
            ttnn.deallocate(item)


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_sampled_draft_head_reads_the_bf4_chunks(tp_harness, tmp_path):
    harness = tp_harness
    mesh = harness.mesh_device
    model_io = _model_io(harness, tmp_path)
    verify_head = model_io.lm_head
    root = tmp_path if harness.caches is None else harness.caches / harness.cache_label / "model-io"
    cache = Qwen38IOCache(root, _cache_identity(harness), harness.contract)
    chunks = Qwen38TTNNModelIOWeights.load_lm_head_chunks(
        harness.checkpoint, harness.placement, mesh, cache, ttnn.bfloat4_b
    )
    draft_head = Qwen38TTNNLMHead(
        mesh,
        harness.contract,
        dataclasses.replace(verify_head.weights, lm_head_chunks=chunks, lm_head_dtype=ttnn.bfloat4_b),
        collective_topology=harness.topology,
        decode_dram_workers_per_bank=verify_head.decode_dram_workers_per_bank,
    )
    assert draft_head.math_fidelity == "LoFi"
    model_io.draft_lm_head = draft_head
    model = SimpleNamespace(model_io=model_io)
    vocab_start = ttnn.from_torch(
        torch.full((1, 1, 1, 1), 124160.0),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )
    generator = torch.Generator().manual_seed(3900)
    try:
        for rows in (1, 2, 5, 10):
            host = torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
            hidden = harness.upload_sharded(host)
            assert mtp_v2.drafter_lm_head(model) is verify_head
            with mtp_v2.sampled_draft_head(model):
                head = mtp_v2.drafter_lm_head(model)
                assert head is draft_head
                whole = mtp_v2.drafter_logits(head, hidden, chunks=False).tensor
                parts = mtp_v2.drafter_logits(head, hidden, chunks=True).tensor
            # HT3: with lm_head_topk on, 1..4 rows take the fused head (no logits: the scans' forms only)
            fused = getattr(draft_head, "fused_head_geometry", None) is not None and rows <= FUSED_HEAD_MAX_ROWS
            assert isinstance(parts, FusedHeadLogits if fused else greedy_tail.LogitChunks), (rows, type(parts))
            reference = verify_head(hidden).tensor
            if rows == 1:
                # (the fused head's greedy form carries no candidate row; its candidate rows are checked below)
                kwargs = dict(packed_lanes=greedy_tail.PACKED_LANES_ROWS)
                if not fused:
                    kwargs.update(candidates=greedy_tail.CANDIDATES, vocab_start=vocab_start)
                want = greedy_tail.greedy_candidates(whole, **kwargs)
                got = greedy_tail.greedy_candidates(parts, **kwargs)
                for name, a, b in zip(("values", "indices", "packed", "row"), got, want):
                    _equal(a, b, f"bf4 one-row {name}")
                _release(*want, *got)
            want = greedy_tail.candidate_rows(whole, vocab_start=vocab_start)
            got = greedy_tail.candidate_rows(parts, vocab_start=vocab_start)
            _equal(got, want, f"bf4 candidate rows {rows}")
            _release(want, got)
            agree = float((_host_logits(whole).argmax(dim=1) == _host_logits(reference).argmax(dim=1)).float().mean())
            print(f"D39 bf4 drafter head, {rows} rows: chunk scans equal the concat's; top-1 vs verify head {agree:.2f}")
            _release(whole, parts, reference, hidden)
    finally:
        _release(vocab_start)
        for chunk in chunks:
            ttnn.deallocate(chunk)
