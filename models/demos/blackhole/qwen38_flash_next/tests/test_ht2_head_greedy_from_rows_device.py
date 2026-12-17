# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""HT2 on the device: the split verify head's greedy ids from its candidate rows (``greedy_tail.rows_greedy``).

1. ``rows_greedy`` on host-built canonical candidate rows (D37 item 2's planted cases: ties inside and across shards,
   signed zeros, tiny values where the owner tie-break rounds) at 1..32 rows: lane r is
   ``sampler_tail.greedy_from_row_reference``'s id (the greedy chain's, by D37's host proof), lanes past the rows the
   sentinel.
2. The split head on the checkpoint's LM head (bf8, and its bf4 drafter copy) at 2, 5, 10 and 20 rows:
   ``mtp_v2.split_head_rows`` against main's head (``_resolve_rows`` with the logits retained, then
   ``split_candidate_rows`` on them): the lanes row, the candidate rows (returned and landed in ``into``) and the
   retained logits (chunks side by side vs the concat) bitwise.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so \\
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest .../tests/test_ht2_head_greedy_from_rows_device.py -k planted
    (the checkpoint test needs QWEN38_CHECKPOINT; under tt-hw on the p150s.)
"""

import dataclasses
import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    download_replica,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_d37_greedy_from_row_no_device import (
    SHARDS,
    _candidate_row,
    _cases,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

TOKEN_LANES = 32


def _bits(host: torch.Tensor) -> torch.Tensor:
    if host.dtype == torch.bfloat16:
        return host.view(torch.int16).to(torch.int32)
    if host.dtype == torch.float32:
        return host.view(torch.int32)
    return host.to(torch.int64)


def _first(tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


def _equal_hosts(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    x, y = _bits(a), _bits(b)
    assert x.shape == y.shape and torch.equal(x, y), f"{label}: {tuple(x.shape)} vs {tuple(y.shape)} at {torch.nonzero(x != y)[:8].tolist()}"


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_rows_greedy_planted(mesh_device):
    width = 64
    cases = _cases(width)
    rows_host = torch.stack([_candidate_row(case, width) for case in cases])
    expected = st.greedy_from_row_reference(rows_host)
    tie_break = upload(
        mesh_device,
        (torch.arange(SHARDS, dtype=torch.float32) * 2.0**-16).reshape(1, 1, 1, SHARDS),
        ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    sentinel = torch.tensor(float(ZERO_EMBEDDING_TOKEN), dtype=torch.float32)
    checked = 0
    try:
        for rows in (1, 2, 5, 10, 20, 31, 32):
            for first in range(0, len(cases), rows):
                block = rows_host[first : first + rows]
                n = block.shape[0]
                tensor = upload(mesh_device, block.reshape(1, 1, n, -1), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
                lanes = greedy_tail.rows_greedy(tensor, tie_break, sentinel=ZERO_EMBEDDING_TOKEN)
                got = download_replica(lanes).reshape(-1).to(torch.float32)
                want = torch.cat([expected[first : first + n], sentinel.repeat(TOKEN_LANES - n)])
                _equal_hosts(got, want, f"rows_greedy rows {rows} block {first}")
                checked += n
                ttnn.deallocate(lanes)
                ttnn.deallocate(tensor)
    finally:
        ttnn.deallocate(tie_break)
    print(f"HT2 rows_greedy: {checked} planted rows equal the reference at TP {SHARDS}")


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_split_head_rows_match_main(tp_harness, tmp_path):
    if not os.environ.get("QWEN38_CHECKPOINT"):
        pytest.skip("requires QWEN38_CHECKPOINT")
    from models.demos.blackhole.qwen38_flash_next.tests.test_d39_draft_head_chunks_device import _cache_identity
    from models.demos.blackhole.qwen38_flash_next.tests.test_greedy_tail_tp_device import _model_io
    from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
        Qwen38IOCache,
        Qwen38TTNNLMHead,
        Qwen38TTNNModelIOWeights,
        Qwen38TTNNSamplingCandidateConstants,
    )

    harness = tp_harness
    mesh = harness.mesh_device
    model_io = _model_io(harness, tmp_path)
    verify_head = model_io.lm_head
    root = tmp_path if harness.caches is None else harness.caches / harness.cache_label / "model-io"
    cache = Qwen38IOCache(root, _cache_identity(harness), harness.contract)
    bf4_chunks = Qwen38TTNNModelIOWeights.load_lm_head_chunks(
        harness.checkpoint, harness.placement, mesh, cache, ttnn.bfloat4_b
    )
    bf4_head = Qwen38TTNNLMHead(
        mesh,
        harness.contract,
        dataclasses.replace(verify_head.weights, lm_head_chunks=bf4_chunks, lm_head_dtype=ttnn.bfloat4_b),
        collective_topology=harness.topology,
        decode_dram_workers_per_bank=verify_head.decode_dram_workers_per_bank,
    )
    constants = Qwen38TTNNSamplingCandidateConstants.build(mesh, harness.contract)
    generator = torch.Generator().manual_seed(4211)
    owned = []
    try:
        for label, head in (("bf8", verify_head), ("bf4", bf4_head)):
            model = SimpleNamespace(model_io=SimpleNamespace(lm_head=head))
            for rows in (2, 5, 10, 20):  # the verify rows (k + 1 >= 2; B*R in the batch head)
                width = mtp_v2.CANDIDATE_LANES_PER_ROW
                into_main = upload(mesh, torch.zeros(1, 1, rows, width), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
                into_new = upload(mesh, torch.zeros(1, 1, rows, width), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
                sentinel_tail = upload(
                    mesh,
                    torch.full((1, 1, 1, TOKEN_LANES - rows), float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                owned += [into_main, into_new, sentinel_tail]
                main_split = SimpleNamespace(
                    fused_candidates=True, candidates_constants=constants, head_greedy_from_rows=False
                )
                new_split = SimpleNamespace(
                    fused_candidates=True, candidates_constants=constants, head_greedy_from_rows=True
                )
                # the final mixer's 32-row tile (both heads slice the real rows off it); a planted repeat: two rows
                # with the same hidden (equal logits rows)
                host = torch.randn((1, 1, mtp_v2.CHUNK_ROWS, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
                host[0, 0, 1] = host[0, 0, 0]
                hidden = harness.upload_sharded(host)
                # main's split head: the rows greedy chain with the logits retained, then the candidate rows (the
                # verify head's call: model_io.lm_head, no explicit lm_head; an explicit one is the drafter's, which
                # HT3's lm_head_topk serves without logits)
                retained = []
                main_lanes = mtp_v2._resolve_rows(model, hidden, rows=rows, sentinel_tail=sentinel_tail, retain=retained)
                (main_logits,) = retained
                main_rows = mtp_v2.split_candidate_rows(head, main_logits, main_split, into=into_main)
                # HT2
                lanes, logits, candidates = mtp_v2.split_head_rows(
                    model, hidden, rows=rows, split=new_split, into=into_new
                )
                tag = f"{label} rows {rows}"
                _equal_hosts(_first(lanes), _first(main_lanes), f"{tag} lanes")
                _equal_hosts(download_replica(lanes), download_replica(main_lanes), f"{tag} lanes (replicas)")
                _equal_hosts(_first(candidates), _first(main_rows), f"{tag} candidate rows")
                _equal_hosts(_first(into_new), _first(into_main), f"{tag} candidate rows landed")
                for device, (whole, pieces) in enumerate(
                    zip(
                        ttnn.get_device_tensors(main_logits.tensor),
                        zip(*[ttnn.get_device_tensors(t) for t in mtp_v2.logit_buffers(logits)]),
                    )
                ):
                    joined = torch.cat([ttnn.to_torch(p) for p in pieces], dim=3)
                    _equal_hosts(joined, ttnn.to_torch(whole), f"{tag} logits device {device}")
                ids = download_replica(lanes).reshape(-1)[:rows].to(torch.int64).tolist()
                print(f"HT2 split head {tag}: lanes, candidate rows and logits equal main's; ids {ids}")
                for tensor in (main_lanes, lanes, hidden):
                    ttnn.deallocate(tensor)
                for tensor in (main_rows, candidates):
                    if not mtp_v2.same_buffer(tensor, into_main) and not mtp_v2.same_buffer(tensor, into_new):
                        ttnn.deallocate(tensor)
                mtp_v2.release_logits(main_logits)
                mtp_v2.release_logits(logits)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        for tensor in vars(constants).values():
            if hasattr(tensor, "buffer_address"):
                ttnn.deallocate(tensor)
        for chunk in bf4_chunks:
            ttnn.deallocate(chunk)
