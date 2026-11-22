# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The prefix cache's state blocks on the 1 x QWEN38_TP mesh (M4 W17b, ``tools/qwen38_vllm_prefix.py``): a restore
point saved into vLLM blocks of the paged pools, the live tensors scrambled, then restored -- every restored tensor is
bit-identical to the one saved (the fp32 recurrent states, the conv ring rows, the PLE rows, the QSA staging tiles and
raw-key rings), and the other blocks of the pools are untouched.  A header that does not hold the asked state refuses
the restore and leaves the live state alone; a poisoned block refuses too.

The tensors have the chain's per-device shapes, layouts and dtypes (a reduced layer count: three groups of two GDN
layers on two attention slots).  Data movement only, so the file runs on the simulator
(``TT_METAL_SIMULATOR=libttsim_bh.so`` / ``_x2`` at ``QWEN38_TP=1`` / 2) or on a held mesh."""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_shards,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_prefix as prefix
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn, ple
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import KV_ROW_WIDTH

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

MESH_PARAMS = (
    DEVICE_PARAMS
    if TP_SIZE > 1
    else {
        k: v for k, v in DEVICE_PARAMS.items() if k not in ("fabric_config", "reliability_mode", "fabric_tensix_config")
    }
)
BS = 2048
BLOCKS = 5  # the null block 0, the three saved blocks, one spare
GROUPS = ((0, 1), (2, 4), (5, 6))  # GDN layer indices per group (slots 0 and 1)
QSA_KEYS = ("layer 3", "mtp")


def _random(shape, dtype, seed):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(shape, generator=generator)
    return values.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)


class _Live:
    """The live tensors with random contents (global shape, shard dim as the chain's), rewritten by :meth:`scramble`."""

    def __init__(self, mesh, seed: int) -> None:
        self.mesh = mesh
        self.specs = {}  # label -> (global shape, dtype, shard dim)
        self.live = {}
        self.gdn = {}
        for layer in sum(GROUPS, ()):
            recurrent = self._make(f"gdn {layer} recurrent", (1, gdn.VALUE_HEADS, gdn.HEAD_DIM, gdn.HEAD_DIM),
                                   ttnn.float32, 1, seed + layer)
            conv = tuple(
                self._make(f"gdn {layer} conv[{k}]", (1, 1, 1, gdn.QKV_WIDTH), ttnn.bfloat16, 3, seed + 100 * layer + k)
                for k in range(4)
            )
            self.gdn[layer] = SimpleNamespace(recurrent=recurrent, conv=conv)
        self.ple = SimpleNamespace(
            conv=tuple(
                self._make(f"ple conv[{k}]", (1, 1, ple.RESIDUAL_BRANCHES, ple.HIDDEN_SIZE), ttnn.bfloat16, 3,
                           seed + 7000 + k)
                for k in range(ple.CONV_STATE_LENGTH)
            ),
            token_context=None,
        )
        self.qsa = tuple(
            (
                key,
                SimpleNamespace(
                    kv_staging=self._make(f"{key} staging", (1, 1, 32, KV_ROW_WIDTH * TP_SIZE), ttnn.bfloat16, 3,
                                          seed + 8000 + i),
                    raw_key_ring=self._make(f"{key} ring", (1, 1, 32, 128), ttnn.bfloat16, None, seed + 9000 + i),
                ),
            )
            for i, key in enumerate(QSA_KEYS)
        )

    def _make(self, label, shape, dtype, shard_dim, seed):
        self.specs[label] = (shape, dtype, shard_dim)
        tensor = upload(self.mesh, _random(shape, dtype, seed), dtype, shard_dim=shard_dim)
        self.live[label] = tensor
        return tensor

    def scramble(self, seed: int) -> None:
        for index, (label, (shape, dtype, shard_dim)) in enumerate(self.specs.items()):
            source = upload(self.mesh, _random(shape, dtype, seed + index), dtype, shard_dim=shard_dim)
            ttnn.copy(source, self.live[label])
            ttnn.deallocate(source)

    def download(self):
        return {label: download_shards(tensor) for label, tensor in self.live.items()}


def _store(mesh, live: _Live) -> prefix.Qwen38PrefixStore:
    pools = []
    for slot in range(2):
        kv = upload(mesh, _random((1, 1, BLOCKS * BS, KV_ROW_WIDTH), ttnn.bfloat16, 50 + slot), ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT)
        index = upload(mesh, torch.zeros((BLOCKS, 1, BS // 4, 128), dtype=torch.bfloat16), ttnn.bfloat16)
        pools.append(SimpleNamespace(kv=kv, index=index))
    row_bytes = qsa_pages.kv_row_bytes(pools[0].kv)
    first = live.gdn[GROUPS[0][0]]
    conv_scratch = ttnn.clone(first.conv[0], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ple_rows = len(live.ple.conv) * ple.RESIDUAL_BRANCHES
    ple_scratch = upload(mesh, torch.zeros((1, 1, ple_rows, ple.HIDDEN_SIZE), dtype=torch.bfloat16), ttnn.bfloat16,
                         shard_dim=3)
    header = upload(mesh, torch.zeros((len(GROUPS), 1, 1, row_bytes // 4), dtype=torch.int64), ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT)

    def rows_of(tensor):
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows

        return -(-state_rows.page_bytes_of(tensor) * state_rows.page_count(tensor) // row_bytes)

    extras = [prefix._Piece("ple", ple_scratch, rows_of(ple_scratch))]
    for key, state in live.qsa:
        extras.append(prefix._Piece(f"{key} staging", state.kv_staging, rows_of(state.kv_staging)))
        extras.append(prefix._Piece(f"{key} ring", state.raw_key_ring, rows_of(state.raw_key_ring)))
    store = prefix.Qwen38PrefixStore(
        chain=SimpleNamespace(mesh=mesh),
        paged=SimpleNamespace(paging=SimpleNamespace(page_size=BS, num_pages=BLOCKS)),
        slot_pools=tuple(pools),
        gdn=live.gdn,
        qsa=live.qsa,
        ple=live.ple,
        conv_scratch=conv_scratch,
        ple_scratch=ple_scratch,
        header=header,
        row_bytes=row_bytes,
        group_count=len(GROUPS),
        recurrent_rows=rows_of(first.recurrent),
        conv_rows=rows_of(conv_scratch),
        extra_pieces=tuple(extras),
        slot_of={layer: slot for group in GROUPS for slot, layer in enumerate(group)},
    )
    store.set_position = lambda position: None  # the chain's position scalar: not part of this mesh test
    return store


def _expect_restored(label, got, saved, scrambled):
    """Rows that hold state are restored; the conv / PLE tiles' padding rows are not state (left as they were)."""

    for device, (g, s) in enumerate(zip(got, saved)):
        assert_tensors_equal(g.view(torch.int16) if g.dtype == torch.bfloat16 else g.view(torch.int32),
                             s.view(torch.int16) if s.dtype == torch.bfloat16 else s.view(torch.int32),
                             f"{label}, device {device}")


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_state_blocks_round_trip_bit_identical(mesh_device) -> None:
    live = _Live(mesh_device, seed=1)
    store = _store(mesh_device, live)
    pools_before = [download_shards(pools.kv) for pools in store.slot_pools]
    saved = live.download()
    tokens = list(range(1000, 1000 + 2 * BS))
    blocks = (1, 2, 3)
    store.save(GROUPS, blocks, token_ids=tokens)
    # the save wrote only the three blocks
    for slot, pools in enumerate(store.slot_pools):
        for device, (after, before) in enumerate(zip(download_shards(pools.kv), pools_before[slot])):
            for block in (0, 4):
                rows = slice(block * BS, (block + 1) * BS)
                assert_tensors_equal(after[0, 0, rows].view(torch.int16), before[0, 0, rows].view(torch.int16),
                                     f"slot {slot} block {block} device {device}")
    live.scramble(seed=500)
    scrambled = live.download()
    assert any(not torch.equal(scrambled[k][0], saved[k][0]) for k in saved)
    # a header for other tokens refuses; nothing moves
    assert not store.restore(GROUPS, blocks, token_ids=tokens[:-1] + [7])
    for label, got in live.download().items():
        _expect_restored(f"refused restore left {label}", got, scrambled[label], scrambled[label])
    assert store.restore(GROUPS, blocks, token_ids=tokens)
    restored = live.download()
    for label in saved:
        _expect_restored(f"restored {label}", restored[label], saved[label], scrambled[label])
    # a poisoned block refuses
    store.poison(GROUPS, blocks, position=len(tokens))
    assert not store.restore(GROUPS, blocks, token_ids=tokens)
    assert store.stats() == {"saves": 1, "poisons": 1, "restores": 1, "refused": 2}
    # zero_kv_cache_blocks: both pools of every slot
    store.zero([2])
    for pools in store.slot_pools:
        for shard in download_shards(pools.kv):
            assert not shard[0, 0, 2 * BS : 3 * BS].view(torch.int16).any()
