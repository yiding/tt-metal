# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host side of the paged QSA pools (ttnn/qsa_paged, M4 W16b): geometry, the chain-owned block map, the table image,
the id translation and the verify hand-off's host-translated read rows.  No device."""

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged as qp

C_262K = 262144


@pytest.mark.parametrize("page_size", [128, 256, 1024, 2048, 4096])
def test_no_device_table_width_covers_the_index_window(page_size):
    width = qp.paged_table_width(C_262K, page_size)
    assert width % qp.PAGE_TABLE_ALIGN == 0
    assert width * page_size >= C_262K + qp.INDEX_WINDOW_ROWS
    assert (width - qp.PAGE_TABLE_ALIGN) * page_size < C_262K + qp.INDEX_WINDOW_ROWS


@pytest.mark.parametrize("page_size", [0, 64, 96, 3000, 8192, True])
def test_no_device_page_size_rejected(page_size):
    with pytest.raises((ValueError, TypeError)):
        qp.page_shift(page_size)


def test_no_device_default_page_size_holds_a_gdn_state():
    # W17 packs one GDN layer's state into one block of the KV pool: 1.70 MB at TP2, 3.41 MB at TP1; a 2048-row block
    # is 2048 x 1024 B (TP2) / 2048 x 2048 B (TP1)
    assert qp.DEFAULT_PAGE_SIZE == 2048
    assert qp.DEFAULT_PAGE_SIZE * 1024 >= 1.70e6
    assert qp.DEFAULT_PAGE_SIZE * 2048 >= 3.41e6


def test_no_device_chain_paging_and_ids():
    paging = qp.paging_for(C_262K)
    assert paging.num_pages == C_262K // 2048 + 1
    ids = qp.chain_block_ids(paging)
    assert len(ids) == paging.request_blocks == C_262K // 2048
    assert sorted(ids) == list(range(1, paging.num_pages))  # never the null block
    assert ids[0] == paging.num_pages - 1 and ids != sorted(ids)  # reversed: never the identity
    with pytest.raises(ValueError):
        qp.chain_block_ids(paging, paging.num_pages)


def test_no_device_dram_at_384k_tp2():
    # D2: a 384k-token pool at TP2 (KV row 512 bf16 = 1024 B per device); the pool rounds up to whole blocks
    paging = qp.paging_for(C_262K, num_pages=-(-384_000 // 2048) + 1)
    kv = paging.kv_pool_bytes(1024)
    index = paging.index_pool_bytes()
    assert kv == (188 + 1) * 2048 * 1024
    assert index == (188 + 1) * 512 * 128 * 2
    assert 12 * (kv + index) < 5.1e9


def test_no_device_page_table_image():
    paging = qp.paging_for(8192, page_size=128)
    ids = qp.chain_block_ids(paging)
    host = qp.page_table_host(paging, ids)
    assert host.shape == (1, 1, qp.PAGE_TABLE_ROWS, paging.max_blocks) and host.dtype == torch.int32
    for row in range(qp.PAGE_TABLE_ROWS):
        assert host[0, 0, row, : len(ids)].tolist() == ids
        assert not host[0, 0, row, len(ids) :].any()  # the window and padding: the null block
    with pytest.raises(ValueError):
        qp.page_table_host(paging, [paging.num_pages])


def test_no_device_translation():
    ids = [7, 3, 9]
    page_size = 128
    logical = torch.tensor([0, 127, 128, 255, 256, 383], dtype=torch.int64)
    assert qp.physical_rows_host(logical, ids, page_size).tolist() == [896, 1023, 384, 511, 1152, 1279]
    values = torch.tensor([[[[5, 0xFFFFFFFF, 130]]]], dtype=torch.int64)
    out = qp.translate_ids_host(values, ids, page_size)
    assert out.tolist() == [[[[7 * 128 + 5, 0xFFFFFFFF, 3 * 128 + 2]]]]
    assert qp.physical_row(ids, 300, page_size) == 9 * 128 + 44


def test_no_device_env(monkeypatch):
    monkeypatch.delenv(qp.PAGED_ENV, raising=False)
    monkeypatch.delenv(qp.PAGE_SIZE_ENV, raising=False)
    assert qp.paged_from_env() is qp.PAGED_DEFAULT
    monkeypatch.setenv(qp.PAGED_ENV, "0")
    assert qp.chain_paging_from_env(C_262K) is None
    monkeypatch.setenv(qp.PAGED_ENV, "1")
    monkeypatch.setenv(qp.PAGE_SIZE_ENV, "256")
    assert qp.chain_paging_from_env(C_262K).page_size == 256
    monkeypatch.setenv(qp.PAGED_ENV, "yes")
    with pytest.raises(ValueError):
        qp.paged_from_env()


class _Table:
    """The host mirror of Qwen38QSAPageTable without a device tensor."""

    def __init__(self, paging, ids):
        self.paging, self.block_ids = paging, tuple(ids)

    page_row = qp.Qwen38QSAPageTable.page_row
    physical_row = qp.Qwen38QSAPageTable.physical_row
    covers = qp.Qwen38QSAPageTable.covers


def test_no_device_handoff_read_rows_translated():
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    paging = qp.paging_for(8192, page_size=128)
    table = _Table(paging, qp.chain_block_ids(paging))
    for position in (0, 31, 127, 128, 4000, 8191):
        flat = qsa.verify_handoff_read_indices_rows(position)
        paged = qsa.verify_handoff_read_indices_rows(position, table)
        expected = qp.physical_rows_host(flat.to(torch.int64).reshape(-1), table.page_row, 128)
        assert paged.reshape(-1).tolist() == expected.tolist()
        assert paged.dtype == torch.int32
    short = _Table(paging, qp.chain_block_ids(paging, 2))
    with pytest.raises(ValueError):
        qsa.verify_handoff_read_indices_rows(256, short)
