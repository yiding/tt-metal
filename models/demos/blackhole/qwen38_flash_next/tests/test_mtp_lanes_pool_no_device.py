# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W20 on the pool: the MTP lanes' B=1 MTP state on the paged QSA pool (lab note ``2026-11-22 - q38fn mtp lanes
pool``), without a device.

* the lane's view of the chain's pools shares the pools (the very dict) and holds its own table; the model's view is
  swapped only inside ``paged_view_of`` and restored after, also on an error;
* the alignment layer's paged state names no KV / index tensor (the pools stay put), as ``generic_lane_layout`` does;
* ``check_lane_blocks``: the blocks below the position never move, the ids hold the pass's rows;
* the extension's runtime on a paged lane: the import writes the lane's table (default: the chain's ids), the sync
  uploads only a changed table and refuses a moved or short one, a release points the lane at the null block;
* the vLLM adapter at ``--max-num-seqs`` 2 with MTP on scripted paged lanes, driven like the plugin's runner with
  vLLM's block table (each request its own blocks, grown as it decodes, freed when it finishes): the prefill runs on
  the row's ids, the lane's table follows vLLM's row before every pass (a verify's drafts included), every lane's
  tokens equal the request served alone; the chain's prefix reuse follows W14b's rule.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_batch_no_device import (
    BatchLoop,
    FakeMTPLanes,
    alone,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import FakeMTPChain, plugin_spec
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import prompt, reference, sampled_params
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_mtp_lanes as mtp_lanes
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged as qp

PAGE = 128


@pytest.fixture(autouse=True)
def _spec_types(monkeypatch):
    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: plugin_spec)
    monkeypatch.setattr(mtp_batch, "spec_types", lambda: plugin_spec)


def paging(num_pages: int = 64, context: int = 4096) -> qp.Qwen38QSAPaging:
    return qp.paging_for(context, page_size=PAGE, num_pages=num_pages)


# -- the view and the layouts -----------------------------------------------------------------------------------------


def test_no_device_lane_view_shares_the_pools_with_its_own_table(monkeypatch) -> None:
    p = paging()
    tables = []

    def allocate(cls, mesh, paging_):
        table = qp.Qwen38QSAPageTable(paging_, f"table-{len(tables)}")
        tables.append(table)
        return table

    monkeypatch.setattr(qp.Qwen38QSAPageTable, "allocate", classmethod(allocate))
    chain = qp.Qwen38QSAPagedChain(p, qp.Qwen38QSAPageTable(p, "chain-table"))
    chain.pools[1] = ("module", "pools")
    view = mtp_lanes.lane_paged_view(chain, "mesh")
    assert view.pools is chain.pools and view.paging is chain.paging
    assert view.page_table is tables[0] and view.page_table is not chain.page_table
    chain.pools[2] = ("later", "bound")  # a module bound after the view: one binding for everyone
    assert 2 in view.pools
    model = SimpleNamespace(paged_chain=chain)
    with mtp_lanes.paged_view_of(model, view):
        assert model.paged_chain is view
    assert model.paged_chain is chain
    with pytest.raises(RuntimeError, match="boom"):
        with mtp_lanes.paged_view_of(model, view):
            raise RuntimeError("boom")
    assert model.paged_chain is chain
    with mtp_lanes.paged_view_of(model, None):  # flat lanes: untouched
        assert model.paged_chain is chain


def test_no_device_alignment_layout_names_no_pool_tensors_when_paged() -> None:
    def generic(paged):
        attention = SimpleNamespace(
            packed_kv_cache="kv", compressed_index_cache="index", kv_staging="staging", raw_key_ring="ring", paged=paged
        )
        return SimpleNamespace(attention=attention)

    captured = {}

    class Layout:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    original = mtp_lanes.Qwen38LaneLayout
    mtp_lanes.Qwen38LaneLayout = Layout
    try:
        mtp_lanes.alignment_lane_layout(generic(None), 4096)
        assert captured["kv"] == ("kv",) and captured["compressed"] == ("index",)
        mtp_lanes.alignment_lane_layout(generic(object()), 4096)
        assert captured["kv"] == () and captured["compressed"] == ()
        assert captured["staging"] == ("staging",) and captured["ring"] == ("ring",)
    finally:
        mtp_lanes.Qwen38LaneLayout = original


def test_no_device_check_lane_blocks() -> None:
    check = mtp_lanes.check_lane_blocks
    assert check(0, (), (5,), 0, 5, PAGE) == (5,)
    assert check(0, (5,), (5, 9), 126, 5, PAGE) == (5, 9)  # grown for the pass's draft rows
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="do not hold rows"):
        check(0, (5,), (5,), 126, 5, PAGE)  # the drafts' rows 128..130 have no block
    assert check(0, (5,), (5,), 126, 2, PAGE) == (5,)
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="blocks moved"):
        check(1, (5, 9), (6, 9), 200, 1, PAGE)
    assert check(1, (5, 9), (5, 10), 128, 1, PAGE) == (5, 10)  # the block at the position itself is not yet written


# -- the extension's runtime on paged lanes ---------------------------------------------------------------------------


class FakeTable:
    def __init__(self, p) -> None:
        self.paging = p
        self.block_ids: tuple = ()
        self.writes = 0

    def write(self, block_ids, *, force=False) -> bool:
        ids = tuple(int(b) for b in block_ids)
        if ids == self.block_ids and not force:
            return False
        self.block_ids = ids
        self.writes += 1
        return True


def paged_extension(monkeypatch, lanes: int = 2, position: int = 300):
    p = paging()
    chain_table = FakeTable(p)
    chain_table.write((7, 8, 9))
    ext = mtp_lanes.Qwen38ChainMTPLanes(lanes)
    ext.paged = True
    ext.mesh = "mesh"
    ext.model = SimpleNamespace(paged_chain=SimpleNamespace(paging=p, page_table=chain_table))
    ext.chain = SimpleNamespace(state=SimpleNamespace(position=SimpleNamespace(read=lambda: position)))
    copies = []
    monkeypatch.setattr(ext, "_copy_into", lambda lane, *, position, rope_shift=0: copies.append((lane.index, position)))
    monkeypatch.setattr(mtp_lanes.ttnn, "synchronize_device", lambda mesh: None)
    for index in range(lanes):
        table = FakeTable(p)
        view = qp.Qwen38QSAPagedChain(p, table, {})
        mtp = SimpleNamespace(chain=None, step_written=False)
        lane = mtp_lanes.Qwen38MTPLane(index=index, state=None, mtp=mtp, view=view)
        lane.chain = SimpleNamespace(half=None)
        ext.items.append(lane)
    return ext, copies


def test_no_device_paged_extension_import_sync_release(monkeypatch) -> None:
    ext, copies = paged_extension(monkeypatch)
    timing = ext.import_from_chain(0, 300)  # default: the chain's ids (the blocks its prefill wrote)
    assert ext.lane_blocks(0) == (7, 8, 9) and copies == [(0, 300)] and "table_ms" in timing
    ext.import_from_chain(1, 300, [11, 12, 13])
    assert ext.lane_blocks(1) == (11, 12, 13)
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="do not hold position"):
        ext.import_from_chain(1, 300, [11, 12])
    table = ext.items[0].view.page_table
    writes = table.writes
    assert ext.sync_blocks(0, (7, 8, 9), 300, 5) is False and table.writes == writes  # unchanged: no upload
    assert ext.sync_blocks(0, (7, 8, 9, 4), 380, 5) is True and ext.lane_blocks(0) == (7, 8, 9, 4)
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="blocks moved"):
        ext.sync_blocks(0, (7, 3, 9, 4), 380, 5)
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="do not hold rows"):
        ext.sync_blocks(1, (11, 12, 13), 382, 5)
    ext.release(0)
    assert ext.lane_blocks(0) == ()  # the null block: nothing of the lane reads the freed blocks
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="the chain is at"):
        ext.import_from_chain(0, 299)


def test_no_device_flat_extension_refuses_block_ids(monkeypatch) -> None:
    ext, _ = paged_extension(monkeypatch)
    for lane in ext.items:
        lane.view = None
    ext.paged = False
    ext.import_from_chain(0, 300)
    assert ext.lane_blocks(0) == () and ext.sync_blocks(0, (1,), 0, 1) is False
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="flat lane"):
        ext.import_from_chain(1, 300, [1, 2, 3])


# -- the vLLM adapter on scripted paged lanes -------------------------------------------------------------------------


class FakePagedMTPLanes(FakeMTPLanes):
    """The scripted MTP lanes with per-lane tables (the extension's paged runtime surface)."""

    paged = True

    def __init__(self, chain, lanes, *, spread) -> None:
        super().__init__(chain, lanes, spread=spread)
        self.model = SimpleNamespace(paged_chain=SimpleNamespace(paging=paging()))
        self.tables: list[tuple] = [()] * lanes
        self.uploads = 0
        self.syncs: list[tuple] = []

    def import_from_chain(self, index, position, block_ids=None, *, rope_shift=0):
        assert block_ids is not None, "a paged admission names the request's blocks"
        moved = super().import_from_chain(index, position, rope_shift=rope_shift)
        assert len(block_ids) * PAGE >= position + 1
        self.tables[index] = tuple(block_ids)
        self.uploads += 1
        return dict(moved, table_ms=0.1)

    def sync_blocks(self, index, block_ids, position, rows) -> bool:
        ids = mtp_lanes.check_lane_blocks(index, self.tables[index], block_ids, position, rows, PAGE)
        self.syncs.append((index, position, rows))
        if ids == self.tables[index]:
            return False
        self.tables[index] = ids
        self.uploads += 1
        return True

    def release(self, index) -> None:
        super().release(index)
        self.tables[index] = ()


class PagedRunner:
    """vLLM's block table around the adapter's calls: a request's blocks are claimed at its prefill (prompt + 1 rows),
    grown before every decode to hold the step's scheduled rows (the token and its drafts), freed at its release."""

    def __init__(self, adapter, num_pages: int = 64) -> None:
        self.adapter = adapter
        self.rows = adapter.lanes.lanes
        self.free = list(range(1, num_pages))
        self.blocks: dict[int, list[int]] = {}  # slot -> ids
        self.prefills: list[dict] = []
        self.moved_hook = None
        prefill, decode, release = adapter.prefill_forward, adapter.decode_forward, adapter.release_request

        def table(slots) -> torch.Tensor:
            out = torch.zeros((len(slots), paging().max_blocks), dtype=torch.int32)
            for row, slot in enumerate(slots):
                ids = self.blocks.get(slot, [])
                if ids:
                    out[row, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
            return out

        def prefill_forward(**kwargs):
            slots = [int(s) for s in kwargs["empty_slots"]]
            for row, slot in enumerate(slots):
                self.free.extend(self.blocks.pop(slot, []))  # a re-prefill of the slot: vLLM's fresh request
                self.grow(slot, int(kwargs["prompt_lens"][row]) + 1)
            self.prefills.append({"blocks": [list(self.blocks[s]) for s in slots], "reuse": adapter.sequence.prefix_reuse})
            return prefill(page_table=table(slots), **kwargs)

        def decode_forward(**kwargs):
            positions = torch.as_tensor(kwargs["start_pos"])
            positions = positions.reshape(self.rows, -1)
            for slot in range(self.rows):
                last = int(positions[slot].max())
                if last >= 0:
                    self.grow(slot, last + 1)
            if self.moved_hook is not None:
                self.moved_hook()
            return decode(page_table=table(range(self.rows)), **kwargs)

        def release_request(slot):
            release(slot)
            self.free.extend(self.blocks.pop(int(slot), []))

        adapter.prefill_forward, adapter.decode_forward = prefill_forward, decode_forward
        adapter.release_request = release_request

    def grow(self, slot: int, rows: int) -> None:
        ids = self.blocks.setdefault(slot, [])
        while len(ids) * PAGE < rows:
            ids.append(self.free.pop(0))


def make_paged(lanes: int = 2, *, spread: bool = False):
    chain = FakeMTPChain(spread=spread)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    original = sequence.prefill
    seen = []

    def prefill(history, request=None, vision=None, *, block_ids=None):
        seen.append(block_ids)
        return original(history, request, vision, block_ids=block_ids)

    sequence.prefill = prefill
    ext = FakePagedMTPLanes(chain, lanes, spread=spread)
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=ext)
    runner = PagedRunner(adapter)
    return adapter, ext, runner, seen


def test_no_device_paged_mtp_lanes_follow_vllms_table_and_match_alone() -> None:
    adapter, ext, runner, seen = make_paged(2)
    assert adapter.paged and adapter.lanes.paging.page_size == PAGE
    loop = BatchLoop(adapter)
    a, b = prompt(120, seed=3), prompt(60, seed=4)  # a crosses a page while it speculates
    loop.add("a", a, 50)
    loop.add("b", b, 40)
    assert seen == [runner.prefills[0]["blocks"][0], runner.prefills[1]["blocks"][0]]  # the prefill's ids
    assert ext.tables[0] == tuple(seen[0]) and ext.tables[1] == tuple(seen[1])
    done = loop.run()
    assert done["a"] == alone(a, 50) == reference(a, 50)
    assert done["b"] == alone(b, 40) == reference(b, 40)
    assert "verify" in loop.steps
    assert any(rows > 1 for _, _, rows in ext.syncs)  # a verify's sync names its draft rows
    assert ext.tables == [(), ()]  # released: the null block
    assert adapter.lanes.active_lanes() == []


def test_no_device_paged_mtp_lanes_sampled_and_staggered() -> None:
    adapter, ext, runner, _ = make_paged(2, spread=True)
    loop = BatchLoop(adapter)
    a, b, c = prompt(70, seed=11), prompt(200, seed=12), prompt(90, seed=13)
    loop.add("a", a, 12, params=sampled_params(seed=7))
    loop.step()
    loop.add("b", b, 48)
    while "a" in loop.requests:
        loop.step()
    loop.add("c", c, 30, params=sampled_params(seed=9))  # a's freed blocks and lane
    done = loop.run()
    assert done["a"] == alone(a, 12, params=sampled_params(seed=7), spread=True)
    assert done["b"] == alone(b, 48, spread=True)
    assert done["c"] == alone(c, 30, params=sampled_params(seed=9), spread=True)


def test_no_device_paged_mtp_lanes_refuse_moved_blocks_and_missing_tables() -> None:
    adapter, ext, runner, _ = make_paged(2)
    loop = BatchLoop(adapter)
    loop.add("a", prompt(200, seed=21), 40)
    loop.step()
    loop.step()

    def move():
        runner.blocks[0][0] = runner.free.pop()

    runner.moved_hook = move
    with pytest.raises(mtp_lanes.Qwen38ChainMTPLanesError, match="blocks moved"):
        loop.step()
    assert adapter.lanes.failed
    adapter, _, _, _ = make_paged(2)
    a = prompt(30, seed=22)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="without vLLM's block table"):
        mtp_batch.Qwen38MTPBatchForCausalLM.prefill_forward(
            adapter, tokens=torch.tensor([a]), start_pos=[0], prompt_lens=[len(a)], empty_slots=[0],
            sampling_params=None,
        )  # fmt: skip


def test_no_device_paged_mtp_lanes_chain_prefix_reuse_rule() -> None:
    adapter, ext, runner, _ = make_paged(2)
    loop = BatchLoop(adapter)
    a = prompt(40, seed=31)
    loop.add("a", a, 30)
    loop.step()
    assert adapter.chain_prefix_reusable()  # a (the chain's last prefill) still decodes
    loop.add("b", prompt(50, seed=32), 30)
    assert runner.prefills[-1]["reuse"] is True
    owner_b = adapter.chain_owner
    assert owner_b is adapter.lanes.owner_of(loop.requests["b"]["slot"])
    blocks_b = list(runner.blocks[loop.requests["b"]["slot"]])
    loop.requests.pop("b")
    adapter.release_request(owner_b.slot)  # b finished; its blocks are free but untouched
    assert adapter.chain_prefix_reusable()
    # vLLM hands b's blocks to a as it grows: a lane decodes into the chain's prefix
    slot_a = loop.requests["a"]["slot"]
    runner.free = [blk for blk in runner.free if blk not in blocks_b]
    runner.blocks[slot_a].extend(blocks_b)
    loop.step()
    assert adapter.chain_blocks_clobbered and not adapter.chain_prefix_reusable()
    loop.add("c", prompt(25, seed=33), 10)
    assert adapter.sequence.prefix_reuse is True  # restored after the prefill that ran without reuse
    assert adapter.chain_prefix_reusable()  # c's prefill made c the owner
    loop.run()


def test_no_device_paged_mtp_lanes_warmup_uses_the_chains_table(monkeypatch) -> None:
    adapter, ext, _, _ = make_paged(2)
    chain_table = SimpleNamespace(block_ids=(5, 6))
    adapter.sequence.chain.built_target = SimpleNamespace(model=SimpleNamespace(paged_chain=SimpleNamespace(page_table=chain_table)))
    monkeypatch.setattr(vllm_adapter, "chain_paged_pools", lambda chain: None)
    adapter.warmup_model_decode(max_batch_size=2)
    assert adapter.lanes.active_lanes() == [] and ext.tables == [(), ()]
    assert adapter.chain_owner is None
