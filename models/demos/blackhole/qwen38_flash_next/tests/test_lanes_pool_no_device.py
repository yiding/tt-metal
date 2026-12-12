# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W14b: the batched lanes on the paged QSA pool, without a device.

* the lanes' page table image (row u = lane u, lane-local ids, the null block elsewhere) and the chain-owned block
  allocator with its prefix forks (the bench's conversations in one pool);
* the admission copies ``model.lane_import_jobs``: the fixed-size families' page runs into the lane's batch index, the
  GDN ring slots as tile rows with the ring moved from the chain's phase to the lanes';
* the vLLM lanes on a fake paged device: an admission writes the request's vLLM block ids into its lane's row, every
  decode syncs the rows from vLLM's table (uploaded once, before the replay, only when changed), a release returns the
  row to the null block, a moved or short table is refused, and the chain's prefix is reused only while its blocks
  still hold it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import (
    FakeLaneDevice,
    Requests,
    decode_rows,
    greedy_params,
    prefill_rows,
    rows_params,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import FakeChain, prompt, reference
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as batch
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError, Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged as qp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows as sr
from models.demos.blackhole.qwen38_flash_next.ttnn.lanes import Qwen38LaneLayout
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNTextModel

PAGE = 128


def paging(num_pages: int = 64, context: int = 4096) -> qp.Qwen38QSAPaging:
    return qp.paging_for(context, page_size=PAGE, num_pages=num_pages)


# -- the lanes' table and the allocator --------------------------------------------------------------------------------


def test_no_device_lane_table_rows_are_the_lanes_ids_and_null_elsewhere() -> None:
    p = paging()
    host = qp.lane_table_host(p, [[5, 9], (), [3]])
    assert tuple(host.shape) == (1, 1, qp.PAGE_TABLE_ROWS, p.max_blocks) and host.dtype == torch.int32
    assert host[0, 0, 0, :3].tolist() == [5, 9, 0] and host[0, 0, 1].abs().sum() == 0 and host[0, 0, 2, 0] == 3
    assert host[0, 0, 3:].abs().sum() == 0  # the rows past the lanes: the null block
    with pytest.raises(ValueError, match="block ids"):
        qp.lane_table_host(p, [[p.num_pages]])
    with pytest.raises(ValueError, match="holds"):
        qp.lane_table_host(p, [list(range(1, p.max_blocks + 2))])


def test_no_device_lane_table_mirror_uploads_only_a_changed_row(monkeypatch) -> None:
    uploads = []
    monkeypatch.setattr(ttnn, "from_torch", lambda host, **kwargs: host)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda host, tensor: uploads.append(host.clone()))
    monkeypatch.setattr(
        "models.demos.blackhole.qwen38_flash_next.ttnn.contracts.replicate_tensor_2d_mesh_mapper", lambda mesh: None
    )
    p = paging()
    table = qp.Qwen38QSALaneTable(p, 2, SimpleNamespace(device=lambda: None), [()] * 2)
    assert table.write(0, [4, 6]) and len(uploads) == 1 and uploads[-1][0, 0, 0, :2].tolist() == [4, 6]
    assert not table.write(0, [4, 6]) and len(uploads) == 1  # unchanged: no upload
    assert table.set_row(1, [7]) and table.set_row(0, [4, 6, 8]) and table.flush() and len(uploads) == 2
    assert uploads[-1][0, 0, 1, 0] == 7 and uploads[-1][0, 0, 0, :3].tolist() == [4, 6, 8]
    assert table.page_row(1) == [7] + [qp.NULL_BLOCK] * (p.max_blocks - 1)
    assert table.write(1, ()) and uploads[-1][0, 0, 1].abs().sum() == 0 and table.writes == 3
    with pytest.raises(ValueError, match="lane must be"):
        table.set_row(2, [1])


def test_no_device_block_allocator_claims_releases_and_forks() -> None:
    p = paging(num_pages=12)
    allocator = qp.Qwen38QSABlockAllocator(p)
    a = allocator.claim(3 * PAGE + 1)  # 4 blocks
    assert a == [1, 2, 3, 4] and qp.NULL_BLOCK not in a
    # a fork that keeps rows below 2 * PAGE + 5: pages 0, 1 shared, page 2 copied, page 3 copied, nothing fresh past
    forked, copies = allocator.fork_plan(a, 2 * PAGE + 5, 3 * PAGE + 1)
    assert forked[:2] == a[:2] and set(forked[2:]).isdisjoint(a) and len(forked) == 4
    assert copies == [(a[2], forked[2]), (a[3], forked[3])]
    longer, copies = allocator.fork_plan(a, PAGE, 6 * PAGE)  # a longer continuation: fresh pages past a's
    assert longer[:1] == a[:1] and len(longer) == 6 and copies == [(a[j], longer[j]) for j in range(1, 4)]
    with pytest.raises(RuntimeError, match="free"):
        allocator.claim(4 * PAGE)
    allocator.release(forked, shared=a)
    allocator.release(longer, shared=a)
    allocator.release(a)
    assert allocator.free == list(range(1, 12))


# -- the admission copies ------------------------------------------------------------------------------------------------


def fake_tensor(shape, dtype=ttnn.bfloat16, name=""):
    return SimpleNamespace(padded_shape=tuple(shape), layout=ttnn.TILE_LAYOUT, dtype=dtype, name=name)


def fake_layout(lanes: int, gdn_layers: int = 2, qsa_layers: int = 1) -> Qwen38LaneLayout:
    def family(name, shape, count, dtype=ttnn.bfloat16):
        return tuple(fake_tensor(shape, dtype, f"{name}{i}") for i in range(count))

    return Qwen38LaneLayout(
        lanes=lanes,
        allocated_context=4096,
        kv=(),
        compressed=(),
        staging=family("staging", (1, lanes, 32, 512), qsa_layers),
        ring=family("ring", (1, lanes, 32, 128), qsa_layers),
        recurrent=family("recurrent", (lanes, 16, 128, 128), gdn_layers, ttnn.float32),
        conv=family("conv", (1, 1, -(-lanes // 32) * 32, 2048), 4 * gdn_layers),
        ple=family("ple", (1, lanes, 32, 320), 2),
    )


@pytest.mark.parametrize("from_phase,to_phase", [(0, 0), (3, 1), (1, 0), (2, 3)])
def test_no_device_lane_import_jobs(from_phase, to_phase) -> None:
    generic, lanes = fake_layout(1), fake_layout(4)
    lane = 2
    wide, narrow, rows = Qwen38TTNNTextModel.lane_import_jobs(
        None, generic, lanes, lane, from_phase=from_phase, to_phase=to_phase
    )
    # the recurrent states (fp32): the lane is batch index 2 of [4, 16, 128, 128]: 16 * 16 tiles per lane
    assert [(j.src.name, j.dst.name, j.src_first, j.dst_first, j.pages) for j in wide] == [
        (f"recurrent{i}", f"recurrent{i}", 0, lane * 256, 256) for i in range(2)
    ]
    # staging (16 tiles per lane), ring (4), PLE (10): dim 1 of [1, 4, 32, W]
    assert [(j.src.name, j.dst_first, j.pages) for j in narrow] == [
        ("staging0", lane * 16, 16),
        ("ring0", lane * 4, 4),
        ("ple0", lane * 10, 10),
        ("ple1", lane * 10, 10),
    ]
    # the ring slots: lane slot (to + k) % 4 <- generic slot (from + k) % 4, row 0 into row `lane`
    assert len(rows) == 8 and all(job.src_row == 0 and job.dst_row == lane for job in rows)
    for layer in range(2):
        for k in range(4):
            job = rows[4 * layer + k]
            assert job.src.name == f"conv{4 * layer + (from_phase + k) % 4}"
            assert job.dst.name == f"conv{4 * layer + (to_phase + k) % 4}"
    assert sorted(job.dst.name for job in rows) == sorted(t.name for t in lanes.conv)  # every slot written once


def test_no_device_lane_import_jobs_refuse_mismatched_layouts() -> None:
    with pytest.raises(ValueError, match="1-lane generic"):
        Qwen38TTNNTextModel.lane_import_jobs(None, fake_layout(2), fake_layout(4), 0, from_phase=0, to_phase=0)
    with pytest.raises(ValueError, match="lane 4"):
        Qwen38TTNNTextModel.lane_import_jobs(None, fake_layout(1), fake_layout(4), 4, from_phase=0, to_phase=0)
    with pytest.raises(ValueError, match="to_phase"):
        Qwen38TTNNTextModel.lane_import_jobs(None, fake_layout(1), fake_layout(4), 0, from_phase=0, to_phase=4)
    with pytest.raises(ValueError, match="recurrent"):
        Qwen38TTNNTextModel.lane_import_jobs(
            None, fake_layout(1, gdn_layers=1), fake_layout(4), 0, from_phase=0, to_phase=0
        )


def test_no_device_state_rows_geometry() -> None:
    conv = fake_tensor((1, 1, 32, 2048))
    assert sr.tile_row_count(conv) == 32 and sr.page_count(conv) == 64
    rec = fake_tensor((2, 16, 128, 128), ttnn.float32)
    assert sr.batch_pages(rec, 1, dim=0) == (256, 256)
    with pytest.raises(ValueError, match="outside"):
        sr.batch_pages(rec, 2, dim=0)
    with pytest.raises(ValueError, match="dim 0 = 1"):
        sr.batch_pages(rec, 0, dim=1)
    assert sr.copy_pages([]) is None and sr.copy_rows([]) is None  # nothing to launch


# -- the vLLM lanes on a fake paged device --------------------------------------------------------------------------------


class FakePagedLaneDevice(FakeLaneDevice):
    """The fake lanes with a lane table: the host mirror, what the device holds (the last flush), and per replay a
    check that every live lane's row on the device is its request's blocks covering its position, idle lanes null."""

    paged = True

    def __init__(self, chain, lanes, *, expected) -> None:
        super().__init__(chain, lanes)
        self.paging = paging()
        self.mirror: list[tuple] = [()] * lanes
        self.device_rows: list[tuple] = [()] * lanes
        self.flushes = 0
        self.expected = expected  # lane -> the ids the runner gave its request (the test's oracle)

    def import_from_chain(self, lane, chain_phase, ring, block_ids=None):
        moved = super().import_from_chain(lane, chain_phase, ring)
        assert block_ids is not None
        self.mirror[lane] = tuple(block_ids)
        self.log.append(("row", lane, tuple(block_ids)))
        return moved

    def export_to_chain(self, lane, lane_phase, position, block_ids):
        """M4 D3: the lane's history onto the chain (the chain's 1-row steps continue it); the lane keeps stale data."""

        assert self.phase[lane] == lane_phase, f"lane {lane} data at phase {self.phase[lane]}, exported from {lane_phase}"
        assert len(self.histories[lane]) == position
        self.chain.inputs = list(self.histories[lane])
        self.chain.row = 7  # the token row holds another step's token
        self.chain_table = tuple(block_ids)
        self.log.append(("export", lane, lane_phase, position, tuple(block_ids)))
        return {"wall_ms": 1.0}

    def set_lane_blocks(self, lane, block_ids) -> bool:
        changed = tuple(block_ids) != self.mirror[lane]
        self.mirror[lane] = tuple(block_ids)
        return changed

    def flush_blocks(self) -> bool:
        if self.device_rows == self.mirror:
            return False
        self.device_rows = list(self.mirror)
        self.flushes += 1
        return True

    def replay(self, ring: int, *, candidates: bool = True) -> None:
        for lane in range(self.lanes):
            history = self.histories[lane]
            live = history is not None and self.positions[lane] == len(history)
            if live:
                ids = self.expected(lane)
                assert self.device_rows[lane] == tuple(ids), (lane, self.device_rows[lane], ids)
                assert len(ids) * PAGE > self.positions[lane]
            else:
                assert self.device_rows[lane] == (), f"idle lane {lane} holds blocks {self.device_rows[lane]}"
        super().replay(ring, candidates=candidates)


class PagedRequests(Requests):
    """The runner with vLLM's block table: each request its own blocks, one more block whenever its next position
    crosses a page (vLLM's allocation as it decodes)."""

    def __init__(self, adapter, device) -> None:
        super().__init__(adapter)
        self.free_blocks = list(range(1, device.paging.num_pages))
        self.blocks: dict[str, list[int]] = {}
        device.expected = self.lane_ids

    def lane_ids(self, lane: int) -> list[int]:
        owner = self.adapter.lanes.owners[lane]
        name = next(n for n, slot in self.slot_of.items() if slot == owner.slot)
        return self.blocks[name]

    def grow(self, name: str, rows: int) -> None:
        while len(self.blocks[name]) * PAGE < rows:
            self.blocks[name].append(self.free_blocks.pop(0))

    def table(self, names) -> torch.Tensor:
        width = self.adapter.lanes.device.paging.max_blocks
        table = torch.zeros((self.lanes, width), dtype=torch.int32)
        for row, name in enumerate(names):
            ids = self.blocks[name]
            table[row, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        return table

    def add(self, name: str, ids: list[int], params=None) -> int:
        slot = self.free_slot()
        self.blocks[name] = []
        self.grow(name, len(ids) + 1)
        table = self.table([name])
        out = prefill_rows(self.adapter, [ids], [slot], rows_params([params or greedy_params()]), page_table=table)
        token = int(out.reshape(-1)[0])
        self.slot_of[name], self.position[name], self.tokens[name] = slot, len(ids), [token]
        self.params[name] = params or greedy_params()
        return token

    def step(self) -> dict[str, int]:
        names = sorted(self.slot_of, key=lambda n: self.slot_of[n])
        for name in names:
            self.grow(name, self.position[name] + 1)
        tokens = [self.tokens[n][-1] for n in names] + [0] * (self.lanes - len(names))
        positions = [self.position[n] for n in names] + [-1] * (self.lanes - len(names))
        params = rows_params([self.params[n] for n in names], self.lanes)
        out = decode_rows(self.adapter, tokens, positions, params=params, page_table=self.table(names))
        produced = {}
        for row, name in enumerate(names):
            token = int(out[row, 0])
            self.tokens[name].append(token)
            self.position[name] += 1
            produced[name] = token
        return produced

    def finish(self, name: str) -> None:
        super().finish(name)
        self.free_blocks.extend(self.blocks.pop(name))  # vLLM frees the request's blocks


def make_paged(lanes: int = 2, *, lone_chain: bool = False, spread: bool = False, adapter_class=None):
    """The paged fake. ``lone_chain`` (M4 D3) off by default: these tests check the lanes' own table mechanics on a
    lone request too (the lane path is still every multi-row step's, and a lone_chain=False adapter's)."""

    chain = FakeChain(spread=spread)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    device = FakePagedLaneDevice(chain, lanes, expected=None)
    device.spread = spread
    adapter = (adapter_class or batch.Qwen38BatchForCausalLM)(
        sequence, lane_device=device, mrope=False, lone_chain=lone_chain
    )
    prefills = []
    original = sequence.prefill

    def prefill(history, request=None, vision=None, *, block_ids=None):
        prefills.append({"block_ids": block_ids, "reuse": sequence.prefix_reuse, "tokens": len(history)})
        return original(history, request, vision, block_ids=block_ids)

    sequence.prefill = prefill
    return adapter, chain, device, prefills


def test_no_device_paged_lanes_rows_follow_vllms_table() -> None:
    adapter, chain, device, prefills = make_paged()
    runner = PagedRequests(adapter, device)
    a, b = prompt(120, 1), prompt(23, 2)  # a crosses a page as it decodes
    runner.add("a", a)
    runner.add("b", b)
    assert [p["block_ids"] for p in prefills] == [runner.blocks["a"], runner.blocks["b"]]
    assert ("row", 0, tuple(runner.blocks["a"])) in device.log and ("row", 1, tuple(runner.blocks["b"])) in device.log
    flushes = []
    for _ in range(12):
        runner.step()
        flushes.append(device.flushes)
    assert runner.tokens["a"] == reference(a, 13) and runner.tokens["b"] == reference(b, 13)
    assert len(runner.blocks["a"]) == 2  # grown at position 128
    # one upload for the admissions, one when a's table grew; none on the other steps
    assert flushes[0] == 1 and flushes[-1] == 2
    runner.finish("b")
    runner.step()  # b's row is null before the next replay (the replay's check)
    assert device.device_rows[1] == ()
    c = prompt(30, 3)
    runner.add("c", c)  # takes b's freed blocks and lane 1
    assert set(runner.blocks["c"]) & {2} or runner.blocks["c"]
    for _ in range(4):
        runner.step()
    assert runner.tokens["c"] == reference(c, 5) and runner.tokens["a"] == reference(a, 18)


def test_no_device_paged_lanes_refuse_moved_or_short_tables() -> None:
    adapter, _, device, _ = make_paged()
    runner = PagedRequests(adapter, device)
    runner.add("a", prompt(40, 1))
    runner.step()
    runner.blocks["a"][0] = runner.free_blocks.pop()  # vLLM moved a block under the live request
    with pytest.raises(Qwen38ChatChainError, match="moved lane 0's blocks"):
        runner.step()
    adapter, _, device, _ = make_paged()
    runner = PagedRequests(adapter, device)
    runner.add("a", prompt(127, 1))
    runner.step()  # position 127: the last row of a's one block
    runner.grow = lambda name, rows: None  # vLLM did not allocate the block position 128 needs
    with pytest.raises(Qwen38ChatChainError, match="has 1 blocks"):
        runner.step()
    adapter, _, device, _ = make_paged()
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="without vLLM's block table"):
        prefill_rows(adapter, [prompt(20, 1)], [0], rows_params([greedy_params()]))


def test_no_device_paged_chain_prefix_reuse_only_while_its_blocks_hold_it() -> None:
    adapter, chain, device, prefills = make_paged()
    runner = PagedRequests(adapter, device)
    a = prompt(40, 1)
    runner.add("a", a)
    runner.step()
    # a still decodes: the chain's blocks (a's) hold the prefix, a continuation may reuse it
    runner.add("a2", a + runner.tokens["a"][:1] + prompt(5, 9))
    assert prefills[-1]["reuse"] is True
    runner.finish("a")
    runner.finish("a2")
    # a2 (the chain's last prefill) released, its blocks free but untouched: reuse still allowed
    runner.add("a3", a + prompt(7, 4))
    assert prefills[-1]["reuse"] is True
    for _ in range(2):
        runner.step()
    runner.finish("a3")
    # a3 released and its blocks handed to a lane that decodes into them: the chain's prefix is gone
    runner.add("b", prompt(50, 5))
    runner.add("c", prompt(30, 6))
    blocks_b = list(runner.blocks["b"])
    runner.finish("c")
    adapter.chain_owner = adapter.lanes.owners[adapter.lanes.lane_of(runner.slot_of["b"])]
    runner.finish("b")
    runner.add("d", prompt(20, 7))
    runner.free_blocks = [b for b in runner.free_blocks if b not in blocks_b]
    runner.blocks["d"].extend(blocks_b)  # vLLM hands b's blocks to d as it grows
    runner.step()
    assert adapter.chain_blocks_clobbered is False  # d is the chain's owner now: its own blocks
    adapter.chain_owner = SimpleNamespace()  # a released owner whose blocks are b's
    adapter.chain_blocks = tuple(blocks_b)
    runner.step()
    assert adapter.chain_blocks_clobbered and not adapter.chain_prefix_reusable()
    runner.add("e", prompt(25, 8))
    assert prefills[-1]["reuse"] is False and adapter.sequence.prefix_reuse is True  # restored after the prefill
    assert adapter.chain_prefix_reusable()  # e's prefill made e the owner


def test_no_device_vllm_chain_lanes_carry_no_host_slots() -> None:
    lanes = batch.vllm_chain_lanes(2)
    assert lanes.host_slots == 0 and lanes.paged is False  # paged is decided at allocate (the chain's pools)
