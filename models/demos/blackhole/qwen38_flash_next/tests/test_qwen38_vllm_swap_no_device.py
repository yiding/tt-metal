# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W19: the host swap's backend (``tools/qwen38_vllm_swap.Qwen38VLLMSwap``) in the vLLM adapter, on the scripted
chain (no device, no vLLM).

The fake swap device stores the fake chain's consumed tokens as a state entry (the chain's whole state there) and
records the block jobs; the paged pool is a page-table double.  A conversation swapped out and restored must give the
tokens of the never-swapped run, a stale or missing load falls back to a full prefill, the resident state wins when it
covers the load, and the points saved follow the reuse the un-swapped run would make (B=1: the prompt-end snapshot;
batched: the snapshot and the whole prompt)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    decode,
    greedy_params,
    make_adapter,
    prompt,
    reference,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_swap as swap

PAGE = 16
POOL_BLOCKS = 64
TABLE = 64


class FakePaged:
    """The chain's paged pools as the adapter sees them: the geometry, the page table, the block copies."""

    def __init__(self) -> None:
        self.paging = SimpleNamespace(page_size=PAGE, num_pages=POOL_BLOCKS, max_blocks=TABLE)
        self.page_table = SimpleNamespace(block_ids=())
        self.copies: list[tuple[int, int]] = []

    def write(self, block_ids) -> None:
        self.page_table.block_ids = tuple(int(b) for b in block_ids)

    def copy_blocks(self, pairs) -> None:
        self.copies.extend(pairs)

    def copy_passes(self, passes) -> None:  # M4 W29: the rebind's passes, each one copy call
        for pairs in passes:
            self.copy_blocks(pairs)


class FakeSwapDevice:
    """``Qwen38SwapDevice`` on the fake chain: a state entry holds the chain's consumed tokens."""

    page_size = PAGE

    def __init__(self, chain) -> None:
        self.chain = chain
        self.states: dict[int, tuple[swap.Qwen38SwapPoint, list[int]]] = {}
        self.blocks: set[int] = set()
        self.loads: list[tuple[int, int]] = []
        self.gdn_states = ()
        self.ple = SimpleNamespace(token_context=None)
        self.done: list[tuple[str, int]] = []

    def chain_jobs(self, phase, *, to_image):
        assert phase == len(self.chain.inputs) % 4
        return ("chain", phase, to_image)

    def lane_jobs(self, lane, ring):
        return ("lane", lane, ring)

    def save_state(self, point, jobs) -> None:
        assert jobs[0] == "chain" and point.position == len(self.chain.inputs), (jobs, point)
        self.states[point.entry] = (point, list(self.chain.inputs))
        self.done.append(("state", point.entry))

    def restore_state(self, entry):
        point, inputs = self.states[entry]
        self.chain.inputs = list(inputs)
        return point

    def point(self, entry):
        held = self.states.get(entry)
        return None if held is None else held[0]

    def save_blocks(self, jobs) -> None:
        for entry, _ in jobs:
            self.blocks.add(int(entry))
            self.done.append(("block", int(entry)))

    def load_blocks(self, jobs) -> None:
        self.loads.extend(jobs)

    def has_blocks(self, entries) -> bool:
        return all(int(e) in self.blocks for e in entries)

    def free(self, entries, *, states) -> None:
        for entry in entries:
            if states:
                self.states.pop(int(entry), None)
            else:
                self.blocks.discard(int(entry))

    def wait(self):
        done, self.done = self.done, []
        return done


def make_swapped(monkeypatch, *, batched: bool = False):
    adapter, chain = make_adapter()
    chain.built_target = SimpleNamespace(model=SimpleNamespace(paged_chain=FakePaged()))
    device = FakeSwapDevice(chain)
    backend = swap.Qwen38VLLMSwap(adapter, device, batched=batched)
    adapter.attach_kv_swap(backend)
    current = {"req": None}
    backend.bind(lambda req_id: 0 if req_id == current["req"] else None)

    def set_position(chain_, gdn_states, ple, position):
        assert chain_.position() == position

    monkeypatch.setattr(swap, "set_chain_position", set_position)
    return adapter, chain, backend, device, current


def table(block_ids) -> torch.Tensor:
    row = list(block_ids) + [0] * (TABLE - len(block_ids))
    return torch.tensor([row], dtype=torch.int32)


def blocks_for(tokens: int, first: int) -> list[int]:
    return list(range(first, first + -(-tokens // PAGE)))


def run(adapter, current, req_id, ids, steps, *, first_block, blocks=None):
    """vLLM's loop for one request (greedy): prefill with its block table (``blocks``, else consecutive from
    ``first_block``), then decode until ``steps`` tokens."""

    current["req"] = req_id
    params = greedy_params()
    out = adapter.prefill_forward(
        tokens=torch.tensor([list(ids)], dtype=torch.int64),
        start_pos=[0],
        prompt_lens=[len(ids)],
        page_table=table(blocks if blocks is not None else blocks_for(len(ids) + steps, first_block)),
        kv_cache=[],
        enable_trace=False,
        empty_slots=[0],
        sampling_params=params,
    )
    out = out[0] if isinstance(out, tuple) else out
    tokens = [int(out.reshape(-1)[0])]
    position = len(ids)
    while len(tokens) < steps:
        out = decode(adapter, tokens[-1], position, sampling_params=params)
        tokens.append(int(out.reshape(-1)[0]))
        position += 1
    return tokens


def load_of(device, entry, *, block_entries=None) -> swap.Qwen38SwapLoad:
    point = device.point(entry)
    count = -(-point.position // PAGE)
    entries = block_entries if block_entries is not None else [500 + j for j in range(count)]
    device.save_blocks([(e, 0) for e in entries])
    device.wait()
    return swap.Qwen38SwapLoad(point, tuple((e, j) for j, e in enumerate(entries)))


def finish(adapter, backend, req_id, entry):
    session = adapter.sequence.session
    position = len(session.committed)
    return backend.save_request_state(
        req_id, entry, position=position, token_crc=swap.token_checksum(session.committed), reason="finished"
    )


# -- host helpers ---------------------------------------------------------------------------------------------------


def test_host_helpers_no_device() -> None:
    assert swap.token_checksum([1, 2, 3]) == swap.token_checksum((1, 2, 3)) != swap.token_checksum([1, 2, 4])
    assert [swap.canonical_slot(1, k, 3) for k in range(4)] == [7, 4, 5, 6]
    assert swap.conv_image_rows(144) == 160
    point = swap.Qwen38SwapPoint(3, 41, 7, "snapshot", "chunked", (5, 6), "req-1")
    assert swap.Qwen38SwapPoint.from_dict(point.as_dict()) == point
    public = swap.Qwen38SwapPoint(4, 8, 9, "extends", "forced-tail", None, None)
    assert swap.Qwen38SwapPoint.from_dict(public.as_dict()) == public


def test_swap_launch_rules_no_device() -> None:
    assert vllm_adapter.Qwen38ForCausalLM.model_capabilities["supports_kv_host_swap"] is True
    vllm_adapter.check_swap_launch(paged=True, prefix_caching=False)  # MTP or not
    for kwargs in (
        dict(paged=False, prefix_caching=False),
        dict(paged=True, prefix_caching=True),
    ):
        with pytest.raises(vllm_adapter.Qwen38VLLMError):
            vllm_adapter.check_swap_launch(**kwargs)


# -- B=1: swapped out and back ------------------------------------------------------------------------------------


def test_a_conversation_swapped_out_comes_back_bit_identical_no_device(monkeypatch) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    turn1 = prompt(40, seed=1)
    backend.stage("A", armed=[1])
    out1 = run(adapter, current, "A", turn1, 6, first_block=1)
    assert out1 == reference(turn1, 6)
    reports = backend.take_reports()
    assert [(r, p["kind"], p["position"]) for r, p in reports["points"]] == [("A", "snapshot", 39)]
    assert finish(adapter, backend, "A", 2)
    assert backend.take_reports()["points"][0][1]["kind"] == "extends"
    backend.forget("A")
    committed_a = list(adapter.sequence.session.committed)

    # another conversation takes the chain
    out_b = run(adapter, current, "B", prompt(50, seed=2), 4, first_block=10)
    assert out_b == reference(prompt(50, seed=2), 4)
    backend.forget("B")

    # A's next turn: its turn-end state restored, the blocks loaded into its new blocks
    turn2 = turn1 + out1 + prompt(9, seed=3)
    load = load_of(device, 2)
    assert load.point.position == len(committed_a)
    backend.stage("A2", load=load)
    out2 = run(adapter, current, "A2", turn2, 5, first_block=20)
    record = adapter.sequence.last_prefill
    assert (record.reuse, record.prefix_reused) == ("swap-extends", len(committed_a))
    assert out2 == reference(turn2, 5)
    assert backend.take_reports()["loads"] == [("A2", "restored", len(committed_a))]
    assert device.loads == [(500 + j, 20 + j) for j in range(-(-len(committed_a) // PAGE))]
    assert chain.built_target.model.paged_chain.page_table.block_ids == tuple(blocks_for(len(turn2) + 5, 20))

    # the never-swapped run of A's two turns gives the same tokens through the resident reuse
    plain, _ = make_adapter()
    plain_current = {"req": None}
    assert run(plain, plain_current, "A", turn1, 6, first_block=1) == out1
    assert run(plain, plain_current, "A2", turn2, 5, first_block=20) == out2
    assert plain.sequence.last_prefill.reuse == "extends"


def test_a_snapshot_point_restores_a_resubmitted_prompt_no_device(monkeypatch) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    ids = prompt(37, seed=4)
    backend.stage("A", armed=[5])
    out = run(adapter, current, "A", ids, 3, first_block=1)
    backend.forget("A")
    run(adapter, current, "B", prompt(30, seed=5), 2, first_block=10)
    backend.forget("B")
    backend.stage("A'", load=load_of(device, 5))
    again = run(adapter, current, "A'", ids, 3, first_block=30)
    record = adapter.sequence.last_prefill
    assert (record.reuse, record.prefix_reused, record.forced_steps) == ("swap-snapshot", 36, 1)
    assert again == out == reference(ids, 3)


def test_the_resident_state_wins_over_a_load_it_covers_no_device(monkeypatch) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    ids = prompt(40, seed=6)
    backend.stage("A", armed=[1])
    out = run(adapter, current, "A", ids, 4, first_block=1)
    backend.forget("A")
    backend.take_reports()
    turn2 = ids + out + [7, 8, 9]
    backend.stage("A2", load=load_of(device, 1))
    assert run(adapter, current, "A2", turn2, 3, first_block=1) == reference(turn2, 3)
    assert adapter.sequence.last_prefill.reuse == "extends"
    assert backend.take_reports()["loads"] == [("A2", "resident", 39)]
    assert device.loads == []


def test_a_resident_prefix_in_reversed_blocks_still_wins_no_device(monkeypatch) -> None:
    # vLLM hands a continuation the finished request's blocks back in reverse. M4 W29: the rebind moves any
    # permutation (qsa_paged.rebind_passes), so the resident reuse holds and beats the staged load it covers; a load
    # still wins over a resident prefix whose pages the old ids lack (the rebind would prefill anew)
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    ids = prompt(40, seed=13)
    backend.stage("A", armed=[1])
    out = run(adapter, current, "A", ids, 4, first_block=1)
    backend.forget("A")
    backend.take_reports()
    turn2 = ids + out + [7, 8, 9]
    reversed_blocks = blocks_for(len(turn2) + 3, 1)[::-1]
    paged = chain.built_target.model.paged_chain
    held = paged.page_table.block_ids
    paged.page_table.block_ids = held[:1]
    assert not adapter.sequence._resident_movable(len(turn2), "extends", reversed_blocks)
    paged.page_table.block_ids = held
    backend.stage("A2", load=load_of(device, 1))
    assert run(adapter, current, "A2", turn2, 3, first_block=1, blocks=reversed_blocks) == reference(turn2, 3)
    record = adapter.sequence.last_prefill
    assert (record.reuse, record.prefix_reused) == ("extends", len(ids) + len(out) - 1)
    assert backend.take_reports()["loads"] == [("A2", "resident", 39)]
    assert paged.page_table.block_ids == tuple(reversed_blocks)
    assert paged.copies  # the resident pages moved into the reversed blocks


@pytest.mark.parametrize("fault", ["tokens", "missing-state", "missing-blocks", "position"])
def test_a_load_that_does_not_hold_the_prompt_prefills_anew_no_device(monkeypatch, fault) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    ids = prompt(40, seed=7)
    backend.stage("A", armed=[1])
    run(adapter, current, "A", ids, 2, first_block=1)
    backend.forget("A")
    run(adapter, current, "B", prompt(33, seed=8), 2, first_block=10)
    backend.forget("B")
    backend.take_reports()
    load = load_of(device, 1)
    asked = list(ids)
    expected = {"tokens": "tokens", "missing-state": "missing", "missing-blocks": "missing", "position": "position"}
    if fault == "tokens":
        asked[5] += 1
    elif fault == "missing-state":
        device.free([1], states=True)
    elif fault == "missing-blocks":
        device.free([load.blocks[0][0]], states=False)
    else:
        asked = ids[:39]  # the point would leave no token to compute
    backend.stage("A'", load=load)
    assert run(adapter, current, "A'", asked, 3, first_block=20) == reference(asked, 3)
    assert adapter.sequence.last_prefill.reuse == "reset"
    assert backend.take_reports()["loads"] == [("A'", expected[fault], 39)]
    assert device.loads == []


def test_points_follow_the_reuse_of_the_batch_size_no_device(monkeypatch) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch, batched=True)
    ids = prompt(40, seed=9)
    backend.stage("A", armed=[1, 2, 3])
    run(adapter, current, "A", ids, 2, first_block=1)
    reports = backend.take_reports()
    assert [(p["entry"], p["kind"], p["position"]) for _, p in reports["points"]] == [
        (1, "snapshot", 39),
        (2, "extends", 40),
    ]
    assert reports["unused"] == [3]
    # a batched backend saves a finished request's state never (the lanes decode it; the chain keeps the prompt)
    assert not finish(adapter, backend, "A", 4)

    b1, _, b1_backend, _, b1_current = make_swapped(monkeypatch)
    b1_backend.stage("A", armed=[1, 2])
    run(b1, b1_current, "A", ids, 2, first_block=1)
    reports = b1_backend.take_reports()
    assert [(p["kind"], p["position"]) for _, p in reports["points"]] == [("snapshot", 39)]
    assert reports["unused"] == [2]


def test_a_forgotten_request_drops_its_load_and_armed_entries_no_device(monkeypatch) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    ids = prompt(40, seed=10)
    backend.stage("A", armed=[1])
    run(adapter, current, "A", ids, 2, first_block=1)
    backend.forget("A")
    backend.take_reports()
    backend.stage("A2", load=load_of(device, 1), armed=[7, 8])
    backend.forget("A2")
    assert backend.take_reports() == {"points": [], "loads": [("A2", "dropped", 39)], "unused": [7, 8]}
    assert backend.request_for_slot(0) is None


def test_a_finished_request_is_saved_only_at_its_committed_state_no_device(monkeypatch) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    ids = prompt(40, seed=11)
    run(adapter, current, "A", ids, 3, first_block=1)
    session = adapter.sequence.session
    position = len(session.committed)
    crc = swap.token_checksum(session.committed)
    assert not backend.save_request_state("A", 3, position=position + 1, token_crc=crc, reason="finished")
    assert not backend.save_request_state("A", 3, position=position, token_crc=crc ^ 1, reason="finished")
    assert not backend.save_request_state("other", 3, position=position, token_crc=crc, reason="finished")
    assert backend.save_request_state("A", 3, position=position, token_crc=crc, reason="preempted")
    (req_id, point), = backend.take_reports()["points"]
    assert (req_id, point["scope"], point["position"]) == ("A", "A", position)


def test_the_connector_stages_a_load_as_plain_data_no_device(monkeypatch) -> None:
    adapter, chain, backend, device, current = make_swapped(monkeypatch)
    ids = prompt(40, seed=12)
    backend.stage("A", armed=[1])
    run(adapter, current, "A", ids, 2, first_block=1)
    backend.forget("A")
    run(adapter, current, "B", prompt(30, seed=13), 2, first_block=10)
    backend.forget("B")
    load = load_of(device, 1)
    backend.stage("A'", load=(load.point.as_dict(), tuple(list(pair) for pair in load.blocks)))
    assert backend.requests["A'"].load == load
    assert run(adapter, current, "A'", ids, 2, first_block=20) == reference(ids, 2)
    assert adapter.sequence.last_prefill.reuse == "swap-snapshot"


# -- the run wrapper ------------------------------------------------------------------------------------------------

HOST_SWAP = (
    '{"kv_connector":"TTHostSwapConnector","kv_connector_module_path":"vllm_tt_plugin.kv_swap_connector",'
    '"kv_role":"kv_both"%s}'
)


def _wrapper_pinned(tp: int, *args: str, **variables: str) -> int:
    import os
    import subprocess
    from pathlib import Path

    wrapper = Path(vllm_adapter.__file__).parent / "qwen38_vllm_serve.sh"
    environ = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TT_", "VIRTUAL_ENV", "QWEN38_EXPERT_CACHE", "QWEN38_RESIDENT_EXPERT_LAYERS"))
    }
    environ.update(QWEN38_CHECKPOINT="/checkpoint", **variables)
    out = subprocess.run(
        ["bash", str(wrapper), "--tp", str(tp), "env", *args], env=environ, capture_output=True, text=True, check=True
    ).stdout
    lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("serve:"))
    return int(lines["TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"])


@pytest.mark.skipif(
    not __import__("pathlib").Path("/data/venvs/vllm-q38fn-cuda/activate-q38fn.sh").is_file(),
    reason="needs the vLLM venv",
)
@pytest.mark.parametrize(
    "tp,args,variables,gib",
    [
        # no connector: the streamed prefill's pins, the build's offloaded layers + 2 (W39; tools/qwen38_pinned_cache.sh).
        # The TP2 32k launch has the expert cache on by default (M5 C5): its cache-off sizing with QWEN38_EXPERT_CACHE=0
        (2, (), {"QWEN38_EXPERT_CACHE": "0"}, 24),  # 32704: 16 offloaded
        (2, (), {}, 51),  # the default (cache on, seqs 1): 48 - 12 resident = 36 streamed + 2
        (2, ("--max-num-seqs", "2"), {}, 59),  # the default at seqs 2: 48 - 6 = 42 streamed + 2
        (1, (), {}, 68),  # TP1: every layer (49)
        (2, ("--kv-transfer-config", HOST_SWAP % ""), {"QWEN38_EXPERT_CACHE": "0"}, 24 + 32),  # host_gib's default
        (1, ("--kv-transfer-config=" + HOST_SWAP % ',"kv_connector_extra_config":{"host_gib":8}',), {}, 68 + 8),
        (2, ("--kv-transfer-config", HOST_SWAP % ',"kv_connector_extra_config":{"host_gib": 60}'), {"QWEN38_EXPERT_CACHE": "0"}, 24 + 60),
        (2, ("--kv-transfer-config", '{"kv_connector":"OtherConnector"}'), {"QWEN38_EXPERT_CACHE": "0"}, 24),
        (2, ("--kv-transfer-config", HOST_SWAP % ""), {"TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES": str(5 << 30)}, 5),
        (2, ("--max-model-len", "262080"), {}, 31),  # the 262k build: 21 offloaded
        # the 2 x 262k serve: 24 offloaded with the cache off; FIT3: the cache's long seqs-2 layout by default,
        # 48 - 7 resident = 41 streamed + 2
        (2, ("--max-model-len=262080", "--max-num-seqs", "2"), {"QWEN38_EXPERT_CACHE": "0"}, 35),
        (2, ("--max-model-len", "262080", "--max-num-seqs", "2", "--kv-transfer-config", HOST_SWAP % ""),
         {"QWEN38_EXPERT_CACHE": "0"}, 35 + 32),
        (2, ("--max-model-len=262080", "--max-num-seqs", "2"), {}, 57),
        (2, ("--max-model-len", "262080", "--max-num-seqs", "2", "--kv-transfer-config", HOST_SWAP % ""), {}, 57 + 32),
        (2, ("--speculative-config", '{"method": "mtp", "num_speculative_tokens": 4}'), {"QWEN38_EXPERT_CACHE": "0"}, 27),  # MTP: 18 offloaded
        (2, ("--speculative-config", '{"method": "mtp", "num_speculative_tokens": 4}'), {}, 51),  # the default: cache on
        # the M4 launch: 2 x 262k, MTP 4, host swap: 28 offloaded + 2, + host_gib 32 (cache off; FIT3 default: 41 + 2)
        (2, ("--max-model-len", "262080", "--max-num-seqs", "2", "--kv-transfer-config", HOST_SWAP % "",
             "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 4}'), {"QWEN38_EXPERT_CACHE": "0"}, 40 + 32),
        (2, ("--max-model-len", "262080", "--max-num-seqs", "2", "--kv-transfer-config", HOST_SWAP % "",
             "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 4}'), {}, 57 + 32),
        (2, (), {"QWEN38_VLLM_MAX_MODEL_LEN": "262080"}, 31),
    ],
)
def test_the_run_wrapper_pins_the_host_swap_entries_no_device(tp, args, variables, gib) -> None:
    assert _wrapper_pinned(tp, *args, **variables) == gib << 30


_CACHE_VARIABLES = ("QWEN38_EXPERT_CACHE", "QWEN38_RESIDENT_EXPERT_LAYERS")


def _pinned_default(*args: str, mem_total_kib: int | None = None, env: dict | None = None) -> tuple[int, str]:
    import os
    import subprocess
    from pathlib import Path

    script = Path(vllm_adapter.__file__).parent / "qwen38_pinned_cache.sh"
    base = {key: value for key, value in os.environ.items() if key not in _CACHE_VARIABLES}
    environ = {**base, **(env or {})}
    if mem_total_kib is None:
        done = subprocess.run(["bash", str(script), *args], capture_output=True, text=True, check=True, env=environ)
        return int(done.stdout), done.stderr
    # the host-RAM bound: the function with /proc/meminfo's MemTotal replaced
    command = (
        f'source "{script}"; awk() {{ echo {mem_total_kib}; }}; '
        f"qwen38_pinned_cache_bytes {' '.join(args)}"
    )
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=True, env=environ)
    return int(done.stdout), done.stderr


def test_the_pinned_cache_default_covers_the_builds_offloaded_layers_no_device() -> None:
    """W39: the default pins the build's offloaded MoE layers (1.416 GB each) + 2, rounded up to a GiB, + host_gib,
    bounded by half the host RAM; the measured residencies fit under it with the margin (MTP off: q38fn/main
    1c0ad821; MTP 4: 0b4ad575, `offloaded_count` of hybrid_expert_residency)."""

    layer = 4 * 353_894_400
    for (context, seqs, mtp, offloaded) in ((32768, 1, False, 16), (32768, 2, False, 18), (262144, 1, False, 21),
                                            (262144, 2, False, 24), (32768, 1, True, 18), (32768, 2, True, 21),
                                            (262144, 1, True, 23), (262144, 2, True, 28)):
        args = ["--tp", "2", "--context", str(context), "--seqs", str(seqs)] + (["--mtp"] if mtp else [])
        pinned, _ = _pinned_default(*args)
        assert pinned % (1 << 30) == 0 and pinned >= (offloaded + 2) * layer > pinned - (1 << 30)
    assert _pinned_default("--tp", "1", "--context", "32768")[0] == 68 << 30  # 49 + 2 layers
    assert _pinned_default("--tp", "2", "--context", "262144", "--host-gib", "32")[0] == (31 + 32) << 30
    explained = _pinned_default("--tp", "2", "--context", "262144", "--explain")[1]
    assert "21 offloaded layers" in explained
    # the bound: a 64 GiB host gets at most 32 GiB, with a note on stderr
    bounded, note = _pinned_default("2", "262144", "2", "0", "32", mem_total_kib=64 << 20)
    assert bounded == 32 << 30 and "half the host RAM" in note
    assert _pinned_default("2", "32768", "1", "0", "0", mem_total_kib=256 << 20)[0] == 24 << 30


def test_the_pinned_cache_default_counts_the_expert_cache_streamed_layers_no_device() -> None:
    """M5 C3 step 0: with QWEN38_EXPERT_CACHE on, every non-resident backbone layer streams (cached ones included), so
    the default counts 48 less the QWEN38_RESIDENT_EXPERT_LAYERS list (48 without one); cache off, and TP1, keep the
    W39 estimate byte for byte."""

    layer = 4 * 353_894_400
    args = ("--tp", "2", "--context", "32768", "--mtp")
    production = _pinned_default(*args)[0]
    for off in ({}, {"QWEN38_EXPERT_CACHE": ""}, {"QWEN38_EXPERT_CACHE": "off"}, {"QWEN38_EXPERT_CACHE": "0"},
                {"QWEN38_EXPERT_CACHE": "OFF", "QWEN38_RESIDENT_EXPERT_LAYERS": "0,1,2"}):
        assert _pinned_default(*args, env=off)[0] == production == 27 << 30  # 18 offloaded + 2
    resident = "0,1,2,6,7,8,10,11,13,18,22,26"  # the C2 B=1 list: 12 resident, 36 streamed
    pinned, explained = _pinned_default(*args, "--explain", env={"QWEN38_EXPERT_CACHE": "128",
                                                                 "QWEN38_RESIDENT_EXPERT_LAYERS": resident})
    assert pinned == ((38 * layer + (1 << 30) - 1) >> 30) << 30 and "36 offloaded layers" in explained
    ranged = _pinned_default(*args, env={"QWEN38_EXPERT_CACHE": "on", "QWEN38_RESIDENT_EXPERT_LAYERS": "0-2, 6-8"})
    assert ranged[0] == ((44 * layer + (1 << 30) - 1) >> 30) << 30  # 42 streamed + 2
    assert _pinned_default(*args, env={"QWEN38_EXPERT_CACHE": "on"})[0] == ((50 * layer + (1 << 30) - 1) >> 30) << 30
    tp1 = ("--tp", "1", "--context", "32768")
    assert _pinned_default(*tp1, env={"QWEN38_EXPERT_CACHE": "on", "QWEN38_RESIDENT_EXPERT_LAYERS": resident})[0] == (
        _pinned_default(*tp1)[0]
    )


def _cache_gate(tp: str, context: str, seqs: str, env: dict) -> tuple[str, str, str, str, str]:
    """``qwen38_expert_cache_gate`` sourced as the launchers do: (QWEN38_EXPERT_CACHE, the fallback reason, the resident
    list, the warm set -- as the serve's children see them -- and stderr)."""

    import os
    import subprocess
    from pathlib import Path

    script = Path(vllm_adapter.__file__).parent / "qwen38_pinned_cache.sh"
    names = ("QWEN38_EXPERT_CACHE", "QWEN38_EXPERT_CACHE_FALLBACK", "QWEN38_RESIDENT_EXPERT_LAYERS", "QWEN38_EXPERT_CACHE_SETS")
    base = {k: v for k, v in os.environ.items() if k not in names}
    command = (
        f'set -euo pipefail; source "{script}"; qwen38_expert_cache_gate {tp} {context} {seqs}; bash -c \''
        + "; ".join(f'printf "%s\\n" "${{{n}:-}}"' for n in names)
        + "\'"
    )
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=True, env={**base, **env})
    cache, why, resident, warm = done.stdout.split("\n")[:4]
    return cache, why, resident, warm, done.stderr


def test_the_expert_cache_launch_decision_no_device() -> None:
    """M5 C4 / C5: the expert cache is on by default in the validated launches (TP2, --max-model-len <= 32768, 1-2
    seqs) with the per-seqs resident list and the repo warm set, one info line; off by default elsewhere (one info
    line, nothing exported, no warning); QWEN38_EXPERT_CACHE=0 / off is the cache-off launch (nothing at all); an
    explicit request outside the allowlist falls back to off with one warning and the reason (it crashed at start
    before C4), dropping a resident list set with it. The pinned default then follows the decision."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import expert_cache as ec

    warm_file = str(Path(ec.WARM_FILE).resolve())
    # FIT3: 262080 at seqs 2 is validated now (the long layout, test_expert_cache_unvalidated_no_device.py)
    unsupported = (("1", "32704", "1", "TP1"), ("2", "262080", "1", "--max-model-len 262080 at --max-num-seqs 1"),
                   ("2", "262080", "4", "--max-num-seqs 4"), ("2", "32704", "4", "--max-num-seqs 4"),
                   ("4", "32704", "1", "TP4"))
    for seqs in ("1", "2"):
        for context in ("32704", "32768"):
            # the default: on, with the defaults
            cache, why, resident, warm, err = _cache_gate("2", context, seqs, {})
            assert (cache, why, resident) == ("1", "", ec.DEFAULT_RESIDENT[int(seqs)])
            assert str(Path(warm).resolve()) == warm_file
            assert err.count("\n") == 1 and err.startswith("INFO qwen38: expert cache on (the default with TP2")
            assert _cache_gate("2", context, seqs, {"QWEN38_EXPERT_CACHE": ""})[:3] == (cache, why, resident)
            # explicit on: the same defaults; the user's own list and warm set win
            cache, why, resident, warm, err = _cache_gate("2", context, seqs, {"QWEN38_EXPERT_CACHE": "1"})
            assert (cache, why, resident) == ("1", "", ec.DEFAULT_RESIDENT[int(seqs)]) and str(Path(warm).resolve()) == warm_file
            assert err.startswith("INFO qwen38: expert cache on (QWEN38_EXPERT_CACHE=1;")
            mine = {"QWEN38_EXPERT_CACHE": "64", "QWEN38_RESIDENT_EXPERT_LAYERS": "0-3", "QWEN38_EXPERT_CACHE_SETS": "/x.json"}
            assert _cache_gate("2", context, seqs, mine)[:4] == ("64", "", "0-3", "/x.json")
            assert _cache_gate("2", context, seqs, {"QWEN38_RESIDENT_EXPERT_LAYERS": "0-3"})[:3] == ("1", "", "0-3")
            # off: nothing, the user's list kept (the cache-off launch)
            for off in ("0", "off", "OFF", "none"):
                assert _cache_gate("2", context, seqs, {"QWEN38_EXPERT_CACHE": off}) == (off, "", "", "", "")
                assert _cache_gate("2", context, seqs, {"QWEN38_EXPERT_CACHE": off, "QWEN38_RESIDENT_EXPERT_LAYERS": "30"}) == (
                    off, "", "30", "", "")
            assert ec.launch_support(2, int(context), int(seqs)) is None
    on = {"QWEN38_EXPERT_CACHE": "1", "QWEN38_RESIDENT_EXPERT_LAYERS": "0,1,2,7,10,13"}
    for tp, context, seqs, reason in unsupported:
        # the default outside the allowlist: off, one info line, nothing exported
        cache, why, resident, warm, err = _cache_gate(tp, context, seqs, {})
        assert (cache, why, resident, warm) == ("", "", "", "")
        assert err.count("\n") == 1 and err.startswith(f"INFO qwen38: expert cache off for this launch ({reason};")
        assert "WARNING" not in err
        # explicit: the fallback
        cache, why, resident, warm, err = _cache_gate(tp, context, seqs, on)
        assert cache == "off" and f"not supported with {reason} " in why and resident == "" and warm == ""
        assert why.endswith("with its QWEN38_RESIDENT_EXPERT_LAYERS=0,1,2,7,10,13 dropped (the build plans the residency)")
        assert err.count("\n") == 1 and err.startswith("WARNING qwen38: QWEN38_EXPERT_CACHE=1 is not supported")
        python_why = ec.launch_support(int(tp), int(context), int(seqs))
        assert python_why is not None and f"not supported with {reason} " in python_why
        assert _cache_gate(tp, context, seqs, {"QWEN38_EXPERT_CACHE": "0"}) == ("0", "", "", "", "")
    stale = {**on, "QWEN38_EXPERT_CACHE_FALLBACK": "an earlier launch's reason"}  # inherited: dropped
    assert _cache_gate("2", "32704", "2", stale)[:2] == ("1", "")
    cache, why, *_ = _cache_gate("1", "32704", "1", {"QWEN38_EXPERT_CACHE": "on"})  # no resident list: nothing to drop
    assert cache == "off" and why.endswith("the expert cache is off for this launch")
    # the shell's defaults are the chain's
    script = Path(vllm_adapter.__file__).parent / "qwen38_pinned_cache.sh"
    import subprocess

    shown = subprocess.run(
        ["bash", "-c", f'source "{script}"; printf "%s\\n%s\\n%s\\n%s\\n%s\\n%s" "$QWEN38_EXPERT_CACHE_RESIDENT_1" '
                       '"$QWEN38_EXPERT_CACHE_RESIDENT_2" "$QWEN38_EXPERT_CACHE_WARM_FILE" "$QWEN38_EXPERT_CACHE_TP" '
                       '"$QWEN38_EXPERT_CACHE_MAX_CONTEXT" "$QWEN38_EXPERT_CACHE_MAX_SEQS"'],
        capture_output=True, text=True, check=True,
    ).stdout.split("\n")
    assert shown[:2] == [ec.DEFAULT_RESIDENT[1], ec.DEFAULT_RESIDENT[2]] and str(Path(shown[2]).resolve()) == warm_file
    assert [int(x) for x in shown[3:6]] == [ec.SUPPORTED_TP, ec.SUPPORTED_MAX_CONTEXT, ec.SUPPORTED_MAX_SEQS]
    # the pinned default after the gate: the 262k launch counts the cache-off build (default and explicit alike); the
    # default-on 32k launch counts the default list's streamed layers; =0 is the cache-off build
    import os

    base = {k: v for k, v in os.environ.items() if k not in (*_CACHE_VARIABLES, "QWEN38_EXPERT_CACHE_SETS")}

    def gated(env, context, seqs):
        return int(subprocess.run(
            ["bash", "-c", f'source "{script}"; qwen38_expert_cache_gate 2 {context} {seqs} 2>/dev/null; '
                           f"qwen38_pinned_cache_bytes 2 {context} {seqs} 1 0"],
            capture_output=True, text=True, check=True, env={**base, **env},
        ).stdout)

    off_262k = _pinned_default("--tp", "2", "--context", "262080", "--mtp")[0]
    assert gated(on, 262080, 1) == gated({}, 262080, 1) == off_262k
    assert gated({"QWEN38_EXPERT_CACHE": "0"}, 32704, 1) == _pinned_default("--tp", "2", "--context", "32704", "--mtp")[0]
    layer = 4 * 353_894_400
    assert gated({}, 32704, 1) == ((38 * layer + (1 << 30) - 1) >> 30) << 30  # 36 streamed + 2
    assert gated({}, 32704, 2) == (((42 + 2) * layer + (1 << 30) - 1) >> 30) << 30


# -- the device's save queue (ttnn faked: the calls in order) -------------------------------------------------------


def _queue_device(monkeypatch):
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import swap_blocks

    calls = []
    events = iter(range(1000))
    monkeypatch.setattr(ttnn, "record_event", lambda mesh, cq: (calls.append(("record", cq)), f"e{next(events)}")[1])
    monkeypatch.setattr(ttnn, "wait_for_event", lambda cq, event: calls.append(("wait", cq, event)))
    monkeypatch.setattr(ttnn, "event_synchronize", lambda event: calls.append(("sync", event)))
    monkeypatch.setattr(
        ttnn, "copy_device_to_host_tensor", lambda src, dst, blocking, cq_id: calls.append(("d2h", cq_id, blocking))
    )
    monkeypatch.setattr(
        swap_blocks, "transfer_blocks", lambda jobs, page_size: calls.append(("gather", jobs[0].src_block))
    )
    monkeypatch.setattr(swap, "_host_like", lambda tensor: object())
    device = swap.Qwen38SwapDevice.__new__(swap.Qwen38SwapDevice)
    for name, value in dict(
        mesh=None, page_size=PAGE, pools=(SimpleNamespace(kv=0, index=0),), staging=SimpleNamespace(kv=1, index=1),
        host_blocks={}, host_states={}, spare_blocks=[], spare_states=[], queue=[], pending=[], settled=[],
        staging_free=None, images_free=None, blocks_per_step=1, stats={},
    ).items():
        setattr(device, name, value)
    return device, calls


def test_the_save_queue_runs_urgent_copies_first_and_one_more_a_step_no_device(monkeypatch) -> None:
    device, calls = _queue_device(monkeypatch)
    device.save_blocks([(10, 1), (11, 2), (12, 3), (13, 4)])
    assert device.queued() == [10, 11, 12, 13] and calls == []
    # block 3 is handed out this step: copied before the forward, with one more of the rest
    assert device.pump(reused=[3]) == 2
    assert [c for c in calls if c[0] == "gather"] == [("gather", 3), ("gather", 1)]
    assert {c[1] for c in calls if c[0] == "d2h"} == {swap.SAVE_CQ} and not any(c[2] for c in calls if c[0] == "d2h")
    # the second gather waited on the device for the first one's host copy
    second = [k for k, c in enumerate(calls) if c[0] == "gather"][1]
    assert calls[second - 1][0:2] == ("wait", 0)
    assert device.queued() == [11, 13]
    # a load needs entry 13: copied and settled on the host now
    calls.clear()
    assert device.pump(needed=[13]) == 2
    assert ("gather", 4) in calls and calls[-1][0] == "sync"
    assert sorted(device.wait()) == [("block", 10), ("block", 11), ("block", 12), ("block", 13)]
    assert device.queued() == []
    # freeing a queued entry drops its copy
    device.save_blocks([(14, 5)])
    device.free([14], states=False)
    assert device.queued() == [] and device.pump(idle=True) == 0


# -- MTP: the pass settled at the saved position --------------------------------------------------------------------


def test_an_mtp_conversation_swapped_out_comes_back_with_the_never_swapped_tokens_no_device(monkeypatch) -> None:
    """B=1 MTP: the request ends with its last pass uncommitted and vLLM's tokens cut mid-pass (max_tokens); the save
    at all but the last token settles the pass there (the rest rolled back, the drafts dropped), another conversation
    takes the chain, and the next turn restored from the host decodes the never-swapped run's tokens."""

    from models.demos.blackhole.qwen38_flash_next.tests import test_qwen38_vllm_mtp_no_device as mtp_tests
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter

    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: mtp_tests.plugin_spec)

    def with_table(adapter, ids, *, sampling_params=None):
        return adapter.prefill_forward(
            tokens=torch.tensor([list(ids)], dtype=torch.int64),
            start_pos=[0],
            prompt_lens=[len(ids)],
            page_table=table(blocks_for(len(ids) + 64, 1)),
            kv_cache=[],
            enable_trace=False,
            empty_slots=[0],
            sampling_params=sampling_params,
        )

    monkeypatch.setattr(mtp_tests, "prefill", with_table)
    monkeypatch.setattr(swap, "set_chain_position", lambda chain_, gdn, ple, position: None)
    adapter, chain = mtp_tests.make_mtp_adapter()
    chain.built_target = SimpleNamespace(model=SimpleNamespace(paged_chain=FakePaged()))
    device = FakeSwapDevice(chain)
    backend = swap.Qwen38VLLMSwap(adapter, device, batched=False)
    adapter.attach_kv_swap(backend)
    current = {"req": None}
    backend.bind(lambda req_id: 0 if req_id == current["req"] else None)
    loop = mtp_tests.PluginLoop(adapter)

    turn1 = prompt(300, seed=1)
    current["req"] = "A"
    out1 = loop.request(turn1, 30)
    assert out1 == mtp_tests.reference(turn1, 30)
    driver = adapter.mtp
    assert driver.run is not None  # the last pass waits for the next prompt's settle
    history = turn1 + out1
    position = len(history) - 1
    crc = swap.token_checksum(history[:position])
    # not the request's tokens: nothing runs, the pass stays pending
    assert not backend.save_request_state("A", 2, position=position, token_crc=crc ^ 1, reason="finished")
    assert driver.run is not None
    assert backend.save_request_state("A", 2, position=position, token_crc=crc, reason="finished")
    assert driver.run is None and chain.inputs == history[:position] and chain.pending is None
    assert backend.take_reports()["points"][0][1]["position"] == position
    backend.forget("A")

    current["req"] = "B"
    other = prompt(200, seed=2)
    assert loop.request(other, 12) == mtp_tests.reference(other, 12)
    backend.forget("B")

    turn2 = history + prompt(20, seed=3)
    backend.stage("A2", load=load_of(device, 2))
    current["req"] = "A2"
    out2 = loop.request(turn2, 25)
    record = adapter.sequence.last_prefill
    assert (record.reuse, record.prefix_reused) == ("swap-extends", position)
    assert out2 == mtp_tests.reference(turn2, 25)

    # never swapped: the same tokens through the resident reuse (the next prompt settles the pass)
    plain, _ = mtp_tests.make_mtp_adapter()
    plain_loop = mtp_tests.PluginLoop(plain)
    assert plain_loop.request(turn1, 30) == out1
    assert plain_loop.request(turn2, 25) == out2
    assert plain.sequence.last_prefill.reuse == "extends"


def test_a_preempted_mtp_lane_is_saved_settled_at_its_computed_tokens_no_device(monkeypatch) -> None:
    """Batched MTP: a preempted lane's last pass is settled at vLLM's computed tokens and the lane's own state is the
    point (``mtp_lane_jobs``); a lane waiting on a host-sampled half pass, or another request's tokens, is not saved."""

    from models.demos.blackhole.qwen38_flash_next.tests import test_qwen38_vllm_mtp_batch_no_device as batch_tests
    from models.demos.blackhole.qwen38_flash_next.tests import test_qwen38_vllm_mtp_no_device as mtp_tests
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch

    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: mtp_tests.plugin_spec)
    monkeypatch.setattr(mtp_batch, "spec_types", lambda: mtp_tests.plugin_spec)
    adapter, chain, ext = batch_tests.make_adapter(2)
    saved = {}

    class LaneDevice(FakeSwapDevice):
        lane_ext = SimpleNamespace(
            lane=lambda index: SimpleNamespace(
                index=index,
                chain=ext.items[index].chain,
                state=SimpleNamespace(position=SimpleNamespace(read=lambda: len(ext.items[index].chain.inputs))),
            )
        )

        def mtp_lane_jobs(self, lane, phase):
            assert phase == len(lane.chain.inputs) % 4 and lane.chain.pending is None
            return ("mtp-lane", lane.index, list(lane.chain.inputs))

        def save_state(self, point, jobs):
            saved[point.entry] = (point, jobs)

    backend = swap.Qwen38VLLMSwap(adapter, LaneDevice(chain), batched=True)
    adapter.attach_kv_swap(backend)
    slots = {}
    backend.bind(slots.get)
    loop = batch_tests.BatchLoop(adapter)
    a, b = prompt(120, seed=4), prompt(90, seed=5)
    loop.add("a", a, 40)
    loop.add("b", b, 40)
    slots.update(a=loop.requests["a"]["slot"], b=loop.requests["b"]["slot"])
    for _ in range(4):
        loop.step()
    request = loop.requests["a"]
    lane = adapter.lanes.lane_of(request["slot"])
    driver = adapter.lanes.owners[lane].driver
    assert driver.run is not None and driver.offered is not None  # mid-loop: drafts offered for the next pass
    history = a + request["out"]
    position = len(history) - 1  # vLLM's computed tokens
    crc = swap.token_checksum(history[:position])
    assert not backend.save_request_state("a", 7, position=position, token_crc=crc ^ 1, reason="preempted")
    assert driver.run is not None
    assert backend.save_request_state("a", 7, position=position, token_crc=crc, reason="preempted")
    point, jobs = saved[7]
    assert jobs == ("mtp-lane", lane, history[:position])
    assert (point.position, point.scope, point.kind) == (position, "a", "extends")
    assert driver.run is None and driver.offered is None
    # the other lane decodes on, its tokens the request's alone
    adapter.release_request(request["slot"])
    del loop.requests["a"]
    assert loop.run()["b"] == batch_tests.alone(b, 40)
