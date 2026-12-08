# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CPU BF4 MoE (``cpu/``): tile map vs the port's packer, kernel vs the fp32 ``tt/moe.py`` oracle on synthetic and
real (checkpoint-packed) BF4 group shards, determinism, API contracts.

The real-layer tests need the checkpoint (``QWEN38_CHECKPOINT``) and packed layers 0 and 47 in the T4 group-cache
file format under ``QWEN38_CPU_MOE_FIXTURES`` (default ``/data/models/qwen38-cache/t5-fixtures``, made by
``python -m models.demos.blackhole.qwen38_flash_next.cpu.fixtures``); they skip otherwise.
"""

import mmap
import os
import threading
import time
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.cpu import moe as moe_module

from models.demos.blackhole.qwen38_flash_next.cpu import cache_format
from models.demos.blackhole.qwen38_flash_next.cpu.moe import DEFAULT_W2_MERGE, Qwen38CpuMoE, kernel_tile_map
from models.demos.blackhole.qwen38_flash_next.cpu.reference import (
    bf4_oracle_routed,
    expert_from_group_shards,
    packer_tile_luts,
    routed_float64,
)
from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38ExpertWeights

W01_BYTES, W2_BYTES = cache_format.GROUP_BYTES["w0_w1"], cache_format.GROUP_BYTES["w2"]
W01_RUN, W2_RUN = 230_400, 115_200
FIXTURES = Path(os.environ.get("QWEN38_CPU_MOE_FIXTURES", "/data/models/qwen38-cache/t5-fixtures"))
REAL_LAYERS = (0, 47)


@pytest.fixture(scope="module")
def luts():
    return packer_tile_luts(8)


def _routing(generator, rows, *, shared=0):
    """Distinct top-10 experts per row; with ``shared``, every row repeats row 0's first ``shared`` experts
    (consecutive tokens sharing experts, MTP verify-like)."""

    first = torch.randperm(512, generator=generator)[:10]
    indices = [first]
    for _ in range(rows - 1):
        keep = first[:shared]
        rest = torch.randperm(512, generator=generator)
        rest = rest[~torch.isin(rest, keep)][: 10 - shared]
        indices.append(torch.cat([keep, rest]))
    scores = torch.rand(rows, 10, generator=generator) + 0.05
    return torch.stack(indices), scores / scores.sum(1, keepdim=True)


def _error(out, ref):
    out, ref = out.double(), ref.double()
    return ((out - ref).abs().max() / ref.abs().max()).item(), ((out - ref).norm() / ref.norm()).item()


# Kernel vs the fp32 oracle: both carry fp32 rounding (each ~5e-7 of the norm vs float64 on these shapes).
MAX_REL, NORM_REL = 3e-6, 2e-6


def _check(out, x, idx, sc, expert, label=""):
    """The kernel against the fp32 ``tt/moe.py`` oracle, and against float64 no worse than that oracle (+10%)."""

    ref32 = bf4_oracle_routed(x, idx, sc, expert)
    max_rel, norm_rel = _error(out, ref32)
    assert max_rel < MAX_REL and norm_rel < NORM_REL, (label, max_rel, norm_rel)
    ref64 = routed_float64(x, idx, sc, expert)
    kernel64, oracle64 = _error(out, ref64)[1], _error(ref32, ref64)[1]
    assert kernel64 <= 1.1 * oracle64 + 1e-7, (label, kernel64, oracle64)


def test_kernel_tile_map_matches_packer(luts):
    for name in ("w0_w1", "w2"):
        assert torch.equal(kernel_tile_map(name), luts[name]), name


# -- synthetic shards ----------------------------------------------------------------------------------------------


class _SyntheticLayer:
    """Zeroed full-size group shards with random valid Bfp4_b bytes in the runs of the experts that get used."""

    def __init__(self, seed):
        self.generator = torch.Generator().manual_seed(seed)
        self.w01 = [torch.zeros(W01_BYTES, dtype=torch.uint8) for _ in range(4)]
        self.w2 = [torch.zeros(W2_BYTES, dtype=torch.uint8) for _ in range(4)]
        self.filled = set()

    def fill(self, experts):
        for e in {int(x) for x in experts.flatten()} - self.filled:
            g, l = divmod(e, 128)
            for shard, run in ((self.w01[g], W01_RUN), (self.w2[g], W2_RUN)):
                for b in range(8):
                    start = (b * 128 + l) * run
                    tiles = torch.randint(0, 256, (run // 576, 576), dtype=torch.uint8, generator=self.generator)
                    tiles[:, :64] = torch.randint(115, 125, (run // 576, 64), dtype=torch.uint8, generator=self.generator)
                    shard[start : start + run] = tiles.reshape(-1)
            self.filled.add(e)

    def pointers(self):
        return ([t.data_ptr() for t in self.w01], [t.data_ptr() for t in self.w2])


@pytest.fixture(scope="module")
def synthetic():
    return _SyntheticLayer(seed=5)


@pytest.mark.parametrize("rows", [1, 5, 32, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_synthetic_matches_oracle(synthetic, luts, rows, dtype):
    generator = torch.Generator().manual_seed(rows)
    indices, scores = _routing(generator, rows, shared=5)
    synthetic.fill(indices)
    hidden = torch.randn(rows, 2560, generator=generator).to(dtype)
    decoded = {}

    def expert(e):
        if e not in decoded:
            g, l = divmod(e, 128)
            decoded[e] = expert_from_group_shards(synthetic.w01[g], synthetic.w2[g], l, luts)
        return decoded[e]

    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=8) as cpu:
        out = cpu.routed(0, hidden, indices, scores)
    _check(out, hidden, indices, scores, expert, f"R={rows} {dtype}")


def test_duplicate_expert_in_a_row_is_summed(synthetic):
    """Real top-k rows are distinct; a repeated expert in a row is summed over its slots, like the oracle."""

    generator = torch.Generator().manual_seed(21)
    indices, scores = _routing(generator, 32, shared=10)
    indices[:, 9] = indices[:, 0]  # every row lists expert indices[0, 0] twice: 64 pairs for one expert
    synthetic.fill(indices)
    hidden = torch.randn(32, 2560, generator=generator)
    merged_scores = scores.clone()
    merged_scores[:, 0] += merged_scores[:, 9]
    merged_scores[:, 9] = 0
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=4) as cpu:
        out = cpu.routed(0, hidden, indices, scores)
        merged = cpu.routed(0, hidden, indices, merged_scores)
    max_rel, _ = _error(out, merged)
    assert max_rel < 1e-6


def test_deterministic_across_threads_and_inputs(synthetic):
    generator = torch.Generator().manual_seed(11)
    indices, scores = _routing(generator, 7, shared=4)
    synthetic.fill(indices)
    hidden = torch.randn(7, 2560, generator=generator).to(torch.bfloat16)
    outs = []
    for threads in (1, 3, 16):
        with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=threads, spin_us=0) as cpu:
            outs.append(cpu.routed(0, hidden, indices, scores))
            outs.append(cpu.routed(0, hidden.float(), indices.to(torch.int32), scores))  # bf16 == its fp32 value
            out = torch.empty(7, 2560)
            assert cpu.routed(0, hidden, indices.to(torch.int16), scores, out=out) is out
            outs.append(out)
    for other in outs[1:]:
        assert torch.equal(outs[0], other)
    # rows are independent: a row's result does not depend on the other rows of the call
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=4) as cpu:
        single = cpu.routed(0, hidden[3:4], indices[3:4], scores[3:4])
    assert torch.equal(single[0], outs[0][3])


def _skewed_routing(generator, rows, sigma=2.0):
    """Prefill-like routing: per-call lognormal expert popularity, so a few experts get many of the rows (128 rows:
    ~230 distinct experts, the most popular one in most rows) and many get one or two."""

    weights = torch.exp(torch.randn(512, generator=generator) * sigma)
    indices = torch.stack([torch.multinomial(weights, 10, replacement=False, generator=generator) for _ in range(rows)])
    scores = torch.rand(rows, 10, generator=generator) + 0.05
    return indices, scores / scores.sum(1, keepdim=True)


def test_rows_are_bitwise_independent_of_blocking_order_and_splitting(synthetic):
    """Multi-row calls (prefill chunks): every row's result is bitwise the same whatever the rows per register-blocked
    pass (1..12), the unit order, merged or split down units, the thread count, and whether R > 128 is split into several kernel calls; and equal
    to that row computed alone (the decode path)."""

    generator = torch.Generator().manual_seed(31)
    rows = 300  # 128 + 128 + 44 rows: three kernel calls
    indices, scores = _skewed_routing(generator, rows)
    indices[7, 3] = indices[7, 8]  # a duplicated slot as well
    synthetic.fill(indices)
    hidden = torch.randn(rows, 2560, generator=generator).to(torch.bfloat16)
    outs = []
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=12) as cpu:
        try:
            for row_block, order, merge in ((12, -1, 64), (3, 0, 0), (5, 1, 1), (8, 2, 0), (1, 2, 1), (12, 2, 64)):
                cpu.set_row_block(row_block)
                cpu.set_order(order)
                cpu.set_w2_merge(merge)
                outs.append(cpu.routed(0, hidden, indices, scores))
            cpu.set_row_block(12)
            cpu.set_order(-1)
            cpu.set_w2_merge(DEFAULT_W2_MERGE)
            pieces = torch.cat([cpu.routed(0, hidden[s : s + 37], indices[s : s + 37], scores[s : s + 37]) for s in range(0, rows, 37)])
            singles = {r: cpu.routed(0, hidden[r : r + 1], indices[r : r + 1], scores[r : r + 1]) for r in (0, 7, 128, 299)}
        finally:
            cpu.set_row_block(12)
            cpu.set_order(-1)
            cpu.set_w2_merge(DEFAULT_W2_MERGE)
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=3) as cpu:
        outs.append(cpu.routed(0, hidden[:128], indices[:128], scores[:128]))
    for other in outs[1:-1]:
        assert torch.equal(outs[0], other)
    assert torch.equal(outs[0][:128], outs[-1])
    assert torch.equal(outs[0], pieces)
    for r, single in singles.items():
        assert torch.equal(outs[0][r], single[0]), r


@pytest.mark.parametrize("rows", [128, 200])
def test_synthetic_prefill_rows_match_oracle(synthetic, luts, rows):
    """Skewed prefill-like routing (experts with 1 to ~100 rows in one call), fp32 hidden, vs the fp32 oracle."""

    generator = torch.Generator().manual_seed(40 + rows)
    indices, scores = _skewed_routing(generator, rows)
    synthetic.fill(indices)
    hidden = torch.randn(rows, 2560, generator=generator)
    decoded = {}

    def expert(e):
        if e not in decoded:
            g, l = divmod(e, 128)
            decoded[e] = expert_from_group_shards(synthetic.w01[g], synthetic.w2[g], l, luts)
        return decoded[e]

    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=8) as cpu:
        out = cpu.routed(0, hidden, indices, scores)
    _check(out, hidden, indices, scores, expert, f"prefill R={rows}")


def _pair_buffers(layer):
    """U16: the synthetic groups regrouped into pair shards (pair p bank b = [group 2p bank b | group 2p+1 bank b]),
    and each group's pointer for the kernel's 256-expert bank stride (group 2p+1 starts 128 runs into its pair)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4_pair_pack import interleave_groups_into

    buffers, pointers = [], ([], [])
    for side, (groups, run) in enumerate(((layer.w01, W01_RUN), (layer.w2, W2_RUN))):
        for pair in range(2):
            buffer = torch.empty(2 * groups[0].numel(), dtype=torch.uint8)
            interleave_groups_into(buffer, torch.cat(groups[2 * pair : 2 * pair + 2]), ring_size=8, count=2)
            buffers.append(buffer)
            pointers[side].extend([buffer.data_ptr(), buffer.data_ptr() + 128 * run])
    return buffers, pointers


@pytest.mark.parametrize("rows", [1, 5, 32, 128, 300])
def test_pair_layout_is_bitwise_the_group_layout(synthetic, rows):
    """The same experts read from pair shards (bank stride 256 expert runs) give bitwise the group shards' result, for
    decode and prefill-like rows and every unit order / W2 merge mode."""

    generator = torch.Generator().manual_seed(160 + rows)
    indices, scores = _skewed_routing(generator, rows) if rows > 32 else _routing(generator, rows, shared=3)
    synthetic.fill(indices)
    hidden = torch.randn(rows, 2560, generator=generator).to(torch.bfloat16)
    buffers, pointers = _pair_buffers(synthetic)
    outs = {}
    for label, layer_pointers, bank_experts in (("groups", synthetic.pointers(), 128), ("pairs", pointers, 256)):
        with Qwen38CpuMoE.from_pointers([layer_pointers], threads=6, bank_experts=bank_experts) as cpu:
            try:
                results = []
                for order, merge in ((-1, 64), (1, 0), (2, 1)):
                    cpu.set_order(order)
                    cpu.set_w2_merge(merge)
                    results.append(cpu.routed(0, hidden, indices, scores))
            finally:
                cpu.set_order(-1)
                cpu.set_w2_merge(DEFAULT_W2_MERGE)
        outs[label] = results
    for group_out, pair_out in zip(outs["groups"], outs["pairs"]):
        assert torch.equal(group_out, pair_out)
    with pytest.raises(RuntimeError):  # allow-pytest.raises: only the two layouts' strides exist
        Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=1, bank_experts=192)
    del buffers


@pytest.fixture(scope="module")
def zero_layer():
    """Full-size group shards of lazily mapped zero pages (cheap): for lifecycle tests where values don't matter."""

    import numpy as np

    maps = [mmap.mmap(-1, W01_BYTES) for _ in range(4)] + [mmap.mmap(-1, W2_BYTES) for _ in range(4)]
    ptrs = [np.frombuffer(m, dtype=np.uint8).ctypes.data for m in maps]
    yield (ptrs[:4], ptrs[4:])
    del ptrs
    for m in maps:
        m.close()


def test_close_races_late_workers_stress(zero_layer):
    """create / call / close loops with sleeping workers (spin 0: every call wakes them, some only after the call is
    done) under a background torch load. Before the fix a late worker read the engine's thread pool after
    ``close()`` had started freeing it and segfaulted within ~100 iterations on a busy machine."""

    stop = threading.Event()

    def load():  # torch releases the GIL inside mm: keeps the CPUs busy so worker wake-ups land late
        a = torch.randn(512, 512)
        while not stop.is_set():
            torch.mm(a, a)

    loader = threading.Thread(target=load, daemon=True)
    loader.start()
    hidden, out = torch.randn(1, 2560), torch.empty(1, 2560)
    generator = torch.Generator().manual_seed(9)
    counts = (2, 5, 16, max(2, (os.cpu_count() or 8) - 1))
    deadline = time.monotonic() + 4.0
    iterations = 0
    try:
        while time.monotonic() < deadline or iterations < 40:
            cpu = Qwen38CpuMoE.from_pointers([zero_layer], threads=counts[iterations % 4], spin_us=(0.0, 3.0)[iterations % 2])
            for _ in range(1 + iterations % 3):
                indices, scores = _routing(generator, 1)
                cpu.routed(0, hidden, indices, scores, out=out)
            if iterations % 3 == 0:
                cpu.wake()
            cpu.close()
            cpu.close()  # idempotent
            iterations += 1
    finally:
        stop.set()
        loader.join()
    assert iterations >= 40


def test_close_while_another_thread_calls(zero_layer):
    """close() from one thread waits for a routed() running in another; later calls raise instead of crashing."""

    cpu = Qwen38CpuMoE.from_pointers([zero_layer], threads=8, spin_us=0)
    hidden = torch.randn(4, 2560)
    errors, done = [], threading.Event()

    def caller():
        generator = torch.Generator().manual_seed(1)
        while True:
            indices, scores = _routing(generator, 4)
            try:
                cpu.routed(0, hidden, indices, scores)
            except RuntimeError as error:
                errors.append(error)
                break
        done.set()

    thread = threading.Thread(target=caller)
    thread.start()
    time.sleep(0.2)
    cpu.close()
    thread.join(timeout=10)
    assert done.is_set() and errors and "closed" in str(errors[0])
    assert cpu.closed
    with pytest.raises(RuntimeError, match="closed"):
        cpu.wake()
    with pytest.raises(RuntimeError, match="closed"):
        _ = cpu.threads


READBACK_WIDTH = 2592  # ttnn/moe.py HOST_ROUTED_READBACK_WIDTH (HIDDEN + one tile of 32)


def _readback(hidden, indices, scores, generator):
    """A host-routed readback as the device packs it (ttnn/moe.py): [rows, 2592] 16-bit words, hidden bf16 bits, the
    scores' bf16 bits, the expert ids, then padding (random here: the kernel must not read it)."""

    rows = hidden.shape[0]
    bits = torch.randint(-(2**15), 2**15, (rows, READBACK_WIDTH), dtype=torch.int32, generator=generator).to(torch.int16)
    bits[:, :2560] = hidden.to(torch.bfloat16).view(torch.int16)
    bits[:, 2560:2570] = scores.to(torch.bfloat16).view(torch.int16)
    bits[:, 2570:2580] = indices.to(torch.int16)
    return bits


def _unpack(bits, rows):
    """ttnn/moe.py ``unpack_host_routed_readback`` (kept torch-only here: this suite imports no ttnn)."""

    bits = bits.reshape(rows, READBACK_WIDTH).view(torch.int16)
    hidden = bits[:, :2560].contiguous().view(torch.bfloat16)
    scores = bits[:, 2560:2570].contiguous().view(torch.bfloat16)
    indices = bits[:, 2570:2580].to(torch.int64) & 0xFFFF
    return hidden, indices, scores


@pytest.mark.parametrize("rows", [1, 2, 5, 32, 128, 300])
def test_packed_readback_is_bitwise_the_unpacked_call(synthetic, rows):
    """D11: ``routed_packed`` on the readback's bits (strided hidden / scores / uint16 ids, padding ignored) gives
    bitwise ``routed`` on the unpacked tensors, for decode / MTP / prefill row counts (300: three kernel calls), every
    W2 merge mode and unit order, int16 / uint16 bits and the staged [1, 1, rows, 2592] view."""

    generator = torch.Generator().manual_seed(170 + rows)
    indices, scores = _skewed_routing(generator, rows) if rows > 32 else _routing(generator, rows, shared=2)
    if rows >= 5:
        indices[3, 4] = 511  # the top expert id (uint16 path)
        indices[4, 2] = indices[4, 6]  # a duplicated slot
    synthetic.fill(indices)
    hidden = torch.randn(rows, 2560, generator=generator)
    bits = _readback(hidden, indices, scores, generator)
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=7) as cpu:
        try:
            for order, merge in ((-1, DEFAULT_W2_MERGE), (0, 0), (1, 64), (2, 1)):
                cpu.set_order(order)
                cpu.set_w2_merge(merge)
                ref = cpu.routed(0, *_unpack(bits, rows))
                for view in (bits, bits.view(torch.uint16), bits.view(1, 1, rows, READBACK_WIDTH)):
                    out = torch.full((rows, 2560), float("nan"))
                    assert cpu.routed_packed(0, view, out) is out
                    assert torch.equal(out, ref), (order, merge, view.dtype, tuple(view.shape))
        finally:
            cpu.set_order(-1)
            cpu.set_w2_merge(DEFAULT_W2_MERGE)


@pytest.mark.parametrize("rows", [1, 2, 5, 40])
def test_idle_caller_is_bitwise_the_working_caller(synthetic, rows):
    """D13: a call the caller only waits for (``set_caller_idle_rows``: decode-size calls by default) gives the same
    bits as one it works on, through both entry points; 1 thread (the caller alone) always works."""

    generator = torch.Generator().manual_seed(270 + rows)
    indices, scores = _routing(generator, rows, shared=2)
    synthetic.fill(indices)
    hidden = torch.randn(rows, 2560, generator=generator)
    bits = _readback(hidden, indices, scores, generator)
    assert moe_module.DEFAULT_CALLER_IDLE_ROWS == 10  # D43 (D13: 2)
    for threads in (1, 5):
        with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=threads) as cpu:
            try:
                results = []
                for idle in (0, rows, 128):
                    cpu.set_caller_idle_rows(idle)
                    out = torch.full((rows, 2560), float("nan"))
                    results.append((cpu.routed(0, *_unpack(bits, rows)), cpu.routed_packed(0, bits, out).clone()))
                ref = results[0][0]
                assert all(torch.equal(a, ref) and torch.equal(b, ref) for a, b in results)
            finally:
                cpu.set_caller_idle_rows(moe_module.DEFAULT_CALLER_IDLE_ROWS)


@pytest.mark.parametrize("threads", [1, 5])
@pytest.mark.parametrize("rows", [1, 2, 5, 10, 11])
def test_packed_during_runs_while_the_workers_compute(synthetic, rows, threads):
    """D13: ``routed_packed(..., during=)`` calls ``during`` once while the workers compute an idle-caller call (the
    async start + finish), never for other calls (rows > the idle bound, or the caller alone), and gives the same bits;
    an exception in ``during`` still waits for the call (the next call is correct)."""

    generator = torch.Generator().manual_seed(370 + rows)
    indices, scores = _routing(generator, rows, shared=2)
    synthetic.fill(indices)
    bits = _readback(torch.randn(rows, 2560, generator=generator), indices, scores, generator)
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=threads) as cpu:
        ref = cpu.routed_packed(0, bits, torch.empty(rows, 2560)).clone()
        calls = []
        out = torch.full((rows, 2560), float("nan"))
        assert cpu.routed_packed(0, bits, out, during=lambda: calls.append(1)) is out
        assert torch.equal(out, ref)
        assert calls == ([1] if threads > 1 and rows <= moe_module.DEFAULT_CALLER_IDLE_ROWS else [])
        if calls:

            def fail():
                raise RuntimeError("during failed")

            with pytest.raises(RuntimeError, match="during failed"):  # allow-pytest.raises: propagated after the wait
                cpu.routed_packed(0, bits, torch.empty(rows, 2560), during=fail)
            again = cpu.routed_packed(0, bits, torch.empty(rows, 2560), during=lambda: None)
            assert torch.equal(again, ref)


def test_packed_readback_contracts(synthetic):
    generator = torch.Generator().manual_seed(9)
    indices, scores = _routing(generator, 2)
    synthetic.fill(indices)
    bits = _readback(torch.randn(2, 2560, generator=generator), indices, scores, generator)
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=2) as cpu:
        out = torch.empty(2, 2560)
        bad = bits.clone()
        bad[1, 2575] = 512
        with pytest.raises(ValueError, match="outside"):  # allow-pytest.raises: the kernel's index check
            cpu.routed_packed(0, bad, out)
        with pytest.raises(ValueError, match="width"):  # allow-pytest.raises: a row too narrow for the layout
            cpu.routed_packed(0, bits[:, :2575].contiguous(), torch.empty(2, 2560))
        with pytest.raises(ValueError):  # allow-pytest.raises: a strided view
            cpu.routed_packed(0, bits[:, :2580], out)
        with pytest.raises(ValueError):  # allow-pytest.raises: a 32-bit tensor
            cpu.routed_packed(0, bits.to(torch.int32), out)
        with pytest.raises(ValueError):  # allow-pytest.raises: out of the wrong size
            cpu.routed_packed(0, bits, torch.empty(1, 2560))
        with pytest.raises(KeyError):  # allow-pytest.raises: an unmapped layer
            cpu.routed_packed(3, bits, out)
        assert cpu.routed_packed(0, bits[:0], torch.empty(0, 2560)).shape == (0, 2560)
    with pytest.raises(RuntimeError, match="closed"):  # allow-pytest.raises: use after close
        cpu.routed_packed(0, bits, out)


def test_api_contracts(synthetic):
    generator = torch.Generator().manual_seed(3)
    indices, scores = _routing(generator, 2)
    synthetic.fill(indices)
    hidden = torch.randn(2, 2560)
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=2) as cpu:
        assert cpu.threads == 2
        assert cpu.routed(0, hidden[:0], indices[:0], scores[:0]).shape == (0, 2560)
        with pytest.raises(KeyError):
            cpu.routed(1, hidden, indices, scores)
        with pytest.raises(ValueError, match="outside"):
            cpu.routed(0, hidden, torch.full((2, 10), 512), scores)
        with pytest.raises(ValueError):
            cpu.routed(0, hidden[:, :2559], indices, scores)
        with pytest.raises(TypeError):
            cpu.routed(0, hidden.half(), indices, scores)
        with pytest.raises(ValueError, match="out must be"):
            cpu.routed(0, hidden, indices, scores, out=torch.empty(2, 2560, dtype=torch.bfloat16))
        cpu.wake()
        # strided inputs are accepted (made contiguous)
        wide = torch.randn(2, 5120)[:, ::2]
        assert torch.equal(cpu.routed(0, wide, indices, scores), cpu.routed(0, wide.contiguous(), indices, scores))


# -- real layers (checkpoint + fixtures) ---------------------------------------------------------------------------


def _fixture_root():
    if not (FIXTURES / "backbone" / f"layer-{REAL_LAYERS[-1]:02d}" / "w2.tensorbin").exists():
        pytest.skip(f"no BF4 fixtures under {FIXTURES} (python -m models.demos.blackhole.qwen38_flash_next.cpu.fixtures)")
    return FIXTURES


def test_cache_format_reads_group_tensorbins():
    root = _fixture_root()
    shards = cache_format.resolve_layer(root, 0)
    for name, refs in (("w0_w1", shards.w0_w1), ("w2", shards.w2)):
        header = cache_format.read_tensorbin_header(refs[0].path)
        assert header.dtype == cache_format.DTYPE_BFLOAT4_B
        assert header.shape == cache_format.GROUP_SHAPES[name]
        assert len(header.shards) == 4 and header.data_offset % 64 == 0
        assert [r.offset for r in refs] == [header.data_offset + g * cache_format.GROUP_BYTES[name] for g in range(4)]
    with pytest.raises(cache_format.CacheFormatError):
        cache_format.resolve_layer(root, 5)
    assert cache_format.moe_layer_key(48) == ("mtp", 0)


@pytest.fixture(scope="module")
def real_engine():
    root = _fixture_root()
    cpu = Qwen38CpuMoE(root, layers=REAL_LAYERS, threads=16)
    yield cpu
    cpu.close()


class _CheckpointBF4Experts:
    """fp32 ``bfp4_round`` of the checkpoint's expert weights (the bit-exact torch BF4 oracle)."""

    def __init__(self, checkpoint, layer):
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import bfp4_round

        self.checkpoint, self.bfp4_round = checkpoint, bfp4_round
        self.prefix = f"model.language_model.layers.{layer}.mlp"
        self.cache = {}

    def raw(self, e):
        sl = (slice(e, e + 1), slice(None), slice(None))
        gate_up = self.checkpoint.tensor_slice(f"{self.prefix}.experts.gate_up_proj", sl).squeeze(0)
        down = self.checkpoint.tensor_slice(f"{self.prefix}.experts.down_proj", sl).squeeze(0)
        return gate_up, down

    def __call__(self, e):
        if e not in self.cache:
            gate_up, down = self.raw(e)
            self.cache[e] = Qwen38ExpertWeights(
                self.bfp4_round(gate_up).float(), self.bfp4_round(down).float(), 640
            )
        return self.cache[e]


@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_real_fixture_bytes_decode_to_bfp4_round(release_checkpoint, luts, layer):
    root = _fixture_root()
    shards = cache_format.resolve_layer(root, layer)
    oracle = _CheckpointBF4Experts(release_checkpoint, layer)
    for e in (0, 200, 511):
        g, l = divmod(e, 128)
        w01 = torch.from_file(str(shards.w0_w1[g].path), size=shards.w0_w1[g].offset + W01_BYTES, dtype=torch.uint8)
        w2 = torch.from_file(str(shards.w2[g].path), size=shards.w2[g].offset + W2_BYTES, dtype=torch.uint8)
        got = expert_from_group_shards(w01[shards.w0_w1[g].offset :], w2[shards.w2[g].offset :], l, luts)
        assert torch.equal(got.gate_up, oracle(e).gate_up), e
        assert torch.equal(got.down, oracle(e).down), e


@pytest.mark.parametrize("layer", REAL_LAYERS)
@pytest.mark.parametrize("rows", [1, 5, 32, 128])
def test_real_layer_matches_bf4_oracle(release_checkpoint, real_engine, layer, rows):
    """Real BF4 weights, two input kinds: router-chosen experts for RMS-normalized-like hidden rows (real-like), and
    uniform random experts for gaussian rows (random)."""

    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoE

    oracle = _CheckpointBF4Experts(release_checkpoint, layer)
    router = release_checkpoint.tensor(f"{oracle.prefix}.gate.weight")
    generator = torch.Generator().manual_seed(100 * layer + rows)
    # real-like: unit-RMS rows with a few outlier channels, routed by the real router (fp32 softmax top-10)
    hidden = torch.randn(rows, 2560, generator=generator)
    hidden[:, torch.randint(0, 2560, (8,), generator=generator)] *= 20
    hidden = (hidden / hidden.pow(2).mean(-1, keepdim=True).sqrt()).to(torch.bfloat16)
    moe = Qwen38MoE.__new__(Qwen38MoE)
    moe.weights = type("W", (), {"router_weight": router})()
    moe.config = type("C", (), {"hidden_size": 2560, "top_k": 10, "norm_topk_prob": True})()
    routing = moe.route(hidden)
    cases = [("real-like", hidden, routing.indices, routing.scores.float())]
    indices, scores = _routing(generator, rows, shared=3)
    cases.append(("random", torch.randn(rows, 2560, generator=generator), indices, scores))
    for label, x, idx, sc in cases:
        _check(real_engine.routed(layer, x, idx, sc), x, idx, sc, oracle, label)


# -- U16: the model's real caches, group vs pair layout -------------------------------------------------------------


def _real_cache_roots():
    from models.demos.blackhole.qwen38_flash_next.ttnn import bf4

    root = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache")) / "caches"
    roots = {}
    for layout in ("groups", "pairs"):
        cache = bf4.Qwen38BF4GroupCache(root, bf4.routed_cache_identity(layout, 8))
        if cache.record("backbone", 0) is None or cache.record("mtp", 0) is None:
            pytest.skip(f"no BF4 {layout} cache at {cache.root}")
        roots[layout] = cache.root
    return roots


def test_real_pair_cache_is_bitwise_the_group_cache():
    """The CPU MoE over the pair cache (what TP1 / TP2 map by default) equals it over the group cache bitwise: decode,
    verify-like and prefill rows, a backbone layer and the MTP layer."""

    roots = _real_cache_roots()
    generator = torch.Generator().manual_seed(1616)
    cases = []
    for rows in (1, 5, 32, 128):
        indices, scores = _skewed_routing(generator, rows) if rows > 32 else _routing(generator, rows, shared=2)
        cases.append((torch.randn(rows, 2560, generator=generator).to(torch.bfloat16), indices, scores))
    outs = {}
    for layout, root in roots.items():
        with Qwen38CpuMoE(root, layers=(0, 48), threads=8, populate=False, layout=layout) as cpu:
            outs[layout] = [cpu.routed(layer, *case) for layer in (0, 48) for case in cases]
    for group_out, pair_out in zip(outs["groups"], outs["pairs"]):
        assert torch.isfinite(group_out).all()
        assert torch.equal(group_out, pair_out)
    with pytest.raises(cache_format.CacheFormatError):  # allow-pytest.raises: layout refusal
        Qwen38CpuMoE(roots["pairs"], layers=(0,), threads=1, populate=False, layout="groups")


# -- DM1: fine kernel units ------------------------------------------------------------------------------------------

# (max_experts, w01_parts, w2_parts): off (the pre-DM1 schedule) first, then the default and every other part mix
_FINE_DEFAULT = (moe_module.DEFAULT_FINE_UNITS, moe_module.DEFAULT_FINE_W01_PARTS, moe_module.DEFAULT_FINE_W2_PARTS)
_FINE_SETTINGS = ((0, 1, 0), _FINE_DEFAULT, (64, 2, 1), (64, 4, 2), (64, 4, 4), (64, 4, 1), (64, 4, 0), (64, 2, 2), (64, 2, 0))


def _fine_outputs(cpu, layer, cases, *, packed=False):
    """Every case under every fine-unit setting; restores the default after."""

    outs = []
    try:
        for setting in _FINE_SETTINGS:
            cpu.set_fine_units(*setting)
            row = []
            for x, idx, sc, cached in cases:
                cpu.set_layer_mask(layer, cached)
                row.append(cpu.routed(layer, x, idx, sc))
            outs.append(row)
    finally:
        cpu.set_fine_units(*_FINE_DEFAULT)
        cpu.set_layer_mask(layer, None)
    return outs


def _missed_cases(generator, layer_fill, rows_list, misses_list, dtype=torch.bfloat16):
    """Calls whose distinct missed experts number exactly m (the rest of the routed experts masked as cached)."""

    cases = []
    for rows in rows_list:
        for m in misses_list:
            idx, sc = _routing(generator, rows, shared=min(5, 10))
            if layer_fill is not None:
                layer_fill(idx)
            routed = idx.flatten().unique()
            m_eff = min(m, routed.numel())
            missed = routed[torch.randperm(routed.numel(), generator=generator)[:m_eff]]
            cached = [int(e) for e in routed.tolist() if e not in set(missed.tolist())]
            cases.append((torch.randn(rows, 2560, generator=generator).to(dtype), idx, sc, cached))
    return cases


@pytest.mark.parametrize("threads", [1, 8, 24])
def test_fine_units_are_bitwise_the_coarse_schedule(synthetic, threads):
    """DM1: fine units (gate/up and down sections split by output tiles) give the pre-DM1 bits: missed experts 1..16
    and 40 (the fine path and the coarse path past the bound), rows 1..16 and 32 / 128, bf16 and fp32 hidden."""

    generator = torch.Generator().manual_seed(4100 + threads)
    rows_list = list(range(1, 17)) if threads == 24 else [1, 2, 5, 10, 16]
    cases = _missed_cases(generator, synthetic.fill, rows_list, [1, 2, 3, 5, 8, 9, 16])
    cases += _missed_cases(generator, synthetic.fill, [5, 32, 128], [40, 64, 200], dtype=torch.float32)
    idx, sc = _skewed_routing(generator, 128)
    synthetic.fill(idx)
    cases.append((torch.randn(128, 2560, generator=generator), idx, sc, []))  # prefill chunk, nothing cached
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=threads) as cpu:
        outs = _fine_outputs(cpu, 0, cases)
    for setting, row in zip(_FINE_SETTINGS[1:], outs[1:]):
        for i, (a, b) in enumerate(zip(outs[0], row)):
            assert torch.isfinite(a).all()
            assert torch.equal(a, b), (setting, i, cases[i][0].shape[0])


def test_fine_units_packed_and_idle_caller_bitwise(synthetic):
    """The served entry (routed_packed, idle caller, async) with fine units equals the off switch's bits."""

    generator = torch.Generator().manual_seed(4242)
    cases = _missed_cases(generator, synthetic.fill, [1, 5, 10], [1, 3, 6])
    with Qwen38CpuMoE.from_pointers([synthetic.pointers()], threads=12) as cpu:
        results = []
        try:
            for setting in (_FINE_SETTINGS[0], _FINE_SETTINGS[1]):
                cpu.set_fine_units(*setting)
                row = []
                for x, idx, sc, cached in cases:
                    cpu.set_layer_mask(0, cached)
                    bits = _readback(x, idx, sc, torch.Generator().manual_seed(7))
                    for idle in (0, 128):
                        cpu.set_caller_idle_rows(idle)
                        out = torch.full((x.shape[0], 2560), float("nan"))
                        row.append(cpu.routed_packed(0, bits, out, during=lambda: None).clone())
                    cpu.set_caller_idle_rows(moe_module.DEFAULT_CALLER_IDLE_ROWS)
                results.append(row)
        finally:
            cpu.set_fine_units(*_FINE_DEFAULT)
            cpu.set_caller_idle_rows(moe_module.DEFAULT_CALLER_IDLE_ROWS)
            cpu.set_layer_mask(0, None)
    for a, b in zip(*results):
        assert torch.equal(a, b)


def test_fine_units_switch(monkeypatch):
    monkeypatch.delenv(moe_module.FINE_UNITS_ENV, raising=False)
    assert moe_module.fine_units_from_env() is True
    for value, want in (("1", True), ("on", True), ("0", False), ("off", False)):
        monkeypatch.setenv(moe_module.FINE_UNITS_ENV, value)
        assert moe_module.fine_units_from_env() is want
    monkeypatch.setenv(moe_module.FINE_UNITS_ENV, "maybe")
    with pytest.raises(ValueError):
        moe_module.fine_units_from_env()


def test_real_fine_units_are_bitwise_the_coarse_schedule():
    """DM1 on the model's real caches, both file layouts (pair: TP1 / TP2's default; group): a backbone layer and the
    MTP layer, missed experts 1..16, decode / verify / B=2 rows."""

    roots = _real_cache_roots()
    for layout, root in roots.items():
        with Qwen38CpuMoE(root, layers=(0, 48), threads=24, populate=False, layout=layout) as cpu:
            for layer in (0, 48):
                generator = torch.Generator().manual_seed(4800 + layer)
                cases = _missed_cases(generator, None, [1, 2, 5, 10], list(range(1, 17)))
                outs = _fine_outputs(cpu, layer, cases)
                for setting, row in zip(_FINE_SETTINGS[1:], outs[1:]):
                    for i, (a, b) in enumerate(zip(outs[0], row)):
                        assert torch.isfinite(a).all()
                        assert torch.equal(a, b), (layout, layer, setting, i)
