# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W18: a long prompt's prefill interleaved with the other requests' decode (``QWEN38_VLLM_INTERLEAVE=1``).

vLLM splits the prompt into chunks (``--long-prefill-token-threshold``) and the plugin passes each row's whole
sequence (``sequence_lens``); every chunk runs the passes of the whole prompt's plan up to the last pass boundary at or
below its end (``Qwen38VLLMSequence.prefill_chunk``). On the scripted chain of the one-sequence tests: the pieces, their
plan (``window``), the carried-over rows, and the bookkeeping when several prompts meet the one chain (a deferred
chunk, an evicting last chunk, a dropped prompt).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import (
    Requests,
    rows_params,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import (
    make_adapter as make_batch,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    FakeChain,
    greedy_params,
    next_token,
    sampled_params,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession

SLAB = 2048


def _stops(origin, count):
    """The fake plan's pass boundaries: its ends and every slab edge between them."""

    return frozenset([origin, origin + count, *range(-(-origin // SLAB) * SLAB, origin + count, SLAB)])


class FakeRunner:
    @staticmethod
    def pass_boundaries(chain, origin, count):
        return _stops(origin, count)


class WindowChain(FakeChain):
    """The fake chain, recording each chunk prefill's plan (``window``: a piece of the whole prompt's plan)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.prefill_runner = FakeRunner()
        self.windows: list = []

    def chunk_prefill(self, token_ids, **kwargs):
        self.windows.append(kwargs.get("window"))
        return super().chunk_prefill(token_ids, **kwargs)


def make_one(**kwargs):
    chain = WindowChain(**kwargs)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    return vllm_adapter.Qwen38ForCausalLM(sequence, mrope=False), chain


def chunk(adapter, rows, *, params=None, slots=None):
    """One prefill step: ``rows`` = ``[(whole sequence, chunk start, chunk end)]``, as the plugin builds it for a model
    that reads the whole sequence."""

    width = max(len(whole) for whole, _, _ in rows)
    tokens = torch.zeros((len(rows), width), dtype=torch.int64)
    for row, (whole, _, _) in enumerate(rows):
        tokens[row, : len(whole)] = torch.tensor(whole)
    out = adapter.prefill_forward(
        tokens=tokens,
        start_pos=[start for _, start, _ in rows],
        prompt_lens=[end for _, _, end in rows],
        empty_slots=list(range(len(rows))) if slots is None else list(slots),
        sampling_params=params,
        sequence_lens=np.array([len(whole) for whole, _, _ in rows], dtype=np.int64),
    )
    return out[0] if isinstance(out, tuple) else out  # the rope deltas of an mrope adapter


def _prompt(count, salt=0):
    return [1000 + (i * 7919 + salt * 31) % 50000 for i in range(count)]


def _token(out):
    return int(out.reshape(-1)[0]) if out.dtype == torch.int32 else int(out.reshape(-1).argmax())


# -- one sequence ------------------------------------------------------------------------------------------------


def test_chunks_run_the_whole_prompts_plan_no_device() -> None:
    adapter, chain = make_one()
    prompt = _prompt(9000)
    params = greedy_params()
    assert _token(chunk(adapter, [(prompt, 0, 3000)])) == 0  # vLLM discards an intermediate chunk's output
    assert adapter.sequence.partial is not None and chain.inputs == prompt[:2048]  # the rest carried over
    chunk(adapter, [(prompt, 3000, 6000)])
    assert chain.inputs == prompt[:4096]
    out = chunk(adapter, [(prompt, 6000, 9000)], params=params)
    # every piece is a window of the one plan over rows [0, 8999); the last token runs as its forced step
    assert chain.chunk_calls == [(0, 2048), (2048, 2048), (4096, 4903)]
    assert chain.windows == [(0, 8999)] * 3
    assert chain.inputs == prompt and _token(out) == next_token(prompt)
    record = adapter.sequence.last_prefill
    assert (record.chunks, record.chunked_rows, record.forced_steps, record.prefix_reused) == (3, 8999, 1, 0)
    assert adapter.sequence.partial is None and adapter.sequence.active

    # the same prompt whole: one piece of the same plan, the same token and record
    whole, whole_chain = make_one()
    assert _token(chunk(whole, [(prompt, 0, 9000)], params=params)) == _token(out)
    assert whole_chain.chunk_calls == [(0, 8999)] and whole_chain.windows == [None]
    single = whole.sequence.last_prefill
    assert (single.reuse, single.chunked_rows, single.forced_steps) == (record.reuse, 8999, 1)


def test_a_chunk_below_the_first_boundary_computes_nothing_no_device() -> None:
    adapter, chain = make_one()
    prompt = _prompt(5000)
    chunk(adapter, [(prompt, 0, 1000)])
    chunk(adapter, [(prompt, 1000, 2000)])
    assert chain.chunk_calls == [] and chain.inputs == []  # no pass ends inside [0, 2000)
    chunk(adapter, [(prompt, 2000, 2048)])
    assert chain.chunk_calls == [(0, 2048)]
    out = chunk(adapter, [(prompt, 2048, 5000)], params=greedy_params())
    assert chain.chunk_calls == [(0, 2048), (2048, 2951)] and _token(out) == next_token(prompt)


def test_a_continuation_extends_the_resident_conversation_no_device() -> None:
    adapter, chain = make_one()
    first = _prompt(4096)
    chunk(adapter, [(first, 0, 4096)], params=greedy_params())  # alone: one call, as vLLM sends a lone prompt
    adapter.release_request(0)
    # the next turn extends the resident 4096 tokens: an extends plan from 4096 (on the 32-row grid)
    turn = first + [next_token(first)] + _prompt(5000, salt=1)
    chain.chunk_calls.clear()
    chain.windows.clear()
    chunk(adapter, [(turn, 0, 7000)])
    assert adapter.sequence.partial.reuse == "extends" and adapter.sequence.partial.common == 4096
    out = chunk(adapter, [(turn, 7000, len(turn))], params=greedy_params())
    assert chain.chunk_calls == [(4096, 2048), (6144, len(turn) - 1 - 6144)]
    assert chain.windows == [(4096, len(turn) - 1 - 4096)] * 2
    assert chain.inputs == turn and _token(out) == next_token(turn)


def test_a_plan_with_alignment_steps_runs_in_its_last_chunk_no_device() -> None:
    adapter, chain = make_one()
    first = _prompt(4010)  # the resident prefix ends off the 32-row grid
    chunk(adapter, [(first, 0, 4010)], params=greedy_params())
    adapter.release_request(0)
    turn = first + [next_token(first)] + _prompt(5000, salt=2)
    chain.chunk_calls.clear()
    chunk(adapter, [(turn, 0, 6000)])
    chunk(adapter, [(turn, 6000, 8000)])
    # the alignment steps' TAILs run the request's sampler policy, begun only with its last chunk: nothing ran yet
    assert chain.chunk_calls == [] and chain.inputs == first
    out = chunk(adapter, [(turn, 8000, len(turn))], params=greedy_params())
    assert chain.chunk_calls == [(4010, len(turn) - 1 - 4010)] and _token(out) == next_token(turn)


def test_sampled_first_token_matches_the_whole_prompt_no_device() -> None:
    prompt = _prompt(6000, salt=3)
    params = sampled_params(temperature=0.8, top_k=20, top_p=0.9, seed=1234)
    adapter, chain = make_one(spread=True)
    chunk(adapter, [(prompt, 0, 2500)])  # an intermediate chunk carries no sampling parameters
    chunk(adapter, [(prompt, 2500, 5000)])
    split = _token(chunk(adapter, [(prompt, 5000, 6000)], params=params))
    whole, _ = make_one(spread=True)
    assert split == _token(chunk(whole, [(prompt, 0, 6000)], params=params))


def test_released_before_its_last_chunk_no_device() -> None:
    adapter, chain = make_one()
    prompt = _prompt(9000)
    chunk(adapter, [(prompt, 0, 5000)])
    adapter.release_request(0)  # aborted
    assert adapter.sequence.partial is None and adapter.sequence.stale
    # the chain's partial state (on blocks vLLM freed) is not reused: the same prompt again starts over
    resets = chain.resets
    out = chunk(adapter, [(prompt, 0, 9000)], params=greedy_params())
    assert chain.resets == resets + 1 and adapter.sequence.last_prefill.reuse == "reset"
    assert _token(out) == next_token(prompt) and not adapter.sequence.stale


def test_a_preempted_prompt_starts_over_no_device() -> None:
    adapter, chain = make_one()
    prompt = _prompt(9000)
    chunk(adapter, [(prompt, 0, 5000)])
    # vLLM preempted the request (its computed tokens dropped): the step starts it at 0 again
    chunk(adapter, [(prompt, 0, 3000)])
    assert adapter.sequence.partial.chunk_end == 3000 and chain.inputs == prompt[:2048]
    out = chunk(adapter, [(prompt, 3000, 9000)], params=greedy_params())
    assert _token(out) == next_token(prompt) and chain.inputs == prompt


def test_a_chunk_outside_its_sequence_is_refused_no_device() -> None:
    adapter, _ = make_one()
    prompt = _prompt(100)
    tokens = torch.tensor([prompt])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="sequence length"):
        adapter.prefill_forward(
            tokens=tokens,
            start_pos=[0],
            prompt_lens=[50],
            empty_slots=[0],
            sequence_lens=np.array([40]),
        )


# -- several prompts on the one chain (the batched classes) -------------------------------------------------------


def make_lanes(**kwargs):
    adapter, chain, device = make_batch(**kwargs)
    chain.prefill_runner = FakeRunner()
    return adapter, chain, device


def test_a_lane_decodes_between_the_chunks_no_device() -> None:
    adapter, chain, device = make_lanes()
    requests = Requests(adapter)
    running = _prompt(300, salt=4)
    requests.add("running", running)
    newcomer = _prompt(9000, salt=5)
    tokens = []
    for start, end in ((0, 3000), (3000, 6000)):
        chunk(adapter, [(newcomer, start, end)], slots=[1])
        tokens.append(requests.step()["running"])  # the running lane's decode between the newcomer's chunks
    out = chunk(adapter, [(newcomer, 6000, 9000)], params=rows_params([greedy_params()]), slots=[1])
    assert _token(out) == next_token(newcomer) and chain.inputs == newcomer
    assert chain.chunk_calls[-3:] == [(0, 2048), (2048, 2048), (4096, 4903)]
    history = running + requests.tokens["running"][:1]
    for token in tokens:
        assert token == next_token(history)
        history.append(token)
    assert adapter.lanes.lane_of(1) is not None  # the newcomer decodes in its lane from here


def test_a_second_prompt_waits_behind_the_one_under_way_no_device() -> None:
    adapter, chain, _ = make_lanes()
    first, second = _prompt(9000, salt=6), _prompt(7000, salt=7)
    chunk(adapter, [(first, 0, 3000), (second, 0, 3000)])
    # the first prompt's chunk ran; the second's was deferred (it computes nothing yet)
    assert adapter.sequence.partial.tokens == tuple(first) and chain.chunk_calls == [(0, 2048)]
    chunk(adapter, [(first, 3000, 6000), (second, 3000, 6000)])
    assert chain.chunk_calls == [(0, 2048), (2048, 2048)]
    out = chunk(adapter, [(first, 6000, 9000), (second, 6000, 7000)], params=None)
    # the first prompt finished; the second's last chunk then prefilled it whole
    assert chain.chunk_calls[2:] == [(4096, 4903), (0, 6999)]
    assert int(out[0, -1].argmax()) == next_token(first) and int(out[1, -1].argmax()) == next_token(second)
    assert adapter.lanes.lane_of(0) is not None and adapter.lanes.lane_of(1) is not None


def test_a_last_chunk_takes_the_chain_from_the_one_under_way_no_device() -> None:
    adapter, chain, _ = make_lanes()
    first, second = _prompt(9000, salt=8), _prompt(500, salt=9)
    chunk(adapter, [(first, 0, 5000)], slots=[0])
    out = chunk(adapter, [(first, 5000, 8000), (second, 0, 500)], params=None, slots=[0, 1])
    # the first prompt went on to 6144; the short one then prefilled over it and decodes in its lane
    assert int(out[1, -1].argmax()) == next_token(second) and adapter.lanes.lane_of(1) is not None
    assert adapter.sequence.partial is None
    # the first prompt's next chunk starts it over (its plan from 0) and its last one finishes it
    chain.chunk_calls.clear()
    out = chunk(adapter, [(first, 8000, 9000)], params=rows_params([greedy_params()]), slots=[0])
    assert chain.chunk_calls == [(0, 8999)] and _token(out) == next_token(first)


def test_a_step_without_the_prompt_under_way_drops_it_no_device() -> None:
    adapter, chain, _ = make_lanes()
    first = _prompt(9000, salt=10)
    chunk(adapter, [(first, 0, 5000)], slots=[0])
    other = first[:4096] + _prompt(1000, salt=11)  # shares the partial state's prefix
    resets = chain.resets
    out = chunk(adapter, [(other, 0, 3000)], slots=[1])
    # the first prompt's request ended (not in the step): its state is not reused, the other one started over
    assert chain.resets == resets + 1 and adapter.sequence.partial.tokens == tuple(other)
    out = chunk(adapter, [(other, 3000, len(other))], params=rows_params([greedy_params()]), slots=[1])
    assert _token(out) == next_token(other)


def test_mtp_lanes_speculate_between_the_chunks_no_device(monkeypatch) -> None:
    from models.demos.blackhole.qwen38_flash_next.tests import test_qwen38_vllm_mtp_batch_no_device as mtp_tests
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch

    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: mtp_tests.plugin_spec)
    monkeypatch.setattr(mtp_batch, "spec_types", lambda: mtp_tests.plugin_spec)
    adapter, chain, _ = mtp_tests.make_adapter(2)
    chain.prefill_runner = FakeRunner()
    loop = mtp_tests.BatchLoop(adapter)
    running = _prompt(200, salt=12)
    loop.add("running", running, 40)
    newcomer = _prompt(9000, salt=13)
    calls = len(chain.chunk_calls)
    for start, end in ((0, 3000), (3000, 6000)):
        chunk(adapter, [(newcomer, start, end)], slots=[1])
        loop.step()
        loop.step()
    out = chunk(adapter, [(newcomer, 6000, 9000)], params=rows_params([greedy_params()]), slots=[1])
    assert chain.chunk_calls[calls:] == [(0, 2048), (2048, 2048), (4096, 4903)]
    first = _token(out)
    assert first == next_token(newcomer)
    loop.requests["newcomer"] = dict(slot=1, ids=newcomer, out=[first], drafts=[], count=1, params=greedy_params(), max=30)
    done = loop.run()
    assert done["running"] == mtp_tests.alone(running, 40)
    assert done["newcomer"] == mtp_tests.alone(newcomer, 30)


# -- launch and declaration ---------------------------------------------------------------------------------------


def _launch(**scheduler):
    defaults = dict(enable_chunked_prefill=True, max_num_batched_tokens=32704, long_prefill_token_threshold=8192)
    defaults.update(scheduler)
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(**defaults), model_config=SimpleNamespace(max_model_len=32704)
    )


def test_interleave_launch_rules_no_device() -> None:
    on = {vllm_adapter.INTERLEAVE_VARIABLE: "1"}
    vllm_adapter.check_interleave_launch(_launch(), on)
    vllm_adapter.check_interleave_launch(_launch(enable_chunked_prefill=False), {})  # off: nothing checked
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="--enable-chunked-prefill"):
        vllm_adapter.check_interleave_launch(_launch(enable_chunked_prefill=False), on)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="max-num-batched-tokens"):
        vllm_adapter.check_interleave_launch(_launch(max_num_batched_tokens=2048), on)


@pytest.mark.parametrize("value,expected", [("1", True), ("on", True), ("0", False), ("", False)])
def test_interleave_switch_no_device(value, expected) -> None:
    assert vllm_adapter.interleave_from_env({vllm_adapter.INTERLEAVE_VARIABLE: value}) is expected
    assert vllm_adapter.interleave_from_env({}) is False
    with pytest.raises(ValueError):
        vllm_adapter.interleave_from_env({vllm_adapter.INTERLEAVE_VARIABLE: "maybe"})


def test_interleave_is_declared_with_chunked_prefill_no_device() -> None:
    capabilities = vllm_adapter.Qwen38ForCausalLM.model_capabilities
    interleave = vllm_adapter.interleave_from_env()
    assert capabilities["prefill_reads_whole_sequence"] is interleave
    if interleave:
        assert capabilities["supports_chunked_prefill"]


@pytest.mark.skipif(not Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").is_file(), reason="needs the vLLM venv")
def test_the_run_wrapper_interleave_arguments_no_device() -> None:
    import os
    import subprocess

    wrapper = Path(vllm_adapter.__file__).parent / "qwen38_vllm_serve.sh"
    environ = {key: value for key, value in os.environ.items() if not key.startswith(("TT_", "VIRTUAL_ENV"))}
    environ.update(
        QWEN38_VLLM_INTERLEAVE="1",
        QWEN38_VLLM_INTERLEAVE_TOKENS="4096",
        QWEN38_VLLM_INTERLEAVE_DECODE_STEPS="3",
        QWEN38_VLLM_MAX_MODEL_LEN="262080",
        QWEN38_CHECKPOINT="/checkpoint",
    )
    out = subprocess.run(["bash", str(wrapper), "env"], env=environ, capture_output=True, text=True, check=True).stdout
    serve = next(line for line in out.splitlines() if line.startswith("serve:"))
    for needle in (
        "--max-model-len 262080",
        "--enable-chunked-prefill",
        "--long-prefill-token-threshold 4096",
        "--max-num-batched-tokens 262080",
        r"\"decode_interleave_prefill_steps\":\ 1",
        r"\"decode_interleave_decode_steps\":\ 3",
    ):
        assert needle in serve, needle
    environ.pop("QWEN38_VLLM_INTERLEAVE")
    out = subprocess.run(["bash", str(wrapper), "env"], env=environ, capture_output=True, text=True, check=True).stdout
    assert "--enable-chunked-prefill" not in out and "decode_interleave" not in out


def _wrapper_env(*args, **variables):
    import os
    import subprocess

    wrapper = Path(vllm_adapter.__file__).parent / "qwen38_vllm_serve.sh"
    environ = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TT_", "VIRTUAL_ENV", "QWEN38_VLLM_INTERLEAVE", "QWEN38_VLLM_MAX_MODEL_LEN"))
    }
    environ.update(QWEN38_CHECKPOINT="/checkpoint", **variables)
    out = subprocess.run(
        ["bash", str(wrapper), "env", *args], env=environ, capture_output=True, text=True, check=True
    ).stdout
    lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("serve:"))
    serve = next(line for line in out.splitlines() if line.startswith("serve:"))
    return lines, serve


@pytest.mark.skipif(not Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").is_file(), reason="needs the vLLM venv")
@pytest.mark.parametrize(
    "args,variables,expected",
    [
        ((), {}, "0"),  # one sequence: whole prompts, no chunked prefill
        (("--max-num-seqs", "1"), {}, "0"),
        (("--max-num-seqs", "2"), {}, "1"),  # several: interleaved by default
        (("--port", "8000", "--max-num-seqs=4"), {}, "1"),
        (("--max-num-seqs", "2", "--max-num-seqs", "1"), {}, "0"),  # the last one wins, as in vLLM's parser
        (("--max-num-seqs", "2"), {"QWEN38_VLLM_INTERLEAVE": "0"}, "0"),  # an explicit value is kept
        ((), {"QWEN38_VLLM_INTERLEAVE": "1"}, "1"),
    ],
)
def test_the_run_wrapper_interleaves_by_default_at_several_sequences_no_device(args, variables, expected) -> None:
    lines, serve = _wrapper_env(*args, **variables)
    # the adapter reads the decision the script exports (its class capabilities, before the model exists)
    assert lines["QWEN38_VLLM_INTERLEAVE"] == expected
    assert vllm_adapter.interleave_from_env(lines) is (expected == "1")
    if expected == "1":
        for needle in (
            "--enable-chunked-prefill",
            "--long-prefill-token-threshold 8192",
            "--max-num-batched-tokens 32704",
            r"\"decode_interleave_prefill_steps\":\ 1",
            r"\"decode_interleave_decode_steps\":\ 1",
        ):
            assert needle in serve, needle
    else:
        assert "chunked-prefill" not in serve and "long-prefill" not in serve and "decode_interleave" not in serve
        assert "--max-num-batched-tokens" not in serve


@pytest.mark.skipif(not Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").is_file(), reason="needs the vLLM venv")
def test_the_run_wrapper_budget_follows_a_given_launch_length_no_device() -> None:
    lines, serve = _wrapper_env("--max-num-seqs", "2", "--max-model-len", "262080")
    assert lines["QWEN38_VLLM_INTERLEAVE"] == "1"
    assert "--max-model-len 262080" in serve and "--max-num-batched-tokens 262080" in serve
    # what check_interleave_launch then sees passes
    vllm_adapter.check_interleave_launch(
        SimpleNamespace(
            scheduler_config=SimpleNamespace(enable_chunked_prefill=True, max_num_batched_tokens=262080),
            model_config=SimpleNamespace(max_model_len=262080),
        ),
        lines,
    )


@pytest.mark.skipif(not Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").is_file(), reason="needs the vLLM venv")
def test_the_run_wrapper_refuses_a_bad_interleave_switch_no_device() -> None:
    import subprocess

    with pytest.raises(subprocess.CalledProcessError):
        _wrapper_env("--max-num-seqs", "2", QWEN38_VLLM_INTERLEAVE="yes")


def test_the_batched_classes_run_alignment_steps_in_the_first_chunk_no_device() -> None:
    adapter, chain, _ = make_lanes()
    assert not adapter.sequence.defer_alignment
    first = _prompt(4010, salt=14)
    chunk(adapter, [(first, 0, 4010)], params=rows_params([greedy_params()]), slots=[0])
    adapter.release_request(0)
    turn = first + [next_token(first)] + _prompt(5000, salt=15)
    chain.chunk_calls.clear()
    chunk(adapter, [(turn, 0, 7000)], slots=[0])
    # the extends plan from 4010: its alignment steps, then the rows to the first slab edge at or below 7000
    assert chain.chunk_calls == [(4010, 6144 - 4010)] and chain.inputs == turn[:6144]
    out = chunk(adapter, [(turn, 7000, len(turn))], params=rows_params([greedy_params()]), slots=[0])
    assert chain.chunk_calls[1:] == [(6144, len(turn) - 1 - 6144)] and _token(out) == next_token(turn)


# -- with prefix caching (the state blocks of W17b) ---------------------------------------------------------------


def make_cached():
    from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_prefix_no_device import FakeStore

    adapter, chain = make_one()
    store = FakeStore(chain)
    adapter.sequence.prefix_store = store
    return adapter, chain, store


def cached_chunk(adapter, whole, start, end, *, params=None, **state):
    from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_prefix_no_device import mamba_state

    tokens = torch.tensor([list(whole)], dtype=torch.int64)
    return adapter.prefill_forward(
        tokens=tokens,
        start_pos=[start],
        prompt_lens=[end],
        empty_slots=[0],
        sampling_params=params,
        sequence_lens=np.array([len(whole)]),
        mamba_state=mamba_state(start=start, end=end, intermediate=end < len(whole), **state),
    )


def test_cached_chunks_run_the_whole_prompts_plan_no_device() -> None:
    adapter, chain, store = make_cached()
    prompt = _prompt(9000, salt=16)
    cached_chunk(adapter, prompt, 0, 4096, end_block=9)
    assert chain.windows == [(0, 8999)] and store.log == [("save", 4096, (9, 109, 209))]
    out = cached_chunk(adapter, prompt, 4096, 9000, params=greedy_params(), start_block=9, end_block=10)
    assert chain.chunk_calls == [(0, 4096), (4096, 4903)] and chain.windows == [(0, 8999)] * 2
    assert _token(out) == next_token(prompt) and chain.inputs == prompt


def test_cached_chunk_ending_between_boundaries_no_device() -> None:
    adapter, chain, store = make_cached()
    prompt = _prompt(9000, salt=17)
    cached_chunk(adapter, prompt, 0, 5000, end_block=9)
    # 5000 is inside a pass of the whole plan: the chunk stops at 4096, its end blocks hold no state
    assert chain.inputs == prompt[:4096] and store.log == [("poison", 5000, (9, 109, 209))]
    out = cached_chunk(adapter, prompt, 5000, 9000, params=greedy_params(), start_block=9, end_block=10)
    # the next chunk resumes the resident state of the same plan from 4096 (not the poisoned blocks at 5000)
    assert chain.chunk_calls == [(0, 4096), (4096, 4903)] and chain.windows == [(0, 8999)] * 2
    assert _token(out) == next_token(prompt) and ("refused", 5000) not in store.log


def test_cached_chunk_continued_elsewhere_restores_its_end_no_device() -> None:
    adapter, chain, store = make_cached()
    prompt = _prompt(9000, salt=18)
    cached_chunk(adapter, prompt, 0, 4096, end_block=9)
    other, other_chain, other_store = make_cached()
    other_store.blocks = dict(store.blocks)
    out = cached_chunk(other, prompt, 4096, 9000, params=greedy_params(), start_block=9, end_block=10)
    assert other_store.log == [("restore", 4096, (9, 109, 209))]
    assert other_chain.chunk_calls == [(4096, 4903)] and other_chain.windows == [(0, 8999)]
    assert _token(out) == next_token(prompt)
