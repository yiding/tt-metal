# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""V3: the vLLM adapter on a scripted chain (no device, no vLLM).

The plugin-facing types are stubs: the adapter receives plain tensors, lists and a ``TTSamplingParams``-shaped
namespace, as the plugin's runner passes them. The fake chain models the device state the adapter relies on: the
tokens HEAD consumed, the token row TAIL writes, the prompt-end snapshot and the PLE context.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.chat import IM_START_ID, TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.mrope import IMAGE_TOKEN_ID
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_build as chain_build
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError, Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import (
    Qwen38PrefillResult,
    Qwen38PrefillTiming,
    alignment_steps,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38ResidentContext
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import candidate_row_lanes, device_sampler_reference
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38CandidateRow, Qwen38SamplingParameters

MODEL_DIR = Path(vllm_adapter.__file__).resolve().parents[1]
CONTEXT = 32768


def next_token(history: list[int]) -> int:
    """The fake model: a deterministic function of everything consumed so far, never a padding row or EOS."""

    return 1000 + (sum(history) * 31 + len(history) * 7) % 20000


class FakeSampler:
    """The device sampler's host-written state: the policy and the step's draw (``fused/sampler_tail``'s inputs)."""

    def __init__(self) -> None:
        self.policy = None
        self.uniform = 0.0
        self.uniforms: list[float] = []
        self.corrupt_next = False  # the next draw lands wrong on the device (the first-draw check must catch it)

    def write_policy(self, policy) -> dict:
        self.policy = policy
        return {}

    def write_uniform(self, uniform: float) -> None:
        self.uniforms.append(uniform)
        self.uniform = (uniform + 0.5) % 1.0 if self.corrupt_next else uniform
        self.corrupt_next = False

    def reset_history(self) -> None:
        pass

    def rewrite_history(self, emitted) -> None:
        pass


class FakeSampling:
    """The chain's sampling extension: the real request start (``Qwen38SamplingChainExtension.begin_request``) over a
    fake sampler; the candidate row is ``torch.topk`` of the last TAIL's logits per shard (``emulate``)."""

    presence_on_device = False
    device_accept = None

    def __init__(self, chain, *, device_sampler: bool = True) -> None:
        self.chain = chain
        self.sampler = FakeSampler() if device_sampler else None
        self.begun = 0
        self.logits: dict[int, torch.Tensor] = {}

    def begin_request(self, request) -> None:
        self.begun += 1
        sampling_step.Qwen38SamplingChainExtension.begin_request(self, request)

    def device_policy_of(self, request):
        return sampling_step.Qwen38SamplingChainExtension.device_policy_of(self, request)

    def rewrite_history(self, emitted) -> None:
        pass

    def read_candidate_row(self) -> Qwen38CandidateRow:
        self.chain.log.append("row")
        return Qwen38CandidateRow.emulate(self.chain.last_logits.to(torch.bfloat16))

    def read_full_logits(self, residue: int) -> torch.Tensor:
        self.chain.log.append(f"gather:{residue}")
        return self.logits[residue].clone()


class FakeChain:
    """The device: ``inputs`` are the tokens HEAD consumed (their count is the position), ``row`` the token row."""

    allocated_context = CONTEXT
    chunk_trace_id = None
    chunk_prefill_available = True
    mtp = None
    closed = False

    def __init__(self, *, device_sampler: bool = True, spread: bool = False) -> None:
        self.spread = spread  # spread logits (a real distribution to sample) instead of the one-hot fake model
        self.last_logits: torch.Tensor | None = None
        self.inputs: list[int] = []
        self.row = IM_START_ID
        self.head_token: int | None = None
        self.snapshot: list[int] | None = None
        self.log: list[str] = []
        self.resets = 0
        self.chunk_calls: list[tuple[int, int]] = []
        self.sampling = FakeSampling(self, device_sampler=device_sampler)
        self.guard_depth = 0
        self.fail_next_head = False

    def loop_guard(self):
        chain = self

        class Guard:
            def __enter__(self):
                chain.guard_depth += 1

            def __exit__(self, *exc):
                chain.guard_depth -= 1

        return Guard()

    def write_token_row(self, token_id: int) -> None:
        self.log.append(f"write:{token_id}")
        self.row = token_id

    def execute_head(self, residue: int) -> None:
        if self.fail_next_head:
            self.fail_next_head = False
            raise RuntimeError("device fault")
        assert residue == len(self.inputs) % 4, (residue, len(self.inputs))
        self.log.append(f"head:{residue}")
        self.head_token = self.row

    def refresh_ple_row(self, token_id: int, context):
        assert (
            token_id == self.head_token
        ), f"the host's PLE token {token_id} is not the row HEAD read {self.head_token}"
        return (token_id, 0 if context is None else context[0])

    def execute_tail(self, residue: int) -> None:
        self.log.append(f"tail:{residue}")
        self.inputs.append(self.head_token)
        self.head_token = None
        if self.spread:
            self._spread_tail(residue)
            return
        self.row = next_token(self.inputs)
        logits = torch.full((VOCAB_SIZE,), -5.0)
        logits[self.row] = 10.0
        logits[TOKENIZER_SIZE + 3] = 50.0  # a padding row the adapter must mask
        self.sampling.logits[residue] = logits

    def _spread_tail(self, residue: int) -> None:
        """TAIL with a spread bf16 distribution: the token row gets the greedy id, or the device sampler's draw (the
        host reference on the emulated candidate row, which the device matches bit for bit) under a sampled policy."""

        generator = torch.Generator().manual_seed((sum(self.inputs) * 31 + len(self.inputs) * 7) % (1 << 31))
        logits = (torch.randn(VOCAB_SIZE, generator=generator) * 2.0).to(torch.bfloat16)
        logits[TOKENIZER_SIZE:] = -30.0
        self.last_logits = logits.to(torch.float32)
        self.sampling.logits[residue] = self.last_logits.clone()
        self.row = int(self.last_logits.argmax())
        sampler = self.sampling.sampler
        if sampler is not None and sampler.policy is not None and not sampler.policy.greedy:
            values, ids = candidate_row_lanes(Qwen38CandidateRow.emulate(logits).to_host_row())
            self.row = device_sampler_reference(values, ids, sampler.policy, sampler.uniform).token_id

    def record_event(self):
        return object()

    def event_synchronize(self, event) -> None:
        pass

    def read_token_row(self) -> int:
        self.log.append("read")
        return self.row

    def read_token_row_nonblocking(self) -> int:
        self.log.append("read")
        return self.row

    @staticmethod
    def pending_value(pending: int) -> int:
        return pending

    def position(self) -> int:
        return len(self.inputs)

    def reset_and_seed(self, token_id: int) -> None:
        self.resets += 1
        self.inputs = []
        self.row = token_id

    def capture_prompt_snapshot(self, position: int) -> None:
        assert position == len(self.inputs)
        self.snapshot = list(self.inputs)

    def restore_prompt_snapshot(self) -> None:
        self.inputs = list(self.snapshot)

    def chunk_prefill(self, token_ids, *, start_position, ple_context, forced_step, following_token=None, **hooks):
        assert start_position == len(self.inputs)
        self.chunk_calls.append((start_position, len(token_ids)))
        aligned = alignment_steps(start_position, len(token_ids))
        for token in token_ids[:aligned]:
            ple_context = forced_step(token, ple_context)
        for token in token_ids[aligned:]:
            self.inputs.append(token)
            ple_context = (token, 0 if ple_context is None else ple_context[0])
        self.row = next_token(self.inputs)
        timing = Qwen38PrefillTiming(
            alignment_steps=aligned,
            chunks=0,
            tail_rows=0,
            chunk_replay_ms=(),
            chunk_host_ms=(),
            verify_ms=None,
            handoff_ms=0.0,
            wall_ms=0.0,
        )
        return Qwen38PrefillResult(position=start_position + len(token_ids), ple_context=ple_context, timing=timing)

    def close(self) -> None:
        self.log.append("close")
        self.closed = True


def make_adapter(
    *, prefix_reuse: bool = True, device_sampler: bool = True, mrope: bool = True, settings=None, spread: bool = False
):
    chain = FakeChain(device_sampler=device_sampler, spread=spread)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session, prefix_reuse=prefix_reuse)
    return vllm_adapter.Qwen38ForCausalLM(sequence, settings=settings, mrope=mrope), chain


def greedy_params(**overrides):
    fields = dict(
        temperature=[0.0],
        top_k=[VOCAB_SIZE],
        top_p=[1.0],
        presence_penalty=[0.0],
        frequency_penalty=[0.0],
        repetition_penalty=[1.0],
        seed=[None],
        num_logprobs=[-2],
        enable_log_probs=[False],
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def prefill(adapter, ids, *, sampling_params=None):
    tokens = torch.tensor([list(ids)], dtype=torch.int64)
    return adapter.prefill_forward(
        tokens=tokens,
        start_pos=[0],
        prompt_lens=[len(ids)],
        page_table=None,
        kv_cache=[],
        enable_trace=False,
        empty_slots=[0],
        sampling_params=sampling_params,
    )


def decode(adapter, token, position, *, sampling_params=None, **extra):
    kwargs = dict(
        tokens=torch.tensor([[token]], dtype=torch.int64),
        start_pos=torch.tensor([position]),
        page_table=None,
        kv_cache=[],
        enable_trace=True,
        read_from_device=False,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        sampling_params=sampling_params,
    )
    kwargs.update(extra)
    return adapter.decode_forward(**kwargs)


def prompt(length: int, seed: int = 0) -> list[int]:
    return [100 + (seed * 131 + index * 17) % 5000 for index in range(length)]


def generate(adapter, ids, steps, *, greedy=True):
    """vLLM's loop for one request: prefill, then decode the committed token until ``steps`` tokens exist."""

    params = greedy_params() if greedy else None
    out, deltas = prefill(adapter, ids, sampling_params=params)
    tokens = [int(out.reshape(-1)[0]) if greedy else int(out[0, -1].argmax())]
    position = len(ids)
    while len(tokens) < steps:
        out = decode(adapter, tokens[-1], position, sampling_params=params)
        tokens.append(int(out.reshape(-1)[0]) if greedy else int(out[0, -1].argmax()))
        position += 1
    return tokens


def reference(ids, steps):
    history, tokens = list(ids), []
    for _ in range(steps):
        tokens.append(next_token(history))
        history.append(tokens[-1])
    return tokens


# -- capabilities and registration --------------------------------------------------------------------------------


def test_no_device_capabilities_are_declared_on_class_and_instance(monkeypatch) -> None:
    monkeypatch.setenv("QWEN38_DEVICE_PENALTIES", "0")  # D31: the switch-off behaviour (on: test_d28_penalties_no_device)
    capabilities = vllm_adapter.Qwen38ForCausalLM.model_capabilities
    assert capabilities["supports_sample_on_device"] is True
    assert capabilities["max_device_top_k"] == 32  # top_k in [1, 32]: the device sampler (V5)
    assert capabilities["supports_device_penalties"] is False
    assert capabilities["supports_chunked_prefill"] is False
    assert capabilities["supports_prefix_caching"] is False
    assert capabilities["supports_async_decode"] is False
    # vLLM's mtp method, served by the chain's MTP layer (V9): read only when the launch has a speculative config
    assert capabilities["supports_spec_decode"] is True
    assert "checkpoint_mtp" in capabilities["spec_requirements"]
    assert capabilities["fabric_config"]["config"] is not None
    adapter, _ = make_adapter()
    assert adapter.model_capabilities == capabilities
    plain, _ = make_adapter(device_sampler=False)  # no device sampler: sampled rows stay on vLLM's host sampler
    assert plain.model_capabilities["max_device_top_k"] == 0
    assert vllm_adapter.Qwen38ForCausalLM.decode_input_update_contract == 1


def test_no_device_the_bundle_registers_the_checkpoint_architecture() -> None:
    from models.demos.blackhole.qwen38_flash_next.manifests import MANIFESTS

    bundles = MODEL_DIR / "vllm_bundle"
    metadata = json.loads((bundles / "qwen38_flash_next" / "vllm_metadata.json").read_text())
    assert metadata["arch"] == "Qwen4ExpForConditionalGeneration"
    assert vllm_adapter.ARCHITECTURE == DIMS.manifest.architectures[0]
    # Q3a: one bundle per model, each its checkpoint's architecture on the one adapter class
    registered = {}
    for folder in sorted(bundles.iterdir()):
        metadata = json.loads((folder / "vllm_metadata.json").read_text())
        module, _, name = metadata["main_class"].partition(":")
        assert module == vllm_adapter.__name__ and getattr(vllm_adapter, name) is vllm_adapter.Qwen38ForCausalLM
        registered[metadata["arch"]] = folder.name
    assert set(registered) == {manifest.architectures[0] for manifest in MANIFESTS.values()}


def test_no_device_a_checkpoint_of_another_model_is_refused(tmp_path) -> None:
    """Q3a: the process serves the model QWEN38_MODEL chose at import; another model's checkpoint names the setting."""

    from models.demos.blackhole.qwen38_flash_next.manifests import MANIFESTS

    for manifest in MANIFESTS.values():
        checkpoint = tmp_path / manifest.key
        checkpoint.mkdir()
        (checkpoint / "config.json").write_bytes(manifest.config_path.read_bytes())
        if manifest.key == DIMS.manifest.key:
            vllm_adapter.require_active_model(checkpoint)
        else:
            with pytest.raises(vllm_adapter.Qwen38VLLMError, match=f"QWEN38_MODEL={manifest.key}"):
                vllm_adapter.require_active_model(checkpoint)
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}))
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="no model this port serves"):
        vllm_adapter.require_active_model(unknown)


def test_no_device_the_protocol_shims_refuse() -> None:
    adapter, _ = make_adapter()
    for call in (
        lambda: adapter.forward(None, None),
        lambda: adapter.compute_logits(None),
        lambda: adapter.embed_input_ids(None),
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_no_device_kv_budget_and_allocation(monkeypatch) -> None:
    cls = vllm_adapter.Qwen38ForCausalLM
    monkeypatch.delenv(vllm_adapter.POOL_TOKENS_ENV, raising=False)
    # the flat caches: one context per sequence
    monkeypatch.setenv(vllm_adapter.qsa_paged.PAGED_ENV, "0")
    assert cls.get_max_tokens_all_users(max_model_len=32000, max_num_seqs=1, num_devices=2) == 32000
    # M4 W16c: the paged pool vLLM's block ids address is sized from the launch, one context per sequence, capped by
    # D2's 384k shared pool at TP2 (never below one context)
    monkeypatch.setenv(vllm_adapter.qsa_paged.PAGED_ENV, "1")
    assert cls.get_max_tokens_all_users(max_model_len=32000, max_num_seqs=1, num_devices=2) == 32000
    assert cls.get_max_tokens_all_users(max_model_len=262016, max_num_seqs=1, num_devices=2) == 262016
    assert vllm_adapter.paged_pool_tokens(32000, 2) == 64000
    two_262k = 384_000 if TP_SIZE == 2 else 2 * 262016
    assert vllm_adapter.paged_pool_tokens(262016, 2) == two_262k
    # M4 W14b: a batched launch decodes its lanes on the pool at TP1 / TP2 (D2's cap); TP4's lanes stay flat
    assert vllm_adapter.launch_paged(1)
    assert vllm_adapter.launch_paged(2) is (TP_SIZE != 4)
    batched = two_262k if TP_SIZE != 4 else 2 * 262016
    assert cls.get_max_tokens_all_users(max_model_len=262016, max_num_seqs=2, num_devices=2) == batched
    monkeypatch.setenv(vllm_adapter.POOL_TOKENS_ENV, "100000")
    assert cls.get_max_tokens_all_users(max_model_len=32000, max_num_seqs=1, num_devices=2) == 100000
    assert cls.get_max_tokens_all_users(max_model_len=262016, max_num_seqs=1, num_devices=2) == 262016


def test_no_device_paged_pool_cap_from_the_measurement() -> None:
    """Q3a: the first model keeps D2's 384k TP2 cap; a model at other dims caps at its dtype's default contexts,
    held to the measured free bytes beside the 262,144 build's pool. Q6: one context per sequence for 1..4 sequences."""

    if DIMS.manifest.reference_dims:
        assert vllm_adapter.paged_pool_cap_tp2() == vllm_adapter.PAGED_POOL_TOKENS_TP2 == 384_000
        assert all(vllm_adapter.paged_pool_cap_tp2(seqs=seqs) == 384_000 for seqs in (1, 2, 3, 4))
    # the second model's QSA row with its MTP layer (11 QSA layers x (1,024 + 64) bytes)
    row = 11 * 1_088
    # seqs 2 (the default): Q3a's caps, bf4 2 x 262,144, bf8 2 x 131,072
    assert vllm_adapter.measured_pool_cap("bf4", row) == 2 * 262_144
    assert vllm_adapter.measured_pool_cap("bf8", row) == 2 * 131_072
    # Q6: seqs 1 is one 262,144 context at either dtype; 3 and 4 are one dtype context per sequence
    assert vllm_adapter.measured_pool_cap("bf4", row, 1) == vllm_adapter.measured_pool_cap("bf8", row, 1) == 262_144
    assert vllm_adapter.measured_pool_cap("bf4", row, 3) == 3 * 262_144
    assert vllm_adapter.measured_pool_cap("bf4", row, 4) == 4 * 262_144
    assert vllm_adapter.measured_pool_cap("bf8", row, 3) == 3 * 131_072
    assert vllm_adapter.measured_pool_cap("bf8", row, 4) == 4 * 131_072
    for seqs in (0, 5):
        with pytest.raises(vllm_adapter.Qwen38VLLMError, match="1..4 sequences"):
            vllm_adapter.measured_pool_cap("bf4", row, seqs)
    # the measurement holds the cap: a row that leaves too little beside the 262,144 pool caps below the contexts
    tight = vllm_adapter.measured_pool_cap("bf4", 1 << 20)
    assert 262_144 < tight < 2 * 262_144
    spare = 19_466_000_000 - (4 << 30)
    assert tight == 262_144 + spare // (1 << 20)
    assert vllm_adapter.measured_pool_cap("bf4", 1 << 20, 4) == tight
    # the bf8 measurement holds 4 x 131,072 (609,322 tokens beside the build's pool)
    assert 262_144 + (8_450_000_000 - (4 << 30)) // row > 4 * 131_072


def _pool_blocks(tokens: int, seqs: int, block: int = 2_048, k: int = 4) -> int:
    """vLLM's pool blocks of a launch (``tools/m4/vllm_batch_ref.serve_pool_pages``): the plugin's tokens with the MTP
    lookahead, plus one block per sequence."""

    return -(-(tokens + (k + 1) * seqs + block * seqs) // block)


def _q3a_pool_cap(expert_dtype: str) -> int:
    """Q3a's TP2 cap of the second model (q38fn/main 25076c4b), whatever the sequence count: 2 x the dtype's seqs-2
    context, held at Q3a's 10,880-byte row."""

    wanted = 2 * {"bf4": 262_144, "bf8": 131_072}[expert_dtype]
    held = 262_144 + ({"bf4": 17_841_000_000, "bf8": 8_450_000_000}[expert_dtype] - (4 << 30)) // 10_880
    return min(wanted, held)


@pytest.mark.parametrize("expert_dtype", ["bf4", "bf8"])
def test_no_device_paged_pool_tokens_at_seqs_1_2_are_q3a_s(monkeypatch, expert_dtype) -> None:
    """Q6: the second model's pool tokens (so its block counts) at seqs 1 / 2 equal Q3a's for every context, and seqs
    3 / 4 hold one context per sequence (bf4 4 x 262,080 at the launcher's default)."""

    monkeypatch.delenv(vllm_adapter.POOL_TOKENS_ENV, raising=False)
    monkeypatch.setenv("QWEN38_EXPERT_DTYPE", expert_dtype)
    second = SimpleNamespace(manifest=SimpleNamespace(reference_dims=False), mtp_layers=1)
    monkeypatch.setattr(vllm_adapter, "DIMS", second)
    monkeypatch.setattr(vllm_adapter, "LAYER_PATTERN", ("linear_attention",) * 3 * 10 + ("full_attention",) * 10)
    monkeypatch.setattr(vllm_adapter, "LANES_IMAGE_BYTES_PER_DEVICE_SLOPE", 10_880)
    monkeypatch.setattr(vllm_adapter, "TP_SIZE", 2)
    from models.demos.blackhole.qwen38_flash_next.ttnn import model_experts

    monkeypatch.setattr(model_experts, "DIMS", second)
    assert vllm_adapter.paged_pool_bytes_per_token() == 11_968
    old_cap = _q3a_pool_cap(expert_dtype)
    for context in (4_096, 32_704, 131_008, 131_072, 262_080, 262_144, 300_000, 524_288, 1_048_576):
        for seqs in (1, 2):
            old = max(min(context * seqs, old_cap), context)
            assert vllm_adapter.paged_pool_tokens(context, seqs) == old, (context, seqs)
            assert _pool_blocks(vllm_adapter.paged_pool_tokens(context, seqs), seqs) == _pool_blocks(old, seqs)
    default = 262_080 if expert_dtype == "bf4" else 131_008
    for seqs in (3, 4):
        assert vllm_adapter.paged_pool_tokens(default, seqs) == seqs * default
    # the served pools (the logged blocks): bf4 262,080 x 1 / 2 -> 129 / 258 (measured), x 4 -> 516; bf8 131,008 x 2
    # -> 130 (measured)
    if expert_dtype == "bf4":
        assert [_pool_blocks(vllm_adapter.paged_pool_tokens(262_080, s), s) for s in (1, 2, 4)] == [129, 258, 516]
    else:
        assert _pool_blocks(vllm_adapter.paged_pool_tokens(131_008, 2), 2) == 130


def test_no_device_paged_pool_geometry_from_the_launch(monkeypatch) -> None:
    """configure_paged_pool: page = vLLM's block size, pool = the plugin's block count, the table sized from the
    chain's allocated context (the resident build holding max_model_len, not max_model_len itself)."""

    import sys

    qp = vllm_adapter.qsa_paged
    for name in (qp.PAGED_ENV, qp.PAGE_SIZE_ENV, qp.POOL_PAGES_ENV):
        monkeypatch.delenv(name, raising=False)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=2048), model_config=SimpleNamespace(max_model_len=32704)
    )
    monkeypatch.setattr(vllm_adapter, "launch_vllm_config", lambda: config)
    worker = SimpleNamespace(get_num_available_blocks_tt=lambda cfg, devices: 18)
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin", SimpleNamespace(worker=worker))
    monkeypatch.setitem(sys.modules, "vllm_tt_plugin.worker", worker)
    mesh = SimpleNamespace(get_num_devices=lambda: TP_SIZE)
    paging = vllm_adapter.configure_paged_pool(mesh)
    assert (paging.page_size, paging.num_pages, paging.allocated_context) == (2048, 18, 32768)
    assert paging.max_blocks == qp.paged_table_width(32768, 2048)
    assert (vllm_adapter.os.environ[qp.PAGE_SIZE_ENV], vllm_adapter.os.environ[qp.POOL_PAGES_ENV]) == ("2048", "18")
    config.cache_config.block_size = 16  # vLLM's default: below the pool's minimum page
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="--block-size 2048"):
        vllm_adapter.configure_paged_pool(mesh)
    monkeypatch.setenv(qp.PAGED_ENV, "0")
    assert vllm_adapter.configure_paged_pool(mesh) is None
    adapter, _ = make_adapter()
    assert adapter.allocate_kv_cache((10, 1, 64, 256), torch.bfloat16, 12) == []


# -- prefill / decode dispatch ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("length", [1, 5, 16, 17, 40, 300])
def test_no_device_greedy_request_matches_the_model(length) -> None:
    adapter, chain = make_adapter()
    ids = prompt(length)
    assert generate(adapter, ids, 6) == reference(ids, 6)
    assert chain.inputs == ids + reference(ids, 6)[:-1]  # the last token sits unconsumed in the row
    record = adapter.sequence.last_prefill
    # a fresh chain is at position 0: the first request extends the empty sequence (the server's rule), no reset
    assert (record.reuse, record.prefix_reused, record.prompt_tokens) == ("extends", 0, length)
    assert chain.resets == 0
    # the chunk prefill takes every token but the last once they fill CHUNK_PREFILL_MIN_ROWS rows
    assert bool(chain.chunk_calls) == (length - 1 >= 16)
    assert chain.guard_depth == 0


def test_no_device_greedy_decode_does_not_rewrite_the_token_row() -> None:
    adapter, chain = make_adapter()
    ids = prompt(40)
    out, _ = prefill(adapter, ids, sampling_params=greedy_params())
    assert out.dtype == torch.int32 and tuple(out.shape) == (1, 1)
    chain.log.clear()
    decode(adapter, int(out[0, 0]), len(ids), sampling_params=greedy_params())
    assert not [entry for entry in chain.log if entry.startswith("write:")]
    assert chain.log == ["head:0", "tail:0", "read"]


def test_no_device_host_sampling_returns_masked_logits_and_writes_vllms_token() -> None:
    adapter, chain = make_adapter()
    ids = prompt(23)
    logits, deltas = prefill(adapter, ids)
    assert logits.dtype == torch.float32 and tuple(logits.shape) == (1, 1, VOCAB_SIZE)
    assert torch.equal(deltas, torch.zeros(1, dtype=torch.long))
    assert torch.isneginf(logits[0, 0, TOKENIZER_SIZE:]).all()
    assert int(logits[0, -1].argmax()) == next_token(ids)
    sampled = 4242  # vLLM's host sampler chose another token than the device argmax
    chain.log.clear()
    logits = decode(adapter, sampled, len(ids))
    assert chain.log[0] == f"write:{sampled}" and chain.inputs[-1] == sampled
    assert int(logits[0, -1].argmax()) == next_token(ids + [sampled])


def test_no_device_a_host_step_after_a_greedy_step_rewrites_only_when_the_token_differs() -> None:
    adapter, chain = make_adapter()
    ids = prompt(20)
    out, _ = prefill(adapter, ids, sampling_params=greedy_params())
    first = int(out[0, 0])
    chain.log.clear()
    decode(adapter, first + 1, len(ids))  # a host-sampled step (logits) whose token is not the row's
    assert chain.log[0] == f"write:{first + 1}"


def test_no_device_prefill_without_mrope_returns_the_bare_output() -> None:
    adapter, _ = make_adapter(mrope=False)
    out = prefill(adapter, prompt(3), sampling_params=greedy_params())
    assert isinstance(out, torch.Tensor) and tuple(out.shape) == (1, 1)


def test_no_device_uses_mrope_reads_the_text_configs_rope_parameters() -> None:
    assert not vllm_adapter.uses_mrope(SimpleNamespace())
    text = SimpleNamespace(rope_parameters={"mrope_section": [11, 11, 10], "rope_type": "default"})
    assert vllm_adapter.uses_mrope(SimpleNamespace(text_config=text))
    assert vllm_adapter.uses_mrope(SimpleNamespace(rope_scaling={"mrope_section": [1]}))
    assert not vllm_adapter.uses_mrope(SimpleNamespace(text_config=SimpleNamespace(rope_parameters={"rope_type": "x"})))


# -- multi-turn prefix reuse -----------------------------------------------------------------------------------------


def test_no_device_a_continuation_prefills_only_its_new_tokens() -> None:
    adapter, chain = make_adapter()
    first = prompt(300)
    out = generate(adapter, first, 8)
    adapter.release_request(0)
    second = first + out + prompt(50, seed=3)  # the next turn: the whole history, then the new user turn
    resets = chain.resets
    chain.chunk_calls.clear()
    assert generate(adapter, second, 4) == reference(second, 4)
    record = adapter.sequence.last_prefill
    assert record.reuse == "extends" and record.prefix_reused == len(first) + 7
    assert chain.resets == resets
    assert chain.chunk_calls == [(len(first) + 7, len(second) - len(first) - 7 - 1)]
    assert chain.inputs[: len(second)] == second


def test_no_device_a_rerendered_history_restores_the_prompt_end_snapshot() -> None:
    adapter, chain = make_adapter()
    first = prompt(200)
    generate(adapter, first, 5)
    adapter.release_request(0)
    # the template re-renders the assistant turn (thinking stripped): the history diverges after the first prompt
    second = first[:-1] + prompt(30, seed=9)
    assert generate(adapter, second, 3) == reference(second, 3)
    record = adapter.sequence.last_prefill
    assert record.reuse == "snapshot" and record.prefix_reused == len(first) - 1


def test_no_device_an_unrelated_prompt_resets_and_reuse_can_be_turned_off() -> None:
    adapter, chain = make_adapter()
    generate(adapter, prompt(50), 3)
    resets = chain.resets
    generate(adapter, prompt(50, seed=5), 3)
    assert adapter.sequence.last_prefill.reuse == "reset" and chain.resets == resets + 1
    off, chain = make_adapter(prefix_reuse=False)
    ids = prompt(40)
    out = generate(off, ids, 3)
    generate(off, ids + out + [7, 8, 9], 2)
    assert off.sequence.last_prefill.reuse == "reset" and chain.resets == 2


def test_no_device_resending_the_same_prompt_resets() -> None:
    """A prompt equal to the committed sequence cannot be met (its first output token was sampled long ago)."""

    adapter, chain = make_adapter()
    ids = prompt(30)
    generate(adapter, ids, 1)
    assert generate(adapter, ids, 3) == reference(ids, 3)
    assert adapter.sequence.last_prefill.reuse in ("reset", "snapshot")


# -- request bookkeeping and refusals --------------------------------------------------------------------------------


def test_no_device_release_request_keeps_the_device_state_and_ends_the_request() -> None:
    adapter, chain = make_adapter()
    ids = prompt(10)
    out = generate(adapter, ids, 2)
    log = list(chain.log)
    adapter.release_request(0)
    assert chain.log == log  # nothing ran
    with pytest.raises(Qwen38ChatChainError, match="without a prefill"):
        decode(adapter, out[-1], len(ids) + 1)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="slot"):
        adapter.release_request(1)


@pytest.mark.parametrize(
    "environ, parent, refused",
    [
        ({}, object(), True),  # vLLM's default: a forked EngineCore
        ({"VLLM_WORKER_MULTIPROC_METHOD": "fork"}, object(), True),
        ({"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}, object(), False),
        ({}, None, False),  # no parent process: the engine runs in-process
    ],
)
def test_no_device_a_forked_engine_core_is_refused(environ, parent, refused) -> None:
    call = lambda: vllm_adapter.require_spawned_engine(environ, parent=parent)  # noqa: E731
    if refused:
        with pytest.raises(vllm_adapter.Qwen38VLLMError, match="VLLM_WORKER_MULTIPROC_METHOD=spawn"):
            call()
    else:
        call()


def test_no_device_step_timing_splits_inside_and_between_decode_calls(caplog) -> None:
    clock = iter(float(value) for value in range(1000))
    adapter, _ = make_adapter()
    timing = vllm_adapter.Qwen38StepTiming(clock=lambda: next(clock))
    timing.prefill_done(timing.start())  # prefill: start 0, done 1
    for _ in range(3):  # each step: 1 s between calls, 1 s inside
        timing.step_done(timing.start())
    assert timing.summary() == {
        "decode_steps": 3,
        "prefill_s": 1.0,
        "inside_ms_per_step": 1000.0,
        "between_ms_per_step": 1000.0,
    }
    # the adapter starts a fresh record per prefill and logs it at release_request (under vLLM's logger tree)
    generate(adapter, prompt(20), 4)
    assert adapter.timing.steps == 3 and adapter.timing.prefill_s >= 0.0
    with caplog.at_level("INFO", logger="vllm.qwen38_flash_next"):
        adapter.release_request(0)
    assert "qwen38 request timing" in caplog.text and "'decode_steps': 3" in caplog.text
    assert adapter.timing.steps == 0 and adapter.timing.last_return is None


def test_no_device_a_position_mismatch_fails_the_sequence_until_the_next_prefill() -> None:
    adapter, chain = make_adapter()
    ids = prompt(12)
    out, _ = prefill(adapter, ids, sampling_params=greedy_params())
    with pytest.raises(Qwen38ChatChainError, match="position"):
        decode(adapter, int(out[0, 0]), len(ids) + 3)
    chain.fail_next_head = True
    with pytest.raises(RuntimeError, match="device fault"):
        decode(adapter, int(out[0, 0]), len(ids))
    assert adapter.sequence.failed
    with pytest.raises(Qwen38ChatChainError, match="failed earlier"):
        decode(adapter, int(out[0, 0]), len(ids))
    resets = chain.resets
    assert generate(adapter, ids + [5], 2) == reference(ids + [5], 2)  # a failed sequence never reuses: it resets
    assert chain.resets == resets + 1 and not adapter.sequence.failed


@pytest.mark.parametrize(
    "extra, error, message",
    [
        (dict(reset_batch=True), TypeError, "reset_batch"),
        (dict(reload_inputs=False), vllm_adapter.Qwen38VLLMError, "reload_inputs"),
        (dict(slot_remap=[1]), vllm_adapter.Qwen38VLLMError, "slot_remap"),
        (dict(spec_mode="verify"), vllm_adapter.Qwen38VLLMError, "speculative"),
        (dict(defer_device_sampling=True), vllm_adapter.Qwen38VLLMError, "deferred"),
        (dict(rope_deltas_all_users=torch.tensor([3])), vllm_adapter.Qwen38VLLMError, "rope"),
        (dict(tokens=torch.tensor([[1], [2]])), vllm_adapter.Qwen38VLLMError, r"\[1, 1\]"),
        (dict(start_pos=torch.tensor([-1])), vllm_adapter.Qwen38VLLMError, "inactive"),
    ],
)
def test_no_device_decode_refuses_what_it_does_not_serve(extra, error, message) -> None:
    adapter, chain = make_adapter()
    ids = prompt(8)
    out, _ = prefill(adapter, ids, sampling_params=greedy_params())
    log = list(chain.log)
    with pytest.raises(error, match=message):
        decode(adapter, int(out[0, 0]), len(ids), **extra)
    assert chain.log == log and not adapter.sequence.failed
    decode(adapter, int(out[0, 0]), len(ids), slot_remap=[0], rope_deltas_all_users=torch.tensor([0]))


@pytest.mark.parametrize(
    "ids, message",
    [
        ([1, 2, IMAGE_TOKEN_ID, 3], "image"),
        ([1, TOKENIZER_SIZE + 1], "prompt ids"),
    ],
)
def test_no_device_prefill_refuses_image_and_out_of_vocabulary_prompts(ids, message) -> None:
    adapter, chain = make_adapter()
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=message):
        prefill(adapter, ids)
    assert chain.log == []


def test_no_device_prefill_refuses_a_batch_or_a_foreign_slot() -> None:
    adapter, _ = make_adapter()
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=r"\[1, T\]"):
        adapter.prefill_forward(tokens=torch.ones(2, 4, dtype=torch.long), prompt_lens=[4, 4], start_pos=[0, 0])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="empty_slots"):
        adapter.prefill_forward(tokens=torch.ones(1, 4, dtype=torch.long), prompt_lens=[4], empty_slots=[1])


def test_no_device_prefill_accepts_a_nonzero_start_with_the_whole_history() -> None:
    """A resumed request (or a prefix hit) arrives with start_pos > 0 and the history from 0: met from the device."""

    adapter, chain = make_adapter()
    ids = prompt(64)
    tokens = torch.tensor([ids])
    out, _ = adapter.prefill_forward(
        tokens=tokens, start_pos=[32], prompt_lens=[64], sampling_params=greedy_params(), empty_slots=[0]
    )
    assert int(out[0, 0]) == next_token(ids) and chain.inputs == ids


# -- sampling parameters ---------------------------------------------------------------------------------------------


def fp32(value: float) -> float:
    """What the plugin hands the adapter: its fp32 sampling tensor's ``tolist()``."""

    return float(torch.tensor(value, dtype=torch.float32))


def sampled_params(temperature=0.7, top_k=20, top_p=0.95, seed=7, **overrides):
    """A device-routed sampled row as the plugin passes it (fp32 floats, the seed or None)."""

    return greedy_params(temperature=[fp32(temperature)], top_k=[top_k], top_p=[fp32(top_p)], seed=[seed], **overrides)


def vllm_sampled(adapter, ids, steps, params, *, prefill_params="same"):
    """vLLM's loop for one device-sampled request: prefill, then decode the token vLLM received."""

    out, _ = prefill(adapter, ids, sampling_params=params if prefill_params == "same" else prefill_params)
    tokens = [int(out.reshape(-1)[0]) if out.dim() == 2 else int(out[0, -1].argmax())]
    position = len(ids)
    while len(tokens) < steps:
        out = decode(adapter, tokens[-1], position, sampling_params=params)
        tokens.append(int(out.reshape(-1)[0]))
        position += 1
    return tokens


def server_sampled(ids, steps, parameters, *, device_sampler: bool = True):
    """The chat server's sampled request on the same fake device: ``Qwen38ChatSession.complete`` (its device loop,
    or its host loop when the device sampler refuses the policy)."""

    chain = FakeChain(spread=True, device_sampler=device_sampler)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    request = sampling_step.Qwen38SamplingRequest(parameters=parameters)
    completion = session.complete(list(ids), steps, stop_ids=(), sampling=request)
    return list(completion.token_ids), request


def server_parameters(temperature=0.7, top_k=20, top_p=0.95, seed=7):
    return Qwen38SamplingParameters(temperature=temperature, top_p=top_p, top_k=top_k, presence_penalty=0.0, seed=seed)


def test_no_device_the_plugins_fp32_parameters_come_back_as_the_clients_decimals() -> None:
    assert fp32(0.7) != 0.7 and vllm_adapter.fp32_decimal(fp32(0.7)) == 0.7
    for value in (0.95, 0.6, 1.0, 0.123, 1.5, 0.0):
        assert vllm_adapter.fp32_decimal(fp32(value)) == value
    row = vllm_adapter.Qwen38VLLMSamplingRow.from_params(sampled_params(temperature=0.7, top_p=0.8, seed=None))
    assert (row.temperature, row.top_k, row.top_p, row.seed, row.greedy) == (0.7, 20, 0.8, None, False)
    assert vllm_adapter.Qwen38VLLMSamplingRow.from_params(greedy_params(temperature=torch.tensor([0.0]))).greedy


def test_no_device_the_sampling_request_is_the_servers() -> None:
    request = vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(sampled_params()))
    assert request.parameters == server_parameters()
    assert vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(greedy_params())) is None
    # top_k 1: the plugin forces top_p 0 (its sampler's argmax workaround); the server's policy takes top_p 1
    one = vllm_adapter.sampling_request(
        vllm_adapter.Qwen38VLLMSamplingRow.from_params(sampled_params(top_k=1, top_p=0.0))
    )
    assert (one.parameters.top_k, one.parameters.top_p) == (1, 1.0)
    # vLLM's seed None: a fresh seed, as the server draws its own; out-of-range seeds fold into [0, 2**63)
    assert vllm_adapter.request_seed(None, draw=lambda bound: bound - 1) == 2**63 - 1
    assert vllm_adapter.request_seed(2**63 + 5) == 5 and vllm_adapter.request_seed(7) == 7
    unseeded = vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(sampled_params(seed=None)))
    assert 0 <= unseeded.parameters.seed < 2**63


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(repetition_penalty=[1.1]), "penalt"),
        (dict(presence_penalty=[0.5]), "penalt"),
        (dict(frequency_penalty=[0.5]), "penalt"),
        (dict(enable_log_probs=[True]), "logprobs"),
        (dict(top_k=[0]), "top_k 0"),
        (dict(top_k=[33]), "top_k 33"),
        (dict(temperature=[0.7, 0.7]), "one row"),
    ],
)
def test_no_device_what_the_capabilities_keep_on_the_host_is_refused_before_the_device(
    overrides, message, monkeypatch
) -> None:
    monkeypatch.setenv("QWEN38_DEVICE_PENALTIES", "0")  # D31: the switch-off behaviour (on: test_d28_penalties_no_device)
    adapter, chain = make_adapter()
    params = sampled_params()
    vars(params).update(overrides)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=message):
        prefill(adapter, prompt(5), sampling_params=params)
    assert chain.log == [] and chain.sampling.begun == 0


@pytest.mark.parametrize("length", [5, 40, 300])
@pytest.mark.parametrize(
    "parameters",
    [
        dict(temperature=0.7, top_k=20, top_p=0.95, seed=7),
        dict(temperature=1.0, top_k=32, top_p=1.0, seed=123),
        dict(temperature=0.6, top_k=5, top_p=0.8, seed=2**40),
    ],
    ids=["t0.7-k20-p0.95", "t1-k32", "t0.6-k5-p0.8"],
)
def test_no_device_a_device_sampled_request_is_the_servers_token_for_token(length, parameters, caplog) -> None:
    ids = prompt(length)
    expected, server_request = server_sampled(ids, 12, server_parameters(**parameters))
    adapter, chain = make_adapter(spread=True)
    with caplog.at_level("INFO", logger="vllm.qwen38_flash_next"):
        tokens = vllm_sampled(adapter, ids, 12, sampled_params(**parameters))
    assert tokens == expected
    # the same draws in the same order: the first before the prompt's last TAIL, then one behind each HEAD
    assert chain.sampling.sampler.uniforms == server_request.uniforms[: len(chain.sampling.sampler.uniforms)]
    assert len(chain.sampling.sampler.uniforms) == 12
    request = adapter.sequence.sampling_request
    assert request.parameters == server_parameters(**parameters) and adapter.sequence.device_draws
    # the device draws, not the argmax: the greedy request on the same device differs
    greedy, _ = make_adapter(spread=True)
    assert vllm_sampled(greedy, ids, 12, greedy_params()) != tokens
    assert [r.message for r in caplog.records].count(
        f"qwen38 sampling (request): the device sampler, {sampling_step.parameters_as_dict(request.parameters)}"
    ) == 1
    # the device token is read like a greedy one; the candidate row only once, for the first draw's check
    assert chain.log.count("row") == 1


def test_no_device_a_refused_policy_takes_the_servers_host_loop(caplog) -> None:
    # temperature above the device table's range: the plugin routes the row to the device (top_k 20), the device
    # sampler refuses it, and the server's host loop samples it from the candidate row with the request's generator
    ids = prompt(40)
    expected, _ = server_sampled(ids, 10, server_parameters(temperature=5.0))
    adapter, chain = make_adapter(spread=True)
    with caplog.at_level("INFO", logger="vllm.qwen38_flash_next"):
        tokens = vllm_sampled(adapter, ids, 10, sampled_params(temperature=5.0))
    assert tokens == expected
    assert not adapter.sequence.device_draws and chain.sampling.sampler.policy.greedy
    warnings = [r.message for r in caplog.records if "host loop" in r.message]
    assert len(warnings) == 1 and "temperature 5.0 above" in warnings[0]
    # every sampled token is written into the token row before HEAD consumes it
    assert chain.inputs[len(ids) :] == tokens[:-1]


def test_no_device_requests_alternate_between_greedy_and_sampled() -> None:
    adapter, chain = make_adapter(spread=True)
    ids = prompt(30)
    sampled = vllm_sampled(adapter, ids, 6, sampled_params())
    adapter.release_request(0)
    assert adapter.sequence.sampling_request is None
    greedy = vllm_sampled(adapter, ids, 6, greedy_params())
    assert chain.sampling.sampler.policy.greedy  # the greedy request rewrote the policy
    reference_adapter, _ = make_adapter(spread=True)
    assert greedy == vllm_sampled(reference_adapter, ids, 6, greedy_params())
    adapter.release_request(0)
    assert vllm_sampled(adapter, ids, 6, sampled_params()) == sampled  # same seed, same tokens
    assert chain.sampling.begun == 3


def test_no_device_a_request_moved_to_the_device_mid_request_begins_its_draws(caplog) -> None:
    adapter, chain = make_adapter(spread=True)
    ids = prompt(20)
    with caplog.at_level("INFO", logger="vllm.qwen38_flash_next"):
        tokens = vllm_sampled(adapter, ids, 5, sampled_params(), prefill_params=None)  # prefill on vLLM's host
    assert adapter.sequence.device_draws and not chain.sampling.sampler.policy.greedy
    assert len(chain.sampling.sampler.uniforms) == 1 + 4  # begun at the first decode, then one per decode
    assert any("from this step on" in r.message for r in caplog.records)
    assert len(tokens) == 5


def test_no_device_a_wrong_first_draw_fails_the_sequence() -> None:
    adapter, chain = make_adapter(spread=True)
    chain.sampling.sampler.corrupt_next = True  # the request's first draw lands wrong on the device
    with pytest.raises(Qwen38ChatChainError, match="first token"):
        prefill(adapter, prompt(40), sampling_params=sampled_params(temperature=1.0, top_k=32, top_p=1.0))
    assert adapter.sequence.failed


def test_no_device_every_request_writes_the_device_samplers_greedy_policy_first() -> None:
    adapter, chain = make_adapter()
    generate(adapter, prompt(20), 2)
    generate(adapter, prompt(20, seed=1), 2)
    assert chain.sampling.begun == 2
    plain, chain = make_adapter(device_sampler=False)
    generate(plain, prompt(20), 2)
    assert chain.sampling.begun == 0


# -- warmup and shutdown ---------------------------------------------------------------------------------------------


def test_no_device_warmup_runs_one_smoke_and_leaves_position_zero() -> None:
    adapter, chain = make_adapter()
    adapter.warmup_model_prefill(enable_trace=False, kv_cache=[], can_sample_on_device=True)
    adapter.warmup_model_decode(
        enable_trace=False, kv_cache=[], max_batch_size=1, num_blocks=1, can_sample_on_device=True
    )
    assert chain.inputs == [] and chain.resets == 1  # the smoke ran from the fresh chain, then reset
    assert any(entry.startswith("gather:") for entry in chain.log) and "read" in chain.log
    log = list(chain.log)
    adapter.warmup_model_decode(
        enable_trace=True, kv_cache=[], max_batch_size=1, num_blocks=1, can_sample_on_device=True
    )
    assert chain.log == log  # once
    assert not adapter.sequence.active
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="max_batch_size"):
        adapter.warmup_model_decode(max_batch_size=2)


def test_no_device_release_persistent_capture_closes_once_and_not_after_a_failure() -> None:
    adapter, chain = make_adapter()
    adapter.release_persistent_capture()
    adapter.release_persistent_capture()
    assert chain.log.count("close") == 1
    failed, chain = make_adapter()
    failed.sequence.failed = True
    failed.release_persistent_capture()
    assert "close" not in chain.log


# -- settings and construction ---------------------------------------------------------------------------------------


def test_no_device_settings_from_the_environment(tmp_path) -> None:
    config = SimpleNamespace(_name_or_path=str(tmp_path))
    settings = vllm_adapter.Qwen38VLLMSettings.from_env(config, 32000, environ={})
    assert settings.checkpoint == tmp_path
    assert settings.allocated_context == 32768
    assert settings.cache_label == f"c32768-p150-x2-tp{TP_SIZE}"
    assert settings.cache_root == Path(vllm_adapter.DEFAULT_CACHE_ROOT)
    assert (settings.verify_route, settings.prefix_reuse, settings.device_sampler, settings.warmup_smoke) == (
        True,
        True,
        True,
        True,
    )
    assert not hasattr(settings, "command_queues")  # V5: two queues, no override
    environ = {
        vllm_adapter.CACHE_ROOT_VARIABLE: "/caches",
        vllm_adapter.VERIFY_ROUTE_VARIABLE: "0",
        vllm_adapter.PREFIX_REUSE_VARIABLE: "0",
        vllm_adapter.HARDWARE_PROFILE_VARIABLE: "p150-x2-tp1",
    }
    other = vllm_adapter.Qwen38VLLMSettings.from_env(config, 40000, environ=environ)
    assert other.allocated_context == 65536 and other.cache_label == "c65536-p150-x2-tp1"
    assert (other.verify_route, other.prefix_reuse) == (False, False)


@pytest.mark.parametrize(
    "environ, message",
    [
        ({vllm_adapter.PREFIX_REUSE_VARIABLE: "yes"}, "0 or 1"),
        ({vllm_adapter.CHECKPOINT_VARIABLE: "/nonexistent/checkpoint"}, "local directory"),
    ],
)
def test_no_device_settings_refuse_by_name(tmp_path, environ, message) -> None:
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=message):
        vllm_adapter.Qwen38VLLMSettings.from_env(SimpleNamespace(_name_or_path=str(tmp_path)), 1000, environ=environ)


def test_no_device_allocated_context_follows_max_model_len() -> None:
    limit = Qwen38ResidentContext(32768).context_limit
    assert vllm_adapter.allocated_context_for(limit) == 32768
    assert vllm_adapter.allocated_context_for(limit + 1) == 65536
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="exceeds"):
        vllm_adapter.allocated_context_for(10**7)


def test_no_device_the_chain_under_vllm_is_the_servers_without_mtp_or_lock_proof(tmp_path) -> None:
    settings = vllm_adapter.Qwen38VLLMSettings.from_env(SimpleNamespace(_name_or_path=str(tmp_path)), 1000, environ={})
    config = settings.chain_config()
    assert (config.sampling, config.device_sampler, config.mtp, config.prefill_mode) == (True, True, None, "chunked")
    assert config.verify_locks is False and config.verify_route is True
    assert config.command_queues == 2
    assert config.component_cache_root == settings.cache_root / "caches" / settings.cache_label / "components"
    plan = chain_build.chain_plan(config, streamed_wanted=lambda: True, slab_rows_from_env=lambda: (2048, 512))
    if TP_SIZE != 4:
        assert (plan.command_queues, plan.streamed_prefill_cq, plan.streamed_prefill) == (2, 1, True)
        with pytest.raises(chain_build.Qwen38ChainConfigError, match="num_command_queues"):
            chain_build.chain_plan(settings.chain_config(command_queues=1))
    assert settings.chain_config(mtp=4).device_sampler is False  # the MTP chain samples on the host


@pytest.mark.parametrize("queues", [1, 3])
def test_no_device_the_adapter_refuses_anything_but_two_queues(queues) -> None:
    vllm_adapter.require_two_command_queues(2)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="needs 2 command queues") as caught:
        vllm_adapter.require_two_command_queues(queues)
    assert """--additional-config '{"tt": {"num_command_queues": 2, ...}}'""" in str(caught.value)


def test_no_device_probe_command_queues(monkeypatch) -> None:
    import ttnn

    def refuse(mesh, cq_id):
        raise RuntimeError("TT_FATAL: cq_id 1 is out of range\nbacktrace")

    monkeypatch.setattr(ttnn, "record_event", refuse)
    assert vllm_adapter.probe_command_queues(object()) == 1
    synchronized = []
    monkeypatch.setattr(ttnn, "record_event", lambda mesh, cq_id: ("event", cq_id))
    monkeypatch.setattr(ttnn, "event_synchronize", synchronized.append)
    assert vllm_adapter.probe_command_queues(object()) == 2
    assert synchronized == [("event", 1)]


def _fake_vllm_config(monkeypatch, config) -> None:
    import sys
    import types

    vllm = types.ModuleType("vllm")
    vllm_config = types.ModuleType("vllm.config")
    vllm_config.get_current_vllm_config_or_none = lambda: config
    vllm.config = vllm_config
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", vllm_config)


@pytest.mark.parametrize(
    "additional, expected",
    [
        (None, 1),
        ({}, 1),
        ({"tt": {}}, 1),
        ({"tt": {"num_command_queues": 1}}, 1),
        ({"tt": {"num_command_queues": 2}}, 2),
    ],
)
def test_no_device_launch_command_queues_from_vllm_config(monkeypatch, additional, expected) -> None:
    _fake_vllm_config(monkeypatch, SimpleNamespace(additional_config=additional))
    assert vllm_adapter.launch_command_queues() == expected
    monkeypatch.setattr(vllm_adapter, "probe_command_queues", lambda mesh: pytest.fail("probed with a config"))
    assert vllm_adapter.mesh_command_queues(object()) == expected


@pytest.mark.parametrize("bad", [0, 3, True, "2", 2.0])
def test_no_device_launch_command_queues_refuses_bad_values(monkeypatch, bad) -> None:
    _fake_vllm_config(monkeypatch, SimpleNamespace(additional_config={"tt": {"num_command_queues": bad}}))
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="num_command_queues"):
        vllm_adapter.launch_command_queues()


def test_no_device_no_current_config_probes_the_mesh(monkeypatch) -> None:
    _fake_vllm_config(monkeypatch, None)
    assert vllm_adapter.launch_command_queues() is None
    monkeypatch.setattr(vllm_adapter, "probe_command_queues", lambda mesh: 2)
    assert vllm_adapter.mesh_command_queues(object()) == 2


def test_no_device_class_meets_vllm_text_generation_checks() -> None:
    """vLLM's registry admits the class only with __init__(vllm_config=...) and callable embed_input_ids / forward
    (input_ids, positions) / compute_logits (interfaces_base); mirrored here without vLLM."""

    import inspect

    cls = vllm_adapter.Qwen38ForCausalLM
    assert "vllm_config" in inspect.signature(cls.__init__).parameters
    assert "prefix" in inspect.signature(cls.__init__).parameters
    forward = inspect.signature(cls.forward).parameters
    assert "input_ids" in forward and "positions" in forward
    assert callable(cls.embed_input_ids) and callable(cls.compute_logits)


def test_no_device_initialize_builds_through_the_chain_plan(monkeypatch, tmp_path) -> None:
    """The factory's wiring with the device steps stubbed: settings from the environment, the probed queue count, the
    lock proof off, the mesh adopted, the plan given to build_chain, the session checked."""

    from ttnn.tools import trace_allocation_tracker

    from models.demos.blackhole.qwen38_flash_next.tools import runtime_admission

    monkeypatch.setattr(trace_allocation_tracker, "TRACE_ALLOC_TRACKING", True)
    monkeypatch.setenv(vllm_adapter.CACHE_ROOT_VARIABLE, str(tmp_path / "cache"))
    monkeypatch.delenv(vllm_adapter.CHECKPOINT_VARIABLE, raising=False)
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles

    # the default profile is p150-x2-tp<TP>, which exists for TP1/TP2 only: name a public profile of this TP
    profile_name = next(name for name, entry in hardware_profiles.HARDWARE_PROFILES.items() if entry.tp_size == TP_SIZE)
    monkeypatch.setenv(vllm_adapter.HARDWARE_PROFILE_VARIABLE, profile_name)
    seen: dict = {}
    chain = FakeChain()
    monkeypatch.setattr(vllm_adapter, "launch_command_queues", lambda: None)
    probed = {"queues": 1}
    monkeypatch.setattr(vllm_adapter, "probe_command_queues", lambda mesh: probed["queues"])
    monkeypatch.setattr(runtime_admission, "checkout_identity", lambda: {"identity": True})

    def adopt(config, mesh, *, hardware_profile=None):
        seen["adopt"] = (config, mesh, hardware_profile.lane)
        return {"physical_ids": list(range(TP_SIZE)), "route_verified": True}

    def prepare(config, *, physical_ids, identity, marker):
        seen["prepare"] = (physical_ids, identity)
        return "prepared"

    def build(plan, prepared, mesh, *, marker, warm_hook=None, **lanes):
        seen["plan"] = plan
        seen["lanes"] = lanes.get("lanes")
        return chain

    monkeypatch.setattr(chain_build, "adopt_mesh", adopt)
    monkeypatch.setattr(chain_build, "prepare_chain_cpu", prepare)
    monkeypatch.setattr(chain_build, "build_chain", build)
    monkeypatch.setattr(chain_build, "check_chain", lambda plan, chain, session: seen.setdefault("checked", True))
    hf_config = SimpleNamespace(
        _name_or_path=str(tmp_path), text_config=SimpleNamespace(rope_parameters={"mrope_section": [11, 11, 10]})
    )
    # a one-queue mesh fails fast: before the mesh is adopted or a file is touched, naming the launch fix
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="num_command_queues"):
        vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 1, max_seq_len=8192)
    assert seen == {} and not (tmp_path / "cache").exists()
    probed["queues"] = 2
    adapter = vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 1, max_seq_len=8192)
    config, mesh, lane = seen["adopt"]
    assert mesh == "mesh" and config.verify_locks is False and config.command_queues == 2
    assert seen["prepare"] == (list(range(TP_SIZE)), {"identity": True})
    assert seen["plan"].config is config and seen["plan"].mtp_ple_early is False
    assert seen["plan"].command_queues == 2 or TP_SIZE == 4
    assert seen["checked"] and adapter.mrope and adapter.sequence.chain is chain
    assert (tmp_path / "cache" / "caches" / "bf4-experts").is_dir()
    assert type(adapter) is vllm_adapter.Qwen38ForCausalLM and seen["plan"].config.mtp is None
    # vLLM's mtp method (the worker loads under its config): the MTP class on the server's MTP chain
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp

    speculative = SimpleNamespace(method="mtp", num_speculative_tokens=4)
    monkeypatch.setattr(vllm_adapter, "launch_speculative_config", lambda: speculative)
    adapter = vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 1, max_seq_len=8192)
    assert type(adapter) is qwen38_vllm_mtp.Qwen38MTPForCausalLM and seen["plan"].config.mtp == 4
    speculative.num_speculative_tokens = 2  # spec_plan refuses it at config time; the factory refuses it too
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="num_speculative_tokens"):
        vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 1, max_seq_len=8192)
    # --max-num-seqs above 1: with speculation the MTP lanes class (M4 W20) on the MTP chain with B MTP lanes, else
    # the batched class (M4 W15) on the chain with B plain lanes
    speculative.num_speculative_tokens = 4
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch, qwen38_vllm_mtp_batch

    ext = SimpleNamespace(lanes=2, lane_layout=SimpleNamespace(allocated_context=8192))
    monkeypatch.setattr(
        qwen38_vllm_mtp_batch.Qwen38MTPBatchForCausalLM, "lanes_extension", classmethod(lambda cls, b: ext)
    )
    if qwen38_vllm_mtp.mtp_lanes_served():
        adapter = vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 2, max_seq_len=8192)
        assert type(adapter) is qwen38_vllm_mtp_batch.Qwen38MTPBatchForCausalLM and seen["lanes"] is ext
        assert adapter.lanes.lanes == 2 and seen["plan"].config.mtp == 4
    else:  # TP4: unchanged, refused
        with pytest.raises(vllm_adapter.Qwen38VLLMError, match="speculative decoding"):
            vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 2, max_seq_len=8192)
    monkeypatch.setattr(vllm_adapter, "launch_speculative_config", lambda: None)
    monkeypatch.setattr(qwen38_vllm_batch.Qwen38BatchForCausalLM, "lanes_extension", classmethod(lambda cls, b: ext))
    adapter = vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 2, max_seq_len=8192)
    assert type(adapter) is qwen38_vllm_batch.Qwen38BatchForCausalLM and seen["lanes"] is ext
    assert adapter.lanes.lanes == 2 and adapter.tt_supported_decode_batch_sizes == [2]
    assert seen["plan"].config.mtp is None
    adapter = vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 1, max_seq_len=8192)
    assert type(adapter) is vllm_adapter.Qwen38ForCausalLM and seen["lanes"] is None  # B=1: no lanes
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=r"max-num-seqs must be in \[1, 4\]"):
        vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 5, max_seq_len=8192)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="optimizations"):
        vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(hf_config, "mesh", 1, max_seq_len=8192, optimizations="x")


def test_no_device_initialize_needs_trace_allocation_tracking(monkeypatch) -> None:
    from ttnn.tools import trace_allocation_tracker

    monkeypatch.setattr(trace_allocation_tracker, "TRACE_ALLOC_TRACKING", False)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="TT_METAL_TRACE_ALLOC_TRACKING"):
        vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model(SimpleNamespace(), "mesh", 1, max_seq_len=8192)


# -- the run wrapper -------------------------------------------------------------------------------------------------

WRAPPER = MODEL_DIR / "tools" / "qwen38_vllm_serve.sh"


def test_no_device_the_run_wrapper_passes_two_queues_and_the_launch_arguments() -> None:
    text = WRAPPER.read_text()
    for needle in (
        '"num_command_queues": 2',
        '"l1_small_size": 24576',
        '"trace_region_size": 0',
        '"sample_on_device_mode": "all"',
        "--max-model-len",
        "MAX_MODEL_LEN=32704",
        "--max-num-seqs 1",
        "--reasoning-parser qwen3",
        "VLLM_WORKER_MULTIPROC_METHOD=spawn",
        "QWEN38_TTNN_CHECKOUT",
    ):
        assert needle in text, needle


@pytest.mark.skipif(not Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").is_file(), reason="needs the vLLM venv")
@pytest.mark.parametrize("tp", [1, 2])
def test_no_device_the_run_wrapper_environment_per_tp(tp) -> None:
    import os
    import subprocess

    environ = {
        key: value for key, value in os.environ.items() if not key.startswith(("TT_", "QWEN38_TP", "VIRTUAL_ENV"))
    }
    environ["TT_MESH_GRAPH_DESC_PATH"] = "/inherited/from/tt-hw"
    out = subprocess.run(
        ["bash", str(WRAPPER), "--tp", str(tp), "env"], env=environ, capture_output=True, text=True, check=True
    ).stdout
    lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("serve:"))
    assert lines["QWEN38_TP"] == str(tp) and lines["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert lines["TT_VISIBLE_DEVICES"] == ("0,1" if tp == 2 else "0")
    if tp == 2:
        assert lines["TT_MESH_GRAPH_DESC_PATH"].endswith("p150_x2_400g_1x2_line_mesh_graph_descriptor.textproto")
    else:
        assert "TT_MESH_GRAPH_DESC_PATH" not in lines  # the 1x1 mesh takes no two-card descriptor
    kwargs = json.loads(lines["QWEN38_VLLM_LLM_KWARGS"])
    assert kwargs["additional_config"]["tt"]["num_command_queues"] == 2 and kwargs["max_model_len"] == 32704
    assert lines["TT_METAL_INSPECTOR_RPC"] == "0"  # PW4: the idle GDDR powerdown needs the inspector RPC server off
    kept = subprocess.run(
        ["bash", str(WRAPPER), "--tp", str(tp), "env"],
        env={**environ, "TT_METAL_INSPECTOR_RPC": "1"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "TT_METAL_INSPECTOR_RPC=1" in kept.splitlines()  # an explicit setting wins (stage 2 then refuses)
    assert subprocess.run(["bash", str(WRAPPER), "--tp", "4", "env"], env=environ, capture_output=True).returncode == 2


@pytest.mark.skipif(
    not Path("/data/venvs/vllm-q38fn-cuda/activate-q38fn.sh").is_file(),
    reason="needs the vLLM venv",
)
def test_no_device_the_serve_script_takes_the_model_and_its_defaults_from_the_checkpoint(tmp_path) -> None:
    """Q3a: qwen38_vllm_serve.sh sets QWEN38_MODEL from the checkpoint's config.json and, for the second model, the
    expert dtype, the accepted contexts (bf8 at two sequences: 131008), its tokenizer and tool parser, the cache off."""

    import os
    import subprocess

    from models.demos.blackhole.qwen38_flash_next.manifests import MANIFESTS

    wrapper = Path(vllm_adapter.__file__).parent / "qwen38_vllm_serve.sh"

    def launch(key: str | None, *args: str, **variables: str) -> tuple[dict[str, str], str]:
        environ = {
            name: value for name, value in os.environ.items() if not name.startswith(("TT_", "VIRTUAL_ENV", "QWEN38_"))
        }
        checkpoint = tmp_path / (key or "none")
        checkpoint.mkdir(exist_ok=True)
        if key is not None:
            (checkpoint / "config.json").write_bytes(MANIFESTS[key].config_path.read_bytes())
        environ.update(QWEN38_CHECKPOINT=str(checkpoint), **variables)
        out = subprocess.run(
            ["bash", str(wrapper), "--tp", "2", "env", *args], env=environ, capture_output=True, text=True, check=True
        ).stdout
        lines = out.splitlines()
        serve = next(line for line in lines if line.startswith("serve:"))
        return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("serve:")), serve

    first, serve = launch("qwen38-flash-next")
    assert first["QWEN38_MODEL"] == "qwen38-flash-next" and "QWEN38_EXPERT_DTYPE" not in first
    assert "TT_MODEL_CLASS_OVERRIDES" not in first
    assert "--max-model-len 32704" in serve and "--tokenizer" not in serve and "--tool-call-parser" not in serve
    _, serve = launch(None)  # no config.json: nothing decided (the adapter refuses the checkpoint)
    assert "--max-model-len 32704" in serve

    second = "qwen4-35b-a3b"
    for dtype, seqs, context in (
        ("bf4", "1", 262080),
        ("bf4", "2", 262080),
        ("bf8", "1", 262080),
        ("bf8", "2", 131008),
    ):
        variables = {} if dtype == "bf4" else {"QWEN38_EXPERT_DTYPE": dtype}
        values, serve = launch(second, "--max-num-seqs", seqs, **variables)
        assert values["QWEN38_MODEL"] == second and values["QWEN38_EXPERT_DTYPE"] == dtype
        assert values["QWEN38_EXPERT_CACHE"] == "0" and "QWEN38_MTP_DRAFT_LM_HEAD_DTYPE" not in values
        assert "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES" not in values
        # the bare architecture on the adapter class (vLLM resolves it before the TT prefix)
        assert values["TT_MODEL_CLASS_OVERRIDES"] == (
            "Qwen4MoeForConditionalGeneration=models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm:Qwen38ForCausalLM"
        )
        assert f"--max-model-len {context}" in serve
        assert f"--tokenizer {tmp_path / second}/tokenizer-compat" in serve
        assert (
            "--tool-call-parser qwen3_coder --enable-auto-tool-choice" in serve and "--reasoning-parser qwen3" in serve
        )
    # an explicit length wins over the bf8 two-sequence default
    _, serve = launch(second, "--max-num-seqs", "2", "--max-model-len", "65472", QWEN38_EXPERT_DTYPE="bf8")
    assert "--max-model-len 65472" in serve

    # SU2: a compatibility tokenizer directory without a config.json goes through a view (its files as symlinks plus a
    # config.json that keeps the tokenizer_config.json class), so vLLM's config parse does not fail and retry
    compat = tmp_path / second / "tokenizer-compat"
    compat.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (compat / name).write_text(name)
    views = tmp_path / "cache-root"
    _, serve = launch(second, QWEN38_CACHE_ROOT=str(views))
    view = Path(serve.split("--tokenizer ", 1)[1].split(" ", 1)[0])
    assert view.parent == views / "tokenizer-views" and view.name.startswith(f"{second}-")
    assert sorted(p.name for p in view.iterdir()) == ["chat_template.jinja", "config.json", "tokenizer.json", "tokenizer_config.json"]
    assert all((view / n).resolve() == compat.resolve() / n for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"))
    config = json.loads((view / "config.json").read_text())
    assert config == {"model_type": "qwen3_5_moe_text", "transformers_version": "5.16.1"}
    assert launch(second, QWEN38_CACHE_ROOT=str(views))[1] == serve  # reused
    _, serve = launch(second, QWEN38_CACHE_ROOT=str(views), QWEN38_TOKENIZER_VIEW="0")
    assert f"--tokenizer {compat}" in serve
