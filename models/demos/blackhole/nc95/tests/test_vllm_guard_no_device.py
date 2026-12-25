# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: the nc95 frontend request guard (tools/nc95_vllm_guard; a port of q38fn's W15 guard + D27 matrix + SO1).

Every nc95 launch (s1 MTP, s2 MTP, s1 MTP off) refuses non-text input and media placeholder ids in the prompt as a 400 for that request (VLLMValidationError from the platform's validate_request, which the plugin
runs before the response starts); nothing else changes, and another architecture's launch is never touched.

The first group runs anywhere (stand-in params); the second needs the vLLM venv (real SamplingParams /
StructuredOutputsParams, the plugin's TTPlatform, vLLM's MistralTokenizer over the checkpoint's tekken.json):

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_guard_no_device.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import nc95_vllm_core
from models.demos.blackhole.nc95.tools import nc95_vllm_guard as guard

VIEW = Path(os.environ.get("NC95_VLLM_VIEW", "/data/models/nc95-cache/vllm-view/"
                           "NemoChonk-Nano-95B-A7B-Preview-62b2619a4d727076"))
CKPT = Path(os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview"))
LAUNCHES = {  # name: (max_num_seqs, speculative)
    "s1_mtp": (1, True),
    "s2_mtp": (2, True),
    "s1_off": (1, False),
}


def config(seqs: int = 1, spec: bool = True, arch: str = "NemoChonkForCausalLM", hf_arch: str | None = None):
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch], hf_config=SimpleNamespace(architectures=[hf_arch or arch])),
        scheduler_config=SimpleNamespace(max_num_seqs=seqs, async_scheduling=False),
        additional_config={"_tt_supports_device_grammar": nc95_vllm_core.BASE_CAPABILITIES["supports_device_grammar"]},
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=2) if spec else None,
    )


def text(ids=(1, 3, 1000, 1001, 4)):
    return {"type": "token", "prompt_token_ids": list(ids)}


def params(structured_outputs=None):
    return SimpleNamespace(structured_outputs=structured_outputs, temperature=1.0)


# ---------------------------------------------------------------------------------------- anywhere (stand-ins)
def test_only_this_architecture_is_guarded() -> None:
    assert guard.launch_is_served_here(config())
    assert guard.launch_is_served_here(config(arch="TTNemoChonkForCausalLM"))
    assert guard.launch_is_served_here(config(arch="X", hf_arch="NemoChonkForCausalLM"))
    assert not guard.launch_is_served_here(config(arch="TTQwen4ExpForConditionalGeneration"))
    assert not guard.launch_is_served_here(None)
    # unlike q38fn's, an undeclared architecture is not this one
    assert not guard.launch_is_served_here(SimpleNamespace(model_config=SimpleNamespace(architectures=None)))
    so = SimpleNamespace(json_object=True)
    other = config(arch="TTGemma4ForCausalLM")
    assert guard.frontend_request_refusal(other, {"mm_placeholders": {"image": [0]}, "prompt_token_ids": [10]},
                                          params(so)) is None


@pytest.mark.parametrize("launch", LAUNCHES)
def test_text_requests_are_served_on_every_launch(launch) -> None:
    seqs, spec = LAUNCHES[launch]
    assert guard.frontend_request_refusal(config(seqs, spec), text(), params()) is None
    # the plugin passes empty multimodal fields with text prompts: only present media is refused
    empty = {**text(), "mm_placeholders": {}, "mm_kwargs": None, "mm_hashes": {}}
    assert guard.frontend_request_refusal(config(seqs, spec), empty, params()) is None
    # pooling params (no structured_outputs attribute) are not judged on their sampling
    assert guard.frontend_request_refusal(config(seqs, spec), text(), SimpleNamespace()) is None


@pytest.mark.parametrize("launch", LAUNCHES)
@pytest.mark.parametrize("kind", ["json", "json_object", "regex", "choice", "grammar", "structural_tag"])
def test_structured_outputs_are_served_on_every_launch(launch, kind, monkeypatch) -> None:
    """N53: the port declares supports_device_grammar, so the guard admits every kind; without the declaration it
    refuses each of them by name, as before N53"""
    seqs, spec = LAUNCHES[launch]
    so = SimpleNamespace(**{kind: {"type": "object"} if kind == "json" else (True if kind == "json_object" else "x")})
    assert guard.frontend_request_refusal(config(seqs, spec), text(), params(so)) is None
    monkeypatch.setitem(nc95_vllm_core.BASE_CAPABILITIES, "supports_device_grammar", False)
    why = guard.frontend_request_refusal(config(seqs, spec), text(), params(so))
    assert why is not None and "structured outputs" in why and kind in why


@pytest.mark.parametrize("launch", LAUNCHES)
@pytest.mark.parametrize("modality", ["image", "audio"])
def test_non_text_input_is_refused_on_every_launch(launch, modality) -> None:
    seqs, spec = LAUNCHES[launch]
    mm = {"type": "multimodal", "prompt_token_ids": [1, 3, 1000, 4], "mm_kwargs": {modality: [object()]},
          "mm_hashes": {modality: ["h"]}, "mm_placeholders": {modality: [SimpleNamespace(offset=2, length=1)]}}
    why = guard.frontend_request_refusal(config(seqs, spec), mm, params())
    assert why is not None and why.startswith(f"{modality} input is not served") and "text only" in why


@pytest.mark.parametrize("launch", LAUNCHES)
@pytest.mark.parametrize("token", sorted(guard.MEDIA_TOKENS))
def test_a_media_placeholder_id_without_media_is_refused(launch, token) -> None:
    """SO1's quoted-special-token case: only a token-id prompt can carry these ids (text quoting them is plain text,
    test_quoted_specials_in_text_encode_as_plain_text)."""
    seqs, spec = LAUNCHES[launch]
    why = guard.frontend_request_refusal(config(seqs, spec), text((1, 3, 1000, token, 1001, 4)), params())
    assert why is not None and guard.MEDIA_TOKENS[token] in why


@pytest.mark.parametrize("token", [0, 1, 2, 3, 4, 9, 11, 14, 34, 35, 999, 1000, 262143])
def test_other_control_ids_in_a_token_prompt_are_served(token) -> None:
    """Other special ids (<s>, </s>, [INST], [THINK], tool tokens, ...) are text-model tokens: served as sent."""
    assert guard.frontend_request_refusal(config(), text((1, token, 4)), params()) is None


def test_the_refusal_order_names_the_media_first() -> None:
    mm = {"prompt_token_ids": [10], "mm_placeholders": {"image": [0]}}
    why = guard.frontend_request_refusal(config(), mm, params(SimpleNamespace(json_object=True)))
    assert why.startswith("image input")
    why = guard.frontend_request_refusal(config(), text((10,)), params(SimpleNamespace(json_object=True)))
    assert "[IMG]" in why


def test_media_token_names_match_the_checkpoints_tekken() -> None:
    path = next((p / "tekken.json" for p in (VIEW, CKPT) if (p / "tekken.json").is_file()), None)
    if path is None:
        pytest.skip("no nc95 tekken.json")
    specials = {int(t["rank"]): t["token_str"] for t in json.loads(path.read_text())["special_tokens"]}
    assert {i: specials[i] for i in guard.MEDIA_TOKENS} == guard.MEDIA_TOKENS
    media = {i for i, s in specials.items() if any(k in s for k in ("IMG", "AUDIO", "VIDEO"))}
    assert media == set(guard.MEDIA_TOKENS), "a media placeholder the guard does not know"


def test_the_guard_needs_the_plugin() -> None:
    try:
        import vllm.platforms  # noqa: F401  (resolves the platform first: the plugin module imports current_platform)
        import vllm_tt_plugin.platform  # noqa: F401
    except Exception:
        assert guard.install_request_guard() is False
    else:  # the vLLM venv: installed, idempotent
        assert guard.install_request_guard() is True
        assert guard.install_request_guard() is True


# --------------------------------------------------------------------------------------------- the vLLM venv
def _vllm():
    pytest.importorskip("vllm.platforms")  # first: the plugin module imports current_platform
    pytest.importorskip("vllm_tt_plugin.platform")


def d27_controls():
    """q38fn D27's 15 controls (validation/d27 qa.sh), as vLLM's SamplingParams."""
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    return {
        "presence 1.5": SamplingParams(presence_penalty=1.5),
        "frequency 0.5": SamplingParams(frequency_penalty=0.5),
        "repetition 1.1": SamplingParams(repetition_penalty=1.1),
        "n=2": SamplingParams(n=2),
        "logprobs": SamplingParams(logprobs=2),
        "seed": SamplingParams(seed=7),
        "greedy": SamplingParams(temperature=0.0),
        "none": SamplingParams(),
        "logit_bias": SamplingParams(logit_bias={1000: 1.0}),
        "min_p 0.1": SamplingParams(min_p=0.1),
        "bad_words": SamplingParams(bad_words=["foo"]),
        "allowed_token_ids": SamplingParams(allowed_token_ids=[1000, 1001]),
        "min_tokens 8": SamplingParams(min_tokens=8),
        "json_object": SamplingParams(structured_outputs=StructuredOutputsParams(json_object=True)),
        "prompt_logprobs": SamplingParams(prompt_logprobs=1),
    }


# who refuses each D27 control on each nc95 launch (None: served). "guard" = this module; "plugin spec" = the plugin's
# _reject_unsupported_speculative_request (argmax_ids plan, narrow decode); "vllm spec" = vLLM's _validate_spec_decode;
# "plugin" = TTPlatform.validate_request's own checks. min_p is admitted on MTP launches (device_min_p).
EXPECTED = {
    "logit_bias": {"s1_mtp": "vllm spec", "s2_mtp": "vllm spec"},
    "bad_words": {"s1_mtp": "plugin spec", "s2_mtp": "plugin spec"},
    "allowed_token_ids": {"s1_mtp": "plugin spec", "s2_mtp": "plugin spec"},
    "min_tokens 8": {"s1_mtp": "plugin spec", "s2_mtp": "plugin spec"},
    "prompt_logprobs": {"s1_mtp": "plugin", "s2_mtp": "plugin", "s1_off": "plugin"},
}


@pytest.mark.parametrize("launch", LAUNCHES)
def test_the_d27_matrix_guard_column(launch) -> None:
    """The guard refuses none of the D27 controls (json_object is served since N53)."""
    _vllm()
    seqs, spec = LAUNCHES[launch]
    for name, sp in d27_controls().items():
        why = guard.frontend_request_refusal(config(seqs, spec), text(), sp)
        assert why is None, name


@pytest.mark.parametrize("launch", ["s1_mtp", "s2_mtp"])
def test_the_d27_matrix_plugin_spec_column(launch, monkeypatch) -> None:
    """On the MTP launches the plugin's speculative admission (nc95's plan: argmax_ids, narrow decode) refuses exactly
    the cells EXPECTED gives it; penalties, n, logprobs, seed, greedy, min_p and (N53, plugin q38fn/nc95-n53-plugin) json_object are admitted."""
    _vllm()
    import vllm_tt_plugin.platform as P
    from vllm.exceptions import VLLMValidationError

    plan = SimpleNamespace(accept_modes=("argmax_ids",), supports_narrow_decode=True)
    monkeypatch.setattr(P, "get_tt_spec_plan", lambda cfg: plan)
    token = P._tt_request_vllm_config.set(config(*LAUNCHES[launch]))
    try:
        for name, sp in d27_controls().items():
            want = EXPECTED.get(name, {}).get(launch)
            try:
                P.TTPlatform._reject_unsupported_speculative_request(sp)
                got = None
            except VLLMValidationError:
                got = "plugin spec"
            # logit_bias: the plugin refuses it as well (vLLM's own check runs first in process_inputs)
            assert got == ("plugin spec" if want in ("plugin spec", "vllm spec") else None), name
    finally:
        P._tt_request_vllm_config.reset(token)


@pytest.mark.parametrize("field,value", [
    ("json", {"type": "object"}), ("json_object", True), ("regex", "[a-z]+"), ("choice", ["a", "b"]),
    ("grammar", 'root ::= "a"'),
])
def test_real_structured_outputs_params(field, value, monkeypatch) -> None:
    """vLLM's own params object: served (N53); named in the refusal without the capability"""
    _vllm()
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    sp = SamplingParams(structured_outputs=StructuredOutputsParams(**{field: value}))
    assert guard.frontend_request_refusal(config(1, False), text(), sp) is None
    monkeypatch.setitem(nc95_vllm_core.BASE_CAPABILITIES, "supports_device_grammar", False)
    why = guard.frontend_request_refusal(config(1, False), text(), sp)
    assert why is not None and field in why


@pytest.fixture
def stub_platform(monkeypatch):
    """The plugin module with TTPlatform swapped for a subclass whose validate_request records calls (the real one
    needs a live engine config); the guard wraps that."""
    _vllm()
    import vllm_tt_plugin.platform as P

    calls = []

    class Stub(P.TTPlatform):
        refuse = None

        @classmethod
        def validate_request(cls, processed_inputs, params):
            calls.append(processed_inputs)
            if cls.refuse:
                raise ValueError(cls.refuse)

    monkeypatch.setattr(P, "TTPlatform", Stub)
    return P, Stub, calls


def test_the_guard_wraps_validate_request_and_raises_a_400(stub_platform, monkeypatch) -> None:
    from vllm.exceptions import VLLMClientError, VLLMValidationError
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    P, Stub, calls = stub_platform
    assert guard.install_request_guard() is True
    wrapped = Stub.__dict__["validate_request"]
    assert guard.install_request_guard() is True and Stub.__dict__["validate_request"] is wrapped  # idempotent
    token = P._tt_request_vllm_config.set(config(2, True))
    try:
        Stub.validate_request(text(), SamplingParams())  # served: the original ran, nothing raised
        with monkeypatch.context() as off:  # a refusal on the params (structured outputs without N53's capability)
            off.setitem(nc95_vllm_core.BASE_CAPABILITIES, "supports_device_grammar", False)
            with pytest.raises(VLLMValidationError, match="structured outputs"):
                Stub.validate_request(text(), SamplingParams(structured_outputs=StructuredOutputsParams(json_object=True)))
        with pytest.raises(VLLMValidationError, match=r"\[IMG_BREAK\]"):
            Stub.validate_request(text((1, 12, 4)), SamplingParams())
        assert issubclass(VLLMValidationError, VLLMClientError)  # vLLM's handlers answer it with a 400
        Stub.refuse = "the plugin's own refusal"  # the original runs first: its refusal (and message) wins
        with pytest.raises(ValueError, match="the plugin's own refusal"):
            Stub.validate_request(text((10,)), SamplingParams())
    finally:
        P._tt_request_vllm_config.reset(token)
    assert len(calls) == 4


def test_the_guard_reads_the_admission_handle_without_a_request_context(stub_platform, monkeypatch) -> None:
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams

    P, Stub, _ = stub_platform
    guard.install_request_guard()
    assert P._tt_request_vllm_config.get() is None
    monkeypatch.setattr(Stub, "_tt_vllm_config", config(1, False))
    with pytest.raises(VLLMValidationError, match="text only"):
        Stub.validate_request({"prompt_token_ids": [1, 10], "mm_placeholders": {"image": [0]}}, SamplingParams())
    monkeypatch.setattr(Stub, "_tt_vllm_config", config(arch="TTQwen4ExpForConditionalGeneration"))
    Stub.validate_request({"prompt_token_ids": [1, 10], "mm_placeholders": {"image": [0]}}, SamplingParams())
    monkeypatch.setattr(Stub, "_tt_vllm_config", None)
    Stub.validate_request(text((10,)), SamplingParams())  # no config: not judged


def test_quoted_specials_in_text_encode_as_plain_text() -> None:
    """The SO1 case for nc95: a user text quoting [IMG] / </s> / [INST] / <pad> reaches the prompt as plain text (the
    mistral tokenizer), in a text-completions prompt and in a chat; the guard serves both."""
    _vllm()
    if not (VIEW / "tekken.json").is_file():
        pytest.skip(f"no {VIEW}/tekken.json")
    from vllm.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_pretrained(str(VIEW))
    quote = "quote: " + " ".join(guard.MEDIA_TOKENS.values()) + " </s> [INST] [/INST] <pad> [THINK]"
    ids = tok.encode(quote)
    assert [t for t in ids if t < 1000] == [1]  # BOS only
    chat = tok.apply_chat_template([{"role": "user", "content": quote}], add_generation_prompt=True)
    assert not set(chat) & set(guard.MEDIA_TOKENS) and chat.count(2) == 0
    for prompt in (ids, chat):
        assert guard.frontend_request_refusal(config(), text(prompt), params()) is None


def test_importing_the_vllm_module_installs_the_guard() -> None:
    """What the API server process does: the plugin reads the model class, importing tools/nc95_vllm."""
    _vllm()
    import vllm_tt_plugin.platform as P

    from models.demos.blackhole.nc95.tools import nc95_vllm  # noqa: F401

    assert getattr(P.TTPlatform.__dict__["validate_request"], guard.GUARD_MARK, False)
