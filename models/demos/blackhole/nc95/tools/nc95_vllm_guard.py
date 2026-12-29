# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""N35: the nc95 frontend request guard (a port of q38fn's ``tools/qwen38_vllm_batch.install_request_guard``, M4 W15
+ D27 + SO1).

A request this port cannot serve must be refused in vLLM's frontend, as a 400 for that request only: a refusal inside
the engine (the adapter's ``NC95VLLMError``) stops the engine for every client. The plugin has no model-level request
hook, so :func:`install_request_guard` wraps its ``TTPlatform.validate_request`` (no plugin change), which the plugin
runs before the HTTP response starts (D27's eager validation), with the request's vLLM config bound. Only a launch of
this architecture is affected (:func:`launch_is_served_here`). ``tools/nc95_vllm.py`` installs it at import; the API
server process imports that module when the plugin reads the model class (its config checks), as the engine does.

What this refuses (:func:`frontend_request_refusal`):

* **structured outputs** (json, json_object, regex, choice, grammar, structural_tag) only while the port does
  not declare ``supports_device_grammar`` (:func:`grammar_is_served`). It does since N53: grammars are served on the
  device (tt/grammar.py), so nothing here refuses them. With a plugin older than q38fn/nc95-n53-plugin an MTP launch
  still answers 400 (the plugin's speculative admission).
* **non-text input** (images, audio: a multimodal engine input): the port is text only (no vision tower is loaded);
  the adapter's prefill raises on multimodal kwargs. With images on (NC95_VLLM_VISION_DEVICE, tools/nc95_vllm_vision)
  images are served; what is wrong with one (its size, its values, its places in the prompt) is refused here.
* **media placeholder tokens in the prompt** (``[IMG]``, ``[IMG_BREAK]``, ``[IMG_END]``, ``[AUDIO]``,
  ``[BEGIN_AUDIO]``): the SO1 "quoted special token" case. The mistral tokenizer (``--tokenizer-mode mistral``)
  encodes a user's text that quotes them as plain text, so a chat or text-completions prompt never carries their ids;
  only a token-id prompt does (or a chat that attached an image, refused above). The model would read a placeholder
  without its media as an untrained embedding, so it is refused rather than served.

What it leaves to the plugin and vLLM: the MTP launches' controls (logit_bias in vLLM's ``_validate_spec_decode``;
bad_words, allowed_token_ids, min_tokens in the plugin's speculative admission, since the nc95 plan serves
``argmax_ids`` only), prompt_logprobs and prompt_embeds (the plugin). Penalties are served on every launch (the plain
lane; vLLM's host sampler), so unlike q38fn's batched lanes nothing here refuses them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

ARCHITECTURE = "NemoChonkForCausalLM"
GUARD_MARK = "_nc95_request_guard"
# tekken v15 (the checkpoint's tekken.json): media placeholders, by id and name (tests check them against the file)
MEDIA_TOKENS = {10: "[IMG]", 12: "[IMG_BREAK]", 13: "[IMG_END]", 24: "[AUDIO]", 25: "[BEGIN_AUDIO]"}
MULTIMODAL_KEYS = ("mm_kwargs", "mm_placeholders", "mm_hashes", "multi_modal_data")


def media_present(value: Any) -> bool:
    """Whether a multimodal field carries media (q38fn's ``image_input_present``, extended to mappings). Text prompts
    may carry the fields empty: None, empty or all-None lists / tuples (per row), empty mappings or ones whose values
    are all empty, zero-element tensors. The guard and the adapter's prefill both judge by this, so a shape the guard
    serves never raises inside the engine."""
    if value is None:
        return False
    if isinstance(value, Mapping):
        return any(media_present(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(media_present(v) for v in value)
    numel = getattr(value, "numel", None)
    if callable(numel):
        return int(numel()) > 0
    return True


def launch_is_served_here(config: Any) -> bool:
    """A vLLM config of this architecture (its model_config's or hf_config's architectures name it). Unlike q38fn's,
    an undeclared architecture does not count: the guard must not refuse requests on another model's launch."""
    if config is None:
        return False
    model_config = getattr(config, "model_config", None)
    names = list(getattr(model_config, "architectures", None) or ())
    names += list(getattr(getattr(model_config, "hf_config", None), "architectures", None) or ())
    return any(ARCHITECTURE in str(name) for name in names)


def grammar_is_served() -> bool:
    """N53: whether this port declares the plugin's device grammar capability (then nothing here refuses a grammar)"""
    from models.demos.blackhole.nc95.tools import nc95_vllm_core

    return bool(nc95_vllm_core.BASE_CAPABILITIES.get("supports_device_grammar", False))


def structured_output_refusal(params: Any) -> str | None:
    so = getattr(params, "structured_outputs", None)
    if so is None or grammar_is_served():
        return None
    kinds = [k for k in ("json", "json_object", "regex", "choice", "grammar", "structural_tag")
             if getattr(so, k, None) not in (None, False)]
    what = ", ".join(kinds) if kinds else "structured_outputs"
    return (f"structured outputs ({what}) are not served on NemoChonk-Nano-95B-A7B (nc95) yet: send the request "
            "without response_format / structured_outputs / guided decoding")


def images_served() -> bool:
    from models.demos.blackhole.nc95.tools import nc95_vllm_vision

    return nc95_vllm_vision.vision_setting() != "off"


def image_launch_refusal(processed_inputs: Any) -> str | None:
    """Media on a launch with images on: images with their places are served, everything else isn't."""
    from models.demos.blackhole.nc95.tools import nc95_vllm_vision

    prompt = processed_inputs or {}
    kinds = set()
    for key in MULTIMODAL_KEYS:
        value = prompt.get(key)
        if isinstance(value, Mapping):
            kinds |= {str(k) for k, v in value.items() if media_present(v)}
        elif media_present(value):
            kinds.add("media")
    other = sorted(kinds - {"image"})
    if other:
        return (f"{'/'.join(other)} input is not served on NemoChonk-Nano-95B-A7B (nc95): send text and images only")
    found = {int(t) for t in prompt.get("prompt_token_ids") or () if int(t) in MEDIA_TOKENS}
    if kinds:
        found -= {10, 12, 13}  # judged with their images
    if found:
        return (f"the prompt contains the media placeholder token(s) {', '.join(MEDIA_TOKENS[t] for t in sorted(found))} "
                "without media: remove them from the token ids (text that quotes them is encoded as plain text)")
    why = nc95_vllm_vision.request_refusal(prompt) if kinds else None
    return None if why is None else f"the image input can't be served: {why}"


def non_text_refusal(processed_inputs: Any) -> str | None:
    prompt = processed_inputs or {}
    if not any(media_present(prompt.get(k)) for k in MULTIMODAL_KEYS):  # empty mm fields: a text prompt, served
        return None
    places = prompt.get("mm_placeholders")
    kinds = sorted(k for k, v in places.items() if media_present(v)) if isinstance(places, Mapping) else []
    kinds = kinds or ["media"]
    return (f"{'/'.join(kinds)} input is not served on NemoChonk-Nano-95B-A7B (nc95): this server is text only; send "
            "text content only")


def media_token_refusal(processed_inputs: Any) -> str | None:
    ids = (processed_inputs or {}).get("prompt_token_ids") or ()
    found = sorted({int(t) for t in ids if int(t) in MEDIA_TOKENS})
    if not found:
        return None
    names = ", ".join(MEDIA_TOKENS[t] for t in found)
    return (f"the prompt contains the media placeholder token(s) {names} without media, which this text-only server "
            "does not serve: remove them from the token ids (text that quotes them is encoded as plain text)")


def frontend_request_refusal(config: Any, processed_inputs: Any, params: Any) -> str | None:
    """The guard's decision for one request on the launch ``config`` (None: served, or not this architecture)."""
    if not launch_is_served_here(config):
        return None
    if images_served():
        why = image_launch_refusal(processed_inputs)
    else:
        why = non_text_refusal(processed_inputs) or media_token_refusal(processed_inputs)
    if why is None and hasattr(params, "structured_outputs"):  # SamplingParams (pooling params carry none)
        why = structured_output_refusal(params)
    return why


def install_request_guard() -> bool:
    """Wrap the plugin's ``TTPlatform.validate_request`` with :func:`frontend_request_refusal` (raised as vLLM's
    ``VLLMValidationError``: a 400 to that client). The original runs first, so the plugin's own refusals keep their
    messages. True when the guard is (already) installed; False without vLLM / the plugin (python_env)."""
    try:
        import vllm_tt_plugin.platform as platform_module
    except Exception:  # no vLLM / plugin (the python_env no-device suites)
        return False
    platform = getattr(platform_module, "TTPlatform", None)
    if platform is None:
        return False
    original = platform.__dict__.get("validate_request")
    if original is None:
        return False
    if getattr(original, GUARD_MARK, False):
        return True
    inner = original.__func__ if isinstance(original, classmethod) else original

    def validate_request(cls, processed_inputs, params):
        inner(cls, processed_inputs, params)
        config = None
        context = getattr(platform_module, "_tt_request_vllm_config", None)
        if context is not None:
            config = context.get()
        if config is None:
            resolve = getattr(cls, "_resolve_tt_admission_handle", None)
            config = resolve() if callable(resolve) else None
        why = frontend_request_refusal(config, processed_inputs, params)
        if why is not None:
            from vllm.exceptions import VLLMValidationError

            raise VLLMValidationError(why)

    wrapped = classmethod(validate_request)
    setattr(validate_request, GUARD_MARK, True)
    setattr(wrapped, GUARD_MARK, True)
    platform.validate_request = wrapped
    return True
