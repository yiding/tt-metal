"""nc95 vLLM compatibility shim (N35, opt-in: nc95_vllm_serve.sh NC95_VLLM_MISTRAL_COMPAT=1).

vLLM 0.31.0's Mistral parser (vllm/parser/mistral.py MistralParser.adjust_request) renders a chat grammar for every chat
request of a grammar-capable tekken tokenizer (nc95: tekken v15) with

    grammar_factory.get_lark_from_jinja(template=..., mode=..., tools=..., json_schema=..., parallel_tool_calls=...,
                                        json_only=False)

but mistral_common >= 1.13.0 made `force_tool_names` a required argument, so every /v1/chat/completions request fails
with a 400 ("missing 1 required positional argument: 'force_tool_names'"). No mistral_common release with the old
signature loads nc95's tekken.json (1.11.x / 1.12.0 reject its reasoning_effort 'max' and json_schema config), so a
venv pin cannot fix it. This shim gives `force_tool_names` the default False (the pre-1.13 behaviour: tool names not
pinned) for vLLM 0.31.0 only; it refuses to install against any other vLLM, or when the signature no longer has a
required `force_tool_names` (either change means re-checking whether the shim is still right).

Installed by the sitecustomize next to this file, which the launcher puts on the server's PYTHONPATH only.
"""

from __future__ import annotations

import functools
import importlib.metadata
import inspect

EXPECTED_VLLM = "0.31.0"
ARG = "force_tool_names"
DEFAULT = False


class CompatError(RuntimeError):
    pass


def vllm_version() -> str:
    """vLLM's release without the local build tag (0.31.0+empty -> 0.31.0), read without importing vLLM."""
    return importlib.metadata.version("vllm").split("+")[0]


def install(cls=None, version: str | None = None):
    """Wrap cls.get_lark_from_jinja (default mistral_common's GrammarFactory) so `force_tool_names` defaults to False.
    Returns the original function. Raises CompatError when vLLM is not EXPECTED_VLLM or the signature has no required
    `force_tool_names`. Idempotent."""
    version = vllm_version() if version is None else version
    if version != EXPECTED_VLLM:
        raise CompatError(f"nc95 mistral compat shim is for vLLM {EXPECTED_VLLM}, found {version}: re-check "
                          f"vllm/parser/mistral.py's get_lark_from_jinja call before using it")
    if cls is None:
        from mistral_common.guidance.grammar_factory import GrammarFactory as cls
    orig = cls.get_lark_from_jinja
    if getattr(orig, "_nc95_compat", False):
        return orig.__wrapped__
    params = inspect.signature(orig).parameters
    if ARG not in params:
        raise CompatError(f"{cls.__name__}.get_lark_from_jinja has no `{ARG}`: the shim does not apply")
    if params[ARG].default is not inspect.Parameter.empty:
        raise CompatError(f"{cls.__name__}.get_lark_from_jinja already defaults `{ARG}`: remove the shim")
    pos = list(params).index(ARG)  # counting self

    @functools.wraps(orig)
    def get_lark_from_jinja(self, *args, **kwargs):
        if len(args) < pos and ARG not in kwargs:  # not passed positionally or by name
            kwargs[ARG] = DEFAULT
        return orig(self, *args, **kwargs)

    get_lark_from_jinja._nc95_compat = True
    cls.get_lark_from_jinja = get_lark_from_jinja
    return orig


def describe() -> str:
    return (f"nc95: mistral_common grammar compat shim on (vLLM {vllm_version()}, mistral_common "
            f"{importlib.metadata.version('mistral_common')}: get_lark_from_jinja {ARG} defaults to {DEFAULT})")
