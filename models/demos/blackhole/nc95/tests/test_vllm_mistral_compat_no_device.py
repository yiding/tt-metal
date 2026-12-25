"""No-device tests of the nc95 vLLM mistral_common grammar compat shim (tools/vllm_compat): vLLM 0.31.0's chat path
with nc95's tekken tokenizer fails without it (force_tool_names) and renders a grammar with it; it refuses other vLLM
versions and signatures; the sitecustomize installs it in a fresh interpreter and exits on refusal. Needs the vLLM venv
(skipped elsewhere) and the nc95 tekken.json (NC95_CHECKPOINT)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("vllm")
pytest.importorskip("mistral_common.guidance.grammar_factory")

COMPAT_DIR = Path(__file__).resolve().parents[1] / "tools" / "vllm_compat"
sys.path.insert(0, str(COMPAT_DIR))
import nc95_mistral_compat as C  # noqa: E402
from mistral_common.guidance.grammar_factory import GrammarFactory  # noqa: E402

CKPT = Path(os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview"))
TARGET = C.vllm_version() == C.EXPECTED_VLLM and "force_tool_names" in str(
    __import__("inspect").signature(GrammarFactory.get_lark_from_jinja))


@pytest.fixture
def restore(monkeypatch):
    """Undo any install on GrammarFactory after the test."""
    monkeypatch.setattr(GrammarFactory, "get_lark_from_jinja", GrammarFactory.get_lark_from_jinja)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    if not (CKPT / "tekken.json").exists():
        pytest.skip(f"no {CKPT}/tekken.json")
    from vllm.tokenizers.mistral import MistralTokenizer

    d = tmp_path_factory.mktemp("tok")
    (d / "tekken.json").symlink_to(CKPT / "tekken.json")
    return MistralTokenizer.from_pretrained(str(d))


def chat_request():
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    return ChatCompletionRequest(model="nc95", messages=[{"role": "user", "content": "Say hello."}],
                                 reasoning_effort="low", max_tokens=16)


@pytest.mark.skipif(not TARGET, reason="needs vLLM 0.31.0 with a mistral_common requiring force_tool_names")
def test_vllm_chat_request_fails_without_shim(tokenizer):
    from vllm.parser.mistral import MistralParser

    assert tokenizer.supports_grammar
    with pytest.raises(TypeError, match="force_tool_names"):
        MistralParser(tokenizer).adjust_request(chat_request())


@pytest.mark.skipif(not TARGET, reason="needs vLLM 0.31.0 with a mistral_common requiring force_tool_names")
def test_vllm_chat_request_gets_grammar_with_shim(tokenizer, restore):
    from vllm.parser.mistral import MistralParser

    C.install()
    req = MistralParser(tokenizer).adjust_request(chat_request())
    g = req.structured_outputs.grammar
    assert isinstance(g, str) and len(g) > 0


class Recorder:
    def get_lark_from_jinja(self, template, mode, tools, json_schema, parallel_tool_calls, json_only,
                            force_tool_names):
        return force_tool_names


def fresh(cls):
    return type(cls.__name__, (), {"get_lark_from_jinja": cls.__dict__["get_lark_from_jinja"]})


def test_default_and_explicit_values():
    cls = fresh(Recorder)
    C.install(cls, version=C.EXPECTED_VLLM)
    f = cls()
    kw = dict(template="t", mode="auto", tools=None, json_schema=None, parallel_tool_calls=True, json_only=False)
    assert f.get_lark_from_jinja(**kw) is False
    assert f.get_lark_from_jinja(**kw, force_tool_names=True) is True
    assert f.get_lark_from_jinja("t", "auto", None, None, True, False, True) is True  # positional
    assert f.get_lark_from_jinja("t", "auto", None, None, True, False) is False


def test_idempotent():
    cls = fresh(Recorder)
    orig = C.install(cls, version=C.EXPECTED_VLLM)
    wrapped = cls.get_lark_from_jinja
    assert C.install(cls, version=C.EXPECTED_VLLM) is orig
    assert cls.get_lark_from_jinja is wrapped


def test_refuses_other_vllm():
    cls = fresh(Recorder)
    with pytest.raises(C.CompatError, match="0.32.0"):
        C.install(cls, version="0.32.0")
    assert not getattr(cls.get_lark_from_jinja, "_nc95_compat", False)


def test_refuses_signature_without_the_argument():
    class Old:
        def get_lark_from_jinja(self, template, mode, tools, json_schema, parallel_tool_calls, json_only=False):
            return None

    with pytest.raises(C.CompatError, match="no `force_tool_names`"):
        C.install(Old, version=C.EXPECTED_VLLM)


def test_refuses_signature_with_a_default_already():
    class Fixed:
        def get_lark_from_jinja(self, template, mode, tools, json_schema, parallel_tool_calls, json_only,
                                force_tool_names=False):
            return None

    with pytest.raises(C.CompatError, match="remove the shim"):
        C.install(Fixed, version=C.EXPECTED_VLLM)


def run_with_compat(code, extra_path=()):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([*map(str, extra_path), str(COMPAT_DIR)]))
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.skipif(not TARGET, reason="needs vLLM 0.31.0 with a mistral_common requiring force_tool_names")
def test_sitecustomize_installs_in_a_fresh_interpreter():
    r = run_with_compat("from mistral_common.guidance.grammar_factory import GrammarFactory as G; "
                        "print(G.get_lark_from_jinja._nc95_compat)")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "True"


def test_sitecustomize_exits_on_refusal(tmp_path):
    fake = tmp_path / "vllm-9.9.9.dist-info"  # an earlier vllm distribution on the path: version 9.9.9
    fake.mkdir()
    (fake / "METADATA").write_text("Metadata-Version: 2.1\nName: vllm\nVersion: 9.9.9\n")
    r = run_with_compat("print('ran')", extra_path=[tmp_path])
    assert r.returncode == 87, (r.returncode, r.stdout, r.stderr)
    assert "ran" not in r.stdout
    assert "9.9.9" in r.stderr
