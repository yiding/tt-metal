# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One parser table for all chats (tools/vllm_compat/nc95_parser_table.py, NC95_VLLM_PARSER_CACHE): the same events and
the same replies as with vLLM's own function, token by token and with chunk borders inside special tokens; parsers that
share a table don't disturb each other; one build for a hundred chats; a vLLM that isn't the expected one is left alone.
Needs the vLLM venv (skipped elsewhere) and the nc95 tekken.json (NC95_CHECKPOINT).

    PYTHONPATH=$PWD /data/venvs/vllm-q38fn/bin/python -m pytest models/demos/blackhole/nc95/tests/test_vllm_parser_table_no_device.py
"""

import dataclasses
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
pytest.importorskip("mistral_common.guidance.grammar_factory")

COMPAT_DIR = Path(__file__).resolve().parents[1] / "tools" / "vllm_compat"
sys.path.insert(0, str(COMPAT_DIR))
import nc95_parser_table as T  # noqa: E402
import vllm.parser.engine.streaming_parser_engine as E  # noqa: E402
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest  # noqa: E402
from vllm.parser.mistral import MistralParser, mistral_config  # noqa: E402

CKPT = Path(os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview"))
ENGINE = Path(E.__file__).parent
OWN = E._build_drop_info
pytestmark = pytest.mark.skipif(T.why_not(str(ENGINE)) is not None, reason="another vLLM than 0.31.0")


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    if not (CKPT / "tekken.json").exists():
        pytest.skip(f"no {CKPT}/tekken.json")
    from vllm.tokenizers.mistral import MistralTokenizer

    d = tmp_path_factory.mktemp("tok")
    (d / "tekken.json").symlink_to(CKPT / "tekken.json")
    return MistralTokenizer.from_pretrained(str(d))


@pytest.fixture
def table(monkeypatch):
    """the kept function in place of vLLM's"""
    f = T.kept(OWN)
    monkeypatch.setattr(E, "_build_drop_info", f)
    return f


def tools(*names):
    return [{"type": "function", "function": {"name": n, "description": n, "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}} for n in names]


def request(names=("get_weather",)):
    kw = {"tools": tools(*names), "tool_choice": "auto"} if names else {}
    return ChatCompletionRequest(model="nc95", messages=[{"role": "user", "content": "Hi"}], **kw)


def ids_of(tok, parts):
    """token ids of parts: `special token` as (text,), plain text as str"""
    sp = dict(zip(tok.all_special_tokens, tok.all_special_ids))
    out = []
    for p in parts:
        out += [sp[p[0]]] if isinstance(p, tuple) else tok.encode(p, add_special_tokens=False)
    return out


def drops(tok):
    """special tokens that the parser has no use for"""
    used = {v for v in mistral_config(reasoning_encoding="special_token").token_id_terminals.values()}
    return [t for t in tok.all_special_tokens if t not in used]


def cases(tok):
    d = drops(tok)
    call = [("[TOOL_CALLS]",), "get_weather", ("[ARGS]",), '{"city": "Paris", "days": 3}']
    return {
        "text": ["Hello there, a < b and [x] {y}.\nBye"],
        "reasoning": [("[THINK]",), "Let me see [ok]. ", ("[/THINK]",), "It is sunny."],
        "tool call": [("[THINK]",), "I call it.", ("[/THINK]",), *call],
        "two calls": ["First. ", *call, *call],
        "call out of reasoning": [("[THINK]",), "hm ", *call],
        "special tokens in the text": ["a", (d[0],), "b", (d[7],), (d[-1],), " c ", ("[/THINK]",), "d", (d[len(d) // 2],)],
        "special tokens everywhere": [("[THINK]",), "x", (d[3],), "y", ("[/THINK]",), (d[5],), "z ", *call, (d[9],)],
        "written out, not tokens": [f"The marks {d[2]} and [TOOL_CALLS] and [THINK] and {d[2][:-1]} are text."],
    }


def cuts(tok, ids):
    """ways to deliver a reply: (text, ids) per step"""
    one = [(tok.decode([i], skip_special_tokens=False), [i]) for i in ids]
    text = "".join(t for t, _ in one)
    yield "token by token", one
    yield "three tokens a step", [("".join(t for t, _ in one[i : i + 3]), ids[i : i + 3]) for i in range(0, len(one), 3)]
    late = []  # the detokenizer holds back the last two characters of every token
    held = ""
    for t, i in one:
        s = held + t
        held = s[-2:]
        late.append((s[:-2], i))
    yield "text late", late + [(held, [])]
    for n in (1, 2, 5):  # no ids: the borders fall inside special tokens
        yield f"{n} characters", [(text[i : i + n], []) for i in range(0, len(text), n)]


def plain(delta):
    """a DeltaMessage without the random call ids"""
    if delta is None:
        return None
    d = delta.model_dump()
    for c in d.get("tool_calls") or []:
        c.pop("id", None)
    return d


class Run:
    """one streamed reply: every event of the engine and every delta"""

    def __init__(self, tok, names=("get_weather",)):
        self.req = request(names)
        self.p = MistralParser(tok, self.req.tools)
        self.events, self.deltas = [], []
        feed, finish = self.p._engine.feed, self.p._engine.finish
        self.p._engine.feed = lambda *a: self._keep(feed(*a))
        self.p._engine.finish = lambda *a: self._keep(finish(*a))

    def _keep(self, events):
        self.events.append([dataclasses.astuple(e) for e in events])
        return events

    def step(self, text, ids, finished=False):
        self.deltas.append(plain(self.p.parse_delta(text, list(ids), self.req, prompt_token_ids=[1, 2], finished=finished)))

    def all(self, steps):
        for i, (text, ids) in enumerate(steps):
            self.step(text, ids, finished=i == len(steps) - 1)
        return self.events, self.deltas


def content(info):
    """a table by content (equal-length literals come in any order: vLLM collects them in a set)"""
    s = info.lexer_shape
    return (sorted((t.name, t.pattern.pattern, t.is_literal, t.literal) for t in s.terminals), sorted(s.literal_strings),
            s.max_literal_len, s.literal_first_chars, s.has_only_literals, s.prefix_set,
            {k: sorted(v) for k, v in s.literals_by_first.items()}, info.extra_token_ids)


def test_the_table_is_vllms(tok, table):
    cfg = mistral_config(reasoning_encoding="special_token")
    own = OWN(cfg, tok)
    assert len(own.extra_token_ids) > 900  # it is worth keeping
    assert content(table(cfg, tok)) == content(own) and table(cfg, tok) is table(cfg, tok)


def test_same_events_and_replies(tok, monkeypatch):
    kept = T.kept(OWN)
    seen = set()
    for name, parts in cases(tok).items():
        ids = ids_of(tok, parts)
        for how, steps in cuts(tok, ids):
            got = []
            for f in (OWN, kept):
                monkeypatch.setattr(E, "_build_drop_info", f)
                got.append(Run(tok).all(steps))
            assert got[0] == got[1], (name, how)
            seen |= {e[0].name for step in got[0][0] for e in step}
        text = "".join(t for t, _ in steps)
        got = []
        for f in (OWN, kept):  # not streamed
            monkeypatch.setattr(E, "_build_drop_info", f)
            r = request()
            reasoning, body, calls = MistralParser(tok, r.tools).parse(text, r, enable_auto_tools=True, model_output_token_ids=ids)
            got.append((reasoning, body, [(c.name, c.arguments) for c in calls or []]))
        assert got[0] == got[1], (name, "not streamed")
    assert {"TEXT_CHUNK", "REASONING_CHUNK", "REASONING_END", "TOOL_CALL_START", "ARG_VALUE_CHUNK"} <= seen
    assert kept.builds == 1


def test_parsers_on_one_table_do_not_disturb_each_other(tok, table):
    steps = {n: next(iter(cuts(tok, ids_of(tok, p))))[1] for n, p in cases(tok).items()}
    chars = {n: list(cuts(tok, ids_of(tok, p)))[-1][1] for n, p in cases(tok).items()}
    alone = {(n, k): Run(tok).all(s) for k, d in (("ids", steps), ("chars", chars)) for n, s in d.items()}
    before = content(table(mistral_config(reasoning_encoding="special_token"), tok))
    runs = {(n, k): (Run(tok), s) for k, d in (("ids", steps), ("chars", chars)) for n, s in d.items()}
    assert len({id(r.p._engine._lexer._shape) for r, _ in runs.values()}) == 1
    for i in range(max(len(s) for _, s in runs.values())):  # one step of each in turn
        for r, s in runs.values():
            if i < len(s):
                r.step(*s[i], finished=i == len(s) - 1)
    assert {k: (r.events, r.deltas) for k, (r, _) in runs.items()} == alone
    assert content(table(mistral_config(reasoning_encoding="special_token"), tok)) == before
    assert content(OWN(mistral_config(reasoning_encoding="special_token"), tok)) == before


def test_one_build_for_a_hundred_chats_with_other_tools(tok, table, monkeypatch):
    calls = []
    f = T.kept(lambda *a: calls.append(1) or OWN(*a))
    monkeypatch.setattr(E, "_build_drop_info", f)
    ids = ids_of(tok, cases(tok)["tool call"])
    steps = next(iter(cuts(tok, ids)))[1]
    want = Run(tok).all(steps)
    for n in range(100):
        names = [(), ("get_weather",), ("get_weather", f"tool_{n}"), (f"other_{n}",)][n % 4]
        r = request(names)
        for _ in range(3):  # vLLM makes three parsers per chat
            MistralParser(tok, r.tools)
        if n % 10 == 1:
            assert Run(tok).all(steps) == want
    assert len(calls) == f.builds == 1 and len(f.tables) == 1


class Tok:
    def __init__(self, tokens, ids=None):
        self.all_special_tokens, self.all_special_ids = tokens, ids or list(range(len(tokens)))


def test_the_key_is_everything_the_function_reads():
    base = mistral_config(reasoning_encoding="special_token")
    new = lambda **k: dataclasses.replace(base, **k)  # noqa: E731
    f = T.kept(OWN)
    t = Tok(["<a>", "<b>", "[THINK]"])
    first = f(base, t)
    assert f(new(name="copy"), Tok(["<a>", "<b>", "[THINK]"])) is first and f.builds == 1  # equal content, other objects
    others = [(base, Tok(["<a>", "<c>", "[THINK]"])), (base, Tok(["<a>", "<b>", "[THINK]"], [0, 5, 2])),
              (new(preserve_tokens=frozenset({"<a>"})), t), (new(terminals={**base.terminals, "X": "<b>"}), t),
              (new(terminals={**base.terminals, "OPEN_BRACE": "("}), t), (new(token_id_terminals={"X": "<b>"}), t)]
    for n, (c, k) in enumerate(others, 2):
        assert content(f(c, k)) == content(OWN(c, k)) and f.builds == n
    grown = Tok(["<a>", "<b>", "[THINK]"])
    f(base, grown)
    grown.all_special_tokens.append("<new>")  # the tokenizer's own list grows: another key
    grown.all_special_ids.append(3)
    assert 3 in f(base, grown).extra_token_ids


def test_bounded_and_vllms_answer_for_tokenizers_without_special_tokens():
    base, f = mistral_config(reasoning_encoding="special_token"), T.kept(OWN)
    for n in range(3 * T.MAX_TABLES):
        f(base, Tok([f"<{n}>"]))
    assert len(f.tables) == T.MAX_TABLES
    n = f.builds
    f(base, Tok([f"<{3 * T.MAX_TABLES - 1}>"]))
    assert f.builds == n  # the latest are the ones kept
    assert f(base, SimpleNamespace()) is None and f(base, Tok([])) is None and f(base, Tok(["[THINK]"])) is None


@pytest.mark.parametrize("file", list(T.FILES))
def test_a_changed_vllm_is_left_alone(tmp_path, caplog, file):
    d = tmp_path / "engine"
    shutil.copytree(ENGINE, d, ignore=shutil.ignore_patterns("__pycache__"))
    module = SimpleNamespace(__file__=str(d / "streaming_parser_engine.py"), _build_drop_info=OWN)
    assert T.patch(module) and module._build_drop_info is not OWN and T.patch(module)
    module = SimpleNamespace(__file__=module.__file__, _build_drop_info=OWN)
    with open(d / file, "a") as f:
        f.write("\n")
    logger = logging.getLogger("vllm")
    logger.addHandler(caplog.handler)
    try:
        assert not T.patch(module) and module._build_drop_info is OWN
        (d / file).unlink()
        assert not T.patch(module) and module._build_drop_info is OWN
        assert not T.patch(SimpleNamespace())
    finally:
        logger.removeHandler(caplog.handler)
    assert f"parser table off, vLLM builds one per parser: vllm/parser/engine/{file} is not" in caplog.text


def python(code, **env):
    e = {k: v for k, v in os.environ.items() if k != T.ENV}
    r = subprocess.run([sys.executable, "-c", code], env={**e, "PYTHONPATH": str(COMPAT_DIR), **env}, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


SHOW = ("import sys; before = 'vllm' in sys.modules; from vllm.parser.mistral import MistralParser; "
        "import vllm.parser.engine.streaming_parser_engine as E; "
        "print(before, hasattr(E._build_drop_info, 'builds'), any('nc95' in type(h).__module__ for h in sys.meta_path))")


def test_the_switch_in_a_fresh_interpreter():
    assert python(SHOW) == ["False", "False", "False"]  # the code's default is 0
    assert python(SHOW, **{T.ENV: "0"}) == ["False", "False", "False"]
    assert python(SHOW, **{T.ENV: "1"}) == ["False", "True", "True"]


def test_a_broken_table_module_does_not_stop_python(tmp_path):
    for f in ("sitecustomize.py", "nc95_mistral_compat.py"):
        shutil.copy(COMPAT_DIR / f, tmp_path)
    (tmp_path / "nc95_parser_table.py").write_text("raise RuntimeError('broken')\n")
    assert python("print('ran')", PYTHONPATH=str(tmp_path), **{T.ENV: "1"}) == ["ran"]


def test_describe(monkeypatch):
    monkeypatch.setenv(T.ENV, "1")
    assert T.describe() == "parser table 1 (built once for all chats)"
    monkeypatch.setitem(T.FILES, "incremental_lexer.py", "0")
    assert T.describe() == "parser table 0 (vLLM's own: vllm/parser/engine/incremental_lexer.py is not vLLM 0.31.0's)"
    monkeypatch.setenv(T.ENV, "0")
    assert T.describe().startswith("parser table 0 (")
