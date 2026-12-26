# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One table of special tokens for all of vLLM's chat parsers (NC95_VLLM_PARSER_CACHE=1; the user approved it 2026-12-26).

vLLM 0.31.0 builds, in every streaming parser engine, a table of the tokenizer's special tokens that the parser drops
(vllm/parser/engine/streaming_parser_engine.py `_build_drop_info`: one compiled regex per token). nc95's tokenizer has
about a thousand of them: 51 ms per parser on one core, three parsers per chat before the scheduler sees the request
(note `2026-12-26 - nc95 sp1 prompts in lockstep`, `Why the first one goes alone`). This module keeps the finished tables,
keyed by the content of everything that function reads.

What is shared is only read: the engine copies `extra_token_ids` into its own dict and the lexers read the LexerShape
("Immutable ... shared across all IncrementalLexer instances"); buffers and states belong to each parser. That holds for
the files in FILES as they are in vLLM 0.31.0, so their hashes are checked before anything is replaced. On any difference
vLLM's function stays, with a warning in the log; nothing here ever raises into the server.

Installed by the sitecustomize next to this file, by a hook that acts when vLLM imports the module: no vLLM import here.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.machinery
import importlib.util
import logging
import os
import sys
import threading
import time
from collections import OrderedDict

ENV = "NC95_VLLM_PARSER_CACHE"  # 1: on; unset or 0: vLLM's own function, untouched (the launcher sets 1)
MODULE = "vllm.parser.engine.streaming_parser_engine"
NAME = "_build_drop_info"
FILES = {  # sha256 in vLLM 0.31.0: the function, and everything that holds or reads what it returns
    "streaming_parser_engine.py": "57cbafdc8586a33fb45b2a0e22dd04dd73ed8bb3c3fe71591d785d120e9f8a6e",
    "incremental_lexer.py": "2bc1c24768cba2e13420dd0802ff98a4a4f83e3b7337c8c3c0dc49f198eb0cc6",
    "token_id_scanner.py": "5800a7db3ab9dd505f9f6dbdcdcda5b98a4c530e4417d2e0dfadc3b53a7c972e",
    "parser_engine_config.py": "20f6629cda81f6f42e27621561ff2091cdaaab4c14dad68cb2aa7fac209bb703",
}
MAX_TABLES = 8  # one per parser format and tokenizer; a server has one or two
logger = logging.getLogger("vllm.nc95.parser_table")  # under "vllm": the server's logging config shows it


def key(config, tokenizer) -> tuple:
    """everything `_build_drop_info` reads, by content"""
    return (tuple(tokenizer.all_special_tokens), tuple(tokenizer.all_special_ids),
            frozenset(config.token_id_terminals.values()), frozenset(config.terminal_literals),
            frozenset(config.preserve_tokens),
            tuple((d.name, d.pattern.pattern, d.pattern.flags, d.is_literal, d.literal) for d in config.terminal_defs))


def kept(build):
    """`build` (vLLM's function) with its last MAX_TABLES results kept; `.builds` counts its calls, `.tables` holds them"""
    tables: OrderedDict = OrderedDict()
    lock = threading.Lock()

    @functools.wraps(build)
    def build_drop_info(config, tokenizer):
        try:
            k = key(config, tokenizer)
            hash(k)
        except Exception:  # noqa: BLE001 (a tokenizer without special tokens, ...: vLLM's own answer)
            return build(config, tokenizer)
        with lock:
            if k in tables:
                tables.move_to_end(k)
                return tables[k]
            t = time.perf_counter()
            info = tables[k] = build(config, tokenizer)
            build_drop_info.builds += 1
            if len(tables) > MAX_TABLES:
                tables.popitem(last=False)
            if build_drop_info.builds <= 2 * MAX_TABLES:
                logger.info("nc95 parser table: table %d built in %.1f ms (%d special tokens), kept for later chats",
                            build_drop_info.builds, 1e3 * (time.perf_counter() - t), len(k[0]))
            return info

    build_drop_info.builds, build_drop_info.tables = 0, tables
    return build_drop_info


def why_not(folder: str) -> str | None:
    """None if vllm/parser/engine at `folder` is what this module was written for, else what differs"""
    for f, want in FILES.items():
        try:
            with open(os.path.join(folder, f), "rb") as fh:
                have = hashlib.sha256(fh.read()).hexdigest()
        except OSError as e:
            return f"vllm/parser/engine/{f}: {type(e).__name__}"
        if have != want:
            return f"vllm/parser/engine/{f} is not vLLM 0.31.0's"
    return None


def patch(module) -> bool:
    """replace the function in the imported module, or leave it and say why"""
    try:
        if hasattr(getattr(module, NAME, None), "builds"):
            return True
        reason = why_not(os.path.dirname(module.__file__))
        if reason is None:
            setattr(module, NAME, kept(getattr(module, NAME)))
            return True
    except Exception as e:  # noqa: BLE001 (the server runs without the table)
        reason = f"{type(e).__name__}: {e}"
    logger.warning("nc95 parser table off, vLLM builds one per parser: %s", reason)
    return False


class _Hook:
    """a sys.meta_path entry that patches MODULE right after vLLM has imported it, then does nothing more"""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name != MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                patch(module)

            spec.loader.exec_module = exec_module
        return spec


def install() -> bool:
    """with the switch on: patch now if vLLM's module is imported already, else when it is. False: the switch is off"""
    if os.environ.get(ENV, "0").strip() != "1":
        return False
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
    elif not any(isinstance(h, _Hook) for h in sys.meta_path):
        sys.meta_path.insert(0, _Hook())
    return True


def describe() -> str:
    """for the launch line; vLLM isn't imported"""
    if os.environ.get(ENV, "0").strip() != "1":
        return f"parser table 0 ({ENV}=0: vLLM builds one per parser)"
    reason = why_not(os.path.join(os.path.dirname(importlib.util.find_spec("vllm").origin), "parser", "engine"))
    return "parser table 1 (built once for all chats)" if reason is None else f"parser table 0 (vLLM's own: {reason})"
