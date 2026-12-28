# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/rust_words.py: a library that says where the words of a program are is asked, an older one leaves them in each kernel's descriptor.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_rust_words_no_device.py
"""

import sys
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import rust_words


def program():
    kernel = lambda source: SimpleNamespace(kernel_source=source, common_runtime_args=[1, 2], runtime_args={3: {4: [5]}})  # noqa: E731
    return SimpleNamespace(kernels=[*(kernel("a.rs") for _ in range(6)), kernel("b.cpp")])


@pytest.mark.parametrize("module", [None, SimpleNamespace(safe_program=SimpleNamespace())], ids=["no library", "without words_of"])
def test_from_the_descriptor(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "ttnn_rust", module)
    p = program()
    assert rust_words.is_rust(p, 5) and not rust_words.is_rust(p, 6)
    rust_words.set_common(p, 1, [7, 8])
    assert [rust_words.common_of(p, i) for i in range(7)] == [[1, 2]] * 3 + [[7, 8]] * 3 + [[1, 2]]
    assert rust_words.words_of(p, 0, (3, 4)) == rust_words.words_of(p, 6, (3, 4)) == [5]


def test_from_the_library(monkeypatch):
    """but for a C++ kernel in the same program, which has its own"""
    given = []
    lib = SimpleNamespace(words_of=lambda p, i, core: ("words", i, core), common_of=lambda p, i: ("common", i), rewrite=lambda p, part, common: given.append((part, common)))
    monkeypatch.setitem(sys.modules, "ttnn_rust", SimpleNamespace(safe_program=lib))
    p = program()
    assert rust_words.words_of(p, 4, (3, 4)) == ["words", 4, (3, 4)] and rust_words.common_of(p, 4) == ["common", 4]
    assert rust_words.words_of(p, 6, (3, 4)) == [5] and rust_words.common_of(p, 6) == [1, 2]
    rust_words.set_common(p, 1, [7, 8])
    assert given == [(1, [7, 8])] and rust_words.common_of(p, 6) == [1, 2]
