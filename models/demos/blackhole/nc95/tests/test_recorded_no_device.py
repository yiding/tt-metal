# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/recorded.py: what the kernel checks compare a kernel's bits with"""

import pytest
import torch

from models.demos.blackhole.nc95.tools import recorded


@pytest.fixture
def made(tmp_path, monkeypatch):
    """records with one case, and its inputs and results"""
    monkeypatch.setattr(recorded, "FOLDER", str(tmp_path))
    x, y = [torch.arange(6)], [torch.randn(2, 32), torch.randn(4).bfloat16()]
    r = recorded.Records("some", record=True)
    assert r.same("a", x, y)
    r.close()
    return x, y


def test_one_other_bit_is_noticed(made):
    x, y = made
    r = recorded.Records("some")
    assert r.same("a", x, [t.clone() for t in y])
    for i, kind in ((0, torch.int32), (1, torch.int16)):
        z = [t.clone() for t in y]
        z[i].view(kind).view(-1)[3] ^= 1
        assert not r.same("a", x, z)
    zero = [torch.zeros(3), -torch.zeros(3)]
    assert recorded.digest(zero[:1]) != recorded.digest(zero[1:])
    assert not r.same("a", x, [y[0].reshape(4, 16), y[1]]) and not r.same("a", x, y[:1])


def test_a_case_that_says_nothing_is_an_error(made):
    """other inputs than those of the record, or no record at all"""
    x, y = made
    r = recorded.Records("some")
    with pytest.raises(Exception, match="a"):
        r.same("a", [x[0] + 1], y)
    with pytest.raises(KeyError, match="b"):
        r.same("b", x, y)
    with pytest.raises(FileNotFoundError):
        recorded.Records("other")
    r = recorded.Records("some", unrecorded=True)
    assert r.same("b", x, y) and r.missing == 1 and not r.same("a", x, y[::-1])
