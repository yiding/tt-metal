# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_attend_check's judge, with the host in the kernel's place: an arithmetic as the kernel's passes, and a slightly worse one doesn't."""

import pytest
import torch

from models.demos.blackhole.nc95.tools import sparse_attend_check as T


def _verdict(noise=3.1e-5, bits=10, scale=1.0, exp=0.0, drop=None):
    """(heads over their limit, mean of error / predicted error). noise: of the scores, as a part of the products' sizes"""
    (q, pool, ids), g, over, ratios = T.rows(0), torch.Generator().manual_seed(9), 0, []
    normal = lambda like: torch.randn(like.shape, generator=g, dtype=torch.float64)  # noqa: E731
    for r, n in enumerate(T.KEYS):
        if n == 0:
            continue
        kv = pool[ids[r, :n].long()]
        x = torch.einsum("hd,kd->hkd", q[r].double().reshape(8, 256), kv[:, 256:].double()) / 16
        s = (x.sum(-1) + normal(x[..., 0]) * noise * x.abs().sum(-1)) * scale
        m, e = torch.frexp((s - s.amax(-1, keepdim=True)).exp() * (1 + exp * normal(s)))
        p = torch.ldexp(torch.round(m * 2.0 ** (bits + 1)) / 2.0 ** (bits + 1), e)
        if drop is not None and n > drop:
            p[:, drop] = 0
        err, rms, limit = T.judge(q[r], kv, (p @ kv[:, :256].double() / p.sum(-1, keepdim=True)).to(torch.bfloat16))
        over += int((err > limit).sum())
        ratios += [float(a / b) for a, b in zip(err, rms) if b > 0]
    return over, sum(ratios) / len(ratios)


def test_right():
    over, mean = _verdict()
    assert over == 0 and mean <= T.MEAN - 0.03


@pytest.mark.parametrize("worse", [dict(noise=6.2e-5), dict(bits=7), dict(exp=1e-3), dict(scale=1.001), dict(drop=700)], ids=str)
def test_worse(worse):
    over, mean = _verdict(**worse)
    assert over > 0 or mean > T.MEAN


def test_rows_cover_the_real_sizes():
    q, pool, ids = T.rows(0)
    size = lambda r: torch.einsum("hd,kd->hkd", q[r].double().reshape(8, 256), pool[ids[r].long()][:, 256:].double()).abs().sum(-1).mean(-1) / 16  # noqa: E731
    at = torch.stack([size(r) for r in (0, 2)])
    assert at[1].max() > 50 and at[0].max() > 70 and at[1].min() < 2
    assert all(((at > a) & (at < a + 12)).any() for a in range(8, 55, 10))
