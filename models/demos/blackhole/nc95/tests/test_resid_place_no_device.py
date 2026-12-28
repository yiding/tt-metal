# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where the residual's kernels run: rect_cores' rectangle and what it refuses, the default place on the cards' grid, and the cores'
numbers on the NoCs."""

from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt.fused import resid  # noqa: E402


class Mesh:
    def __init__(self, gx, gy):
        self.grid = SimpleNamespace(x=gx, y=gy)

    def compute_with_storage_grid_size(self):
        return self.grid


def noc(gx, gy, gap_after=7):
    out = {}
    for x in range(gx):
        for y in range(gy):
            nx = x + 1 + (2 if x >= gap_after else 0)  # two columns in between that aren't Tensix cores
            out[(x, y)] = (nx, y + 2)
    return out


def test_rect_cores_widest_rectangle_and_checks(monkeypatch):
    mesh = Mesh(13, 10)
    monkeypatch.setattr(resid, "noc_coords", lambda m: noc(13, 10))
    cs, rect = resid.rect_cores(mesh, 32)
    assert [(c.x, c.y) for c in cs] == [(x, y) for y in range(4) for x in range(8)]
    assert rect == (1, 2, 10, 5)  # spans the gap: allowed, no other core is inside
    cs, rect = resid.rect_cores(mesh, 24)
    assert [(c.x, c.y) for c in cs] == [(x, y) for y in range(2) for x in range(12)]
    bad = noc(13, 10)
    bad[(12, 9)] = (3, 3)  # another core inside the NoC rectangle
    monkeypatch.setattr(resid, "noc_coords", lambda m: bad)
    with pytest.raises(AssertionError, match="holds other cores"):
        resid.rect_cores(mesh, 32)


def test_rect_cores_origin(monkeypatch):
    mesh = Mesh(13, 10)
    monkeypatch.setattr(resid, "noc_coords", lambda m: noc(13, 10, gap_after=20))
    for at, (x0, y0) in (((0, 0), (0, 0)), ((-1, 0), (5, 0)), ((0, -1), (0, 6)), ((-1, -1), (5, 6)), ((2, 3), (2, 3))):
        cs, rect = resid.rect_cores(mesh, 32, at)
        assert [(c.x, c.y) for c in cs] == [(x0 + x, y0 + y) for y in range(4) for x in range(8)], at
        assert rect == (x0 + 1, y0 + 2, x0 + 8, y0 + 5)
    with pytest.raises(AssertionError, match="leaves the"):
        resid.rect_cores(mesh, 32, (6, 0))


@pytest.mark.parametrize("n,w", [(32, 8), (24, 8), (16, 8), (12, 6), (8, 8), (48, 8)])
def test_default_place_bottom_right_on_the_card_grid(monkeypatch, n, w):
    xs = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15]  # the cards' 11 x 10 grid in NoC 0 numbers
    monkeypatch.setattr(resid, "noc_coords", lambda m: {(x, y): (xs[x], y + 2) for x in range(11) for y in range(10)})
    mesh, h = Mesh(11, 10), n // w
    cs, rect = resid.rect_cores(mesh, n, (-1, -1))
    assert [(c.x, c.y) for c in cs] == [(11 - w + x, 10 - h + y) for y in range(h) for x in range(w)]
    assert (rect[2], rect[3]) == (15, 11)  # flush with the far corner
    assert 'os.environ.get("NC95_RESID_RECT_AT", "-1,-1")' in Path(resid.__file__).read_text()


def test_the_cores_numbers_come_from_the_host():
    """asked for once per mesh, for every core of the grid"""
    mesh, asked = Mesh(3, 2), []
    mesh.worker_core_from_logical_core = lambda c: asked.append((c.x, c.y)) or SimpleNamespace(x=c.x + 1, y=c.y + 2)
    want = {(x, y): (x + 1, y + 2) for x in range(3) for y in range(2)}
    assert resid.noc_coords(mesh) == want == resid.noc_coords(mesh) and sorted(asked) == sorted(want)
