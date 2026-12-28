# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of gdp_step's Rust kernel (tt/fused/gdp_step/rust.py): the arguments that say which core has which part, and
when a program is used again. The kernel itself: tools/gdp_rust_check.py on the simulator."""

from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

import torch  # noqa: E402

from models.demos.blackhole.nc95.tools import gdp_capture  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import gdp_step  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.gdp_step import rust  # noqa: E402


def _kernel():
    """stands for ttnn_rust's kernel: its classes for arguments"""
    role = SimpleNamespace(Alone=lambda: "alone", First=lambda: "first", Other=lambda to: ("other", to))
    return SimpleNamespace(Args=lambda **k: SimpleNamespace(**k), Role=role)


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_parts(lanes):
    heads, rows = 12, 3
    at = lambda lane, h, d: (lane, h, d)  # noqa: E731
    words, slots, lane_places = [7, 0, 5, 1][:lanes], [], {}
    for lane in range(lanes):
        got = rust.core_args(_kernel(), at, lanes=lanes, heads=heads, rows=rows, words=words, lane=lane)
        assert [(a.head, a.half) for _, a in got] == [(h, d) for h in range(heads) for d in range(2)]
        for slot, a in got:
            slots.append(slot)
            assert slot == (lane * heads + a.head) * 2 + a.half  # gdp_step's cores
            assert a.row0 == lane * rows and a.lane == words[lane]
            # The places of both halves are all of the link's buffers, on both cores.
            both = [(lane, a.head, 0), (lane, a.head, 1)]
            assert a.halves == [(0, 4, 4 * a.half, both)] and a.gated == [(0, 1, a.half, both)]
            if lanes == 1:
                assert a.role == "alone"
            elif lane == 0:
                assert a.role == "first"
            else:
                kind, [(first, n, place, to)] = a.role
                assert (kind, first, n, to) == ("other", 0, 1, [(0, a.head, a.half)])
                lane_places.setdefault((a.head, a.half), []).append(place)
    assert slots == list(range(lanes * heads * 2))
    assert all(p == list(range(lanes - 1)) for p in lane_places.values()) and len(lane_places) == (24 if lanes > 1 else 0)


def test_own_taps():
    """row 4 i + t of a core's two tiles is tap t of the i-th column of tiles that the kernel gives it, and the other rows are 0; gdp_capture gets the taps back"""
    H, C = 12, 12 * 704
    x = torch.arange(1, 2 * 4 * C + 1, dtype=torch.int32).reshape(2, 4, C)
    own = gdp_step.own_taps(x, H)
    assert tuple(own.shape) == (2, 32, 128 * H)
    seen = []
    for h in range(H):
        for d in range(2):
            columns = gdp_step.own_columns(H, h, d)
            # q's, k0's, k1's and k2's four tiles, of which this half has two groups, and its tile of v0 to v2
            groups = [[h * 4 + i for i in range(4)]] + [[H * 4 + h * 12 + g * 4 + i for i in range(4)] for g in range(3)]
            assert columns[:8:2] == groups[2 * d] and columns[1:8:2] == groups[2 * d + 1]
            assert columns[8:] == [H * 16 + h * 6 + v * 2 + d for v in range(3)]
            seen += columns
            tiles = own[..., (h * 2 + d) * 64 :][..., :64]
            rows = torch.cat([tiles[..., :32], tiles[..., 32:]], -2)
            assert torch.equal(rows[:, :44], torch.stack([x[:, t, c * 32 : c * 32 + 32] for c in columns for t in range(4)], 1)) and not rows[:, 44:].any()
    assert sorted(seen) == list(range(C // 32))
    assert torch.equal(gdp_capture.Recorder(gdp_step, 1, 1).in_order(own, H), x)


def test_a_kept_program_for_each_form(monkeypatch):
    """a part for each lane with its own tensors, which later calls write into the first one's program; the fold's words are in the cores' arguments"""
    from models.demos.blackhole.nc95.tests.rust_library import Library
    from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH, Tensor
    from models.demos.blackhole.nc95.tt.fused import rust_kept

    lib = Library()
    lib.classes = vars(_kernel())
    monkeypatch.setattr(rust, "helper", lambda: lib)
    monkeypatch.setattr(rust, "PROGRAMS", rust_kept.Programs())
    monkeypatch.setattr(rust_kept.fp, "plans_mode", lambda: "on")
    cores = [ttnn.CoreCoord(i % 11, i // 11) for i in range(16)]

    def call(at, words=(0, 5), folds=True):
        new = iter(range(at, at + 1000, 8))
        t = lambda: Tensor((1, 1, 32, 64), next(new))  # noqa: E731
        P, db, gc, o_norm, out, fold, *rest = [t() for _ in range(6)]
        db.padded_shape = db.shape
        taps = t()
        wins, Ss, snaps, hists = ([t() for _ in range(2)] for _ in range(4))
        d = rust.program(P, db, wins, taps, gc, o_norm, Ss, heads=4, rows=3, snaps=snaps, hists=hists, out=out, shard=None, fold=(fold, words) if folds else None,
                         verify=False, cores=cores, mesh=MESH)
        for lane in range(2):
            its = [P, wins[lane], taps, db, gc, o_norm, Ss[lane], snaps[lane], hists[lane]]
            assert lib.words(d, lane) == [*(x.address for x in its), fold.address if folds else 0, out.address, out.address]
            own = lib.own(d, lane)
            assert list(own) == [(c.x, c.y) for c in cores[8 * lane : 8 * lane + 8]] and {a.lane for a in own.values()} == {words[lane] if folds else 0}
        return len(lib.built)

    assert [call(0), call(2000), call(0, words=(1, 5)), call(0), call(0, folds=False)] == [1, 1, 2, 2, 3]
