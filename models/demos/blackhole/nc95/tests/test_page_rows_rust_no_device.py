# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of page_rows.translate in Rust (tt/fused/page_rows/rust.py): the forms that it has, one kept program for all calls, the
constants that Python and the kernel share, law.rs on the host, and that the check notices what it has to. The kernel itself: tools/page_rows_rust_check.py, on the simulator or a card."""

import glob
import os
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.rust_library import Library  # noqa: E402
from models.demos.blackhole.nc95.tools import page_rows_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt import fused as F  # noqa: E402
from models.demos.blackhole.nc95.tt import paged  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import page_rows, rust_kept  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.page_rows import rust  # noqa: E402

KDIR = os.path.dirname(rust.KERNEL)
SOURCE = open(rust.KERNEL).read()

def test_forms():
    """the page table of every context that is served, and of the longest one of the model, fits"""
    for rows in (33792, 65536, 131072, 262144, 524288):
        assert rust.unsupported(k=2048, width=paged.table_width(rows // paged.BLOCK_ROWS)) is None
    assert rust.unsupported(k=2048, width=272) and rust.unsupported(k=4096, width=16) and rust.unsupported(k=512, width=128)


def test_a_table_that_is_too_long_is_refused(library):
    with pytest.raises(ValueError, match="page_rows: there is no kernel for this form: 272 blocks"):
        page_rows.translate(Tensor(3, 5), view(width=272))
    assert not library.built


# ---------------------------------------------------------------- the call and its program


class Tensor:
    def __init__(self, rows, address):
        self.shape, self.address, self.dtype, self.layout = (1, 1, rows, 2048), address, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
        self.topology = "own"

    def buffer_address(self):
        return self.address

    def memory_config(self):
        return SimpleNamespace(buffer_type=ttnn.BufferType.DRAM)

    def is_sharded(self):
        return False

    def device(self):
        return MESH

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, x):
        self.topology = x


MESH = SimpleNamespace(id=lambda: 0, compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))

@pytest.fixture
def library(monkeypatch):
    lib = Library()
    monkeypatch.setattr(rust, "helper", lambda: lib)
    monkeypatch.setattr(rust, "PROGRAMS", rust_kept.Programs())
    monkeypatch.setattr(rust_kept.fp, "plans_mode", lambda: "on")
    monkeypatch.setattr(F, "grid_cores", lambda mesh, n: [SimpleNamespace(core=ttnn.CoreCoord(i % 11, i // 11), index=i) for i in range(min(n, 110))])
    return lib


def view(lane=0, width=128, address=77):
    return paged.PageView(SimpleNamespace(buffer_address=lambda: address, shape=(1, 1, 32, width)), lane, 2048, width * 2048, width)


def test_one_program_for_all_calls(library, monkeypatch):
    """rows, lane, form and addresses are no other program, and each call writes them all; another width or grid is one"""
    ran = []
    monkeypatch.setattr(F, "run", lambda io, d: ran.append((io, d)))

    def call(rows, lane=0, out=None, first=0, cores=None, width=128, address=500):
        x, pv = Tensor(rows, address), view(lane, width)
        y = page_rows.translate(x, pv, cores, out=out, out_row0=first)
        (io, d), to = ran.pop(), x if out is None else out
        assert y is to and io == [pv.table, x] + ([] if out is None else [out]) and to.topology == "own"
        n = cores or 110
        assert library.words(d) == [address, 77, to.address, n, lane, 11, first]
        assert library.own(d) == {(i % 11, i // 11): dict(core=i) for i in range(n)}
        return len(library.built)

    assert [call(8192), call(3, lane=2), call(1024, address=9), call(3, 1, Tensor(12, 900), 9), call(8192)] == [1] * 5
    assert call(64, cores=7) == 2 and call(64, width=32) == 3 and call(12) == 3
    assert rust.PROGRAMS.stats == {"built": 3, "used_again": 5, "checked": 0}


# ---------------------------------------------------------------- the kernel's sources


def test_the_kernels_constants_and_arguments():
    c = {n: v for n, v in re.findall(r"^const (\w+): u32 = ([^;]+);", SOURCE, re.M)}
    assert int(c["K"]) == rust.K == check.K and c["PIECE"] == "K / PIECES" and int(c["PIECES"]) == 4  # as `dealt` below
    assert int(c["K"]) // int(c["PIECES"]) % int(c["TOGETHER"]) == 0
    names = lambda kind: re.findall(r"(\w+): u32", re.search(r"\n    " + kind + r" \{([^}]*)\}", SOURCE)[1])  # noqa: E731
    assert names("args") == ["core"] and names("shared") == ["cores", "lane", "shift", "first"]  # so each launch writes four numbers, not some for each core
    assert re.search(r"constants \{ (\w+) \}", SOURCE)[1] == "TABLE" and 4 * rust.TABLE <= 1024  # of a stack of about 5 KB


HOST = """
mod law;
fn main() {
    let mut b = Vec::new();
    std::io::Read::read_to_end(&mut std::io::stdin(), &mut b).unwrap();
    let x: Vec<u32> = b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let (shift, n) = (x[0], x[1] as usize);
    let steps: Vec<u32> = x[2..2 + n].iter().enumerate().map(|(i, at)| law::step(i as u32, *at, shift)).collect();
    let mut out: Vec<u8> = x[2 + n..].iter().flat_map(|id| law::pool_row(*id, &steps, shift).to_le_bytes()).collect();
    for workers in [2, 14, 220] { for rows in 1..=60 { out.extend((law::by_pieces(rows, 4, workers) as u32).to_le_bytes()) } }
    std::io::Write::write_all(&mut std::io::stdout(), &out).unwrap();
}
"""


def test_law(tmp_path):
    """law.rs, compiled for the host, against the rule of the check tool: all kinds of ids, block sizes and tables"""
    found = [shutil.which("rustc"), *sorted(glob.glob(os.path.expanduser("~/.rustup/toolchains/*/bin/rustc")))]
    (tmp_path / "none.rs").write_text("fn main() {}")
    works = lambda r: subprocess.run([r, "-o", tmp_path / "none", tmp_path / "none.rs"], capture_output=True).returncode == 0  # noqa: E731
    rustc = next((r for r in found if r and works(r)), None)
    if rustc is None:
        pytest.skip("no rustc for this machine (the kernels' toolchain has only the one for the cores)")
    shutil.copy(os.path.join(KDIR, "law.rs"), tmp_path)
    (tmp_path / "main.rs").write_text(HOST)
    subprocess.run([rustc, "--edition", "2021", "-O", "-C", "overflow-checks=on", "-o", tmp_path / "main", tmp_path / "main.rs"], check=True)
    rng = np.random.default_rng(0)
    for bs, width, blocks in ((2048, 128, 120), (2048, 256, 256), (32, 16, 16), (2048, 32, 17)):
        table = check.tables(1, width, blocks, rng)[0]
        ids = check.ids_of(8, blocks, bs, rng)
        words = np.concatenate([[bs.bit_length() - 1, width], table, ids.reshape(-1)]).astype(np.uint32)
        out = np.frombuffer(subprocess.run([tmp_path / "main"], input=words.tobytes(), stdout=subprocess.PIPE, check=True).stdout, np.uint32)
        assert (out[: ids.size].reshape(ids.shape) == check.pooled(ids, table, bs)).all()
        pieces = out[ids.size :].reshape(3, 60)
        assert (pieces == [[rows * 4 <= workers for rows in range(1, 61)] for workers in (2, 14, 220)]).all()


def dealt(rows, cores):
    """who writes which quarter of a page, as translate.rs says it"""
    workers, out = 2 * cores, []
    for me in range(workers):
        if rows <= workers // 4:
            out += [(me // 4, me % 4)] if me < rows * 4 else []
        else:
            out += [(row, p) for row in range(me, rows, workers) for p in range(4)]
    return out


def test_each_id_has_one_worker():
    for cores in (1, 3, 110):
        for rows in (1, 2, 3, 12, 55, 56, 64, 219, 220, 221, 1024, 2048):
            assert sorted(dealt(rows, cores)) == [(r, p) for r in range(rows) for p in range(4)], (rows, cores)


# ---------------------------------------------------------------- the tool


def test_the_check_notices():
    rng = np.random.default_rng(3)
    ids, table = check.ids_of(4, 120, 2048, rng), check.tables(1, 128, 120, rng)[0]
    assert (ids[3] == check.NONE).all() and (ids[2, :4] == [0, 2047, 119 * 2048, 120 * 2048 - 1]).all()
    want = check.pooled(ids, table, 2048)
    assert ((want == check.NONE) == (ids == check.NONE)).all() and (want[2, :4] == [table[0] * 2048, table[0] * 2048 + 2047, table[119] * 2048, table[119] * 2048 + 2047]).all()
    got = np.full((9, 2048), check.OLD)
    got[5:] = want
    assert not check.judge(got, want, 5)
    got[4, 7], got[6, 9] = 0, 0
    assert check.judge(got, want, 5) == {"rows": 1, "other rows": 1}
    assert check.judge(want, check.planted(want)) == {"rows": 1}
