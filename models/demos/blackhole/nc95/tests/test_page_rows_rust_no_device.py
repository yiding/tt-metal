# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of page_rows.translate in Rust (tt/fused/page_rows/rust.py): the switch, the forms that take the C++ path,
errors without the toolchain, one kept program for all calls, the constants that Python and the kernel share, law.rs on the host,
and that the tools notice what they have to. The kernel itself: tools/page_rows_rust_check.py, on the simulator or a card."""

import glob
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import page_rows_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tools import page_rows_rust_prompts as prompts  # noqa: E402
from models.demos.blackhole.nc95.tools import page_rows_rust_time as timing  # noqa: E402
from models.demos.blackhole.nc95.tt import fused as F  # noqa: E402
from models.demos.blackhole.nc95.tt import paged  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import page_rows  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.page_rows import rust  # noqa: E402

KDIR = os.path.dirname(rust.KERNEL)
SOURCE = open(rust.KERNEL).read()
FORM = dict(k=2048, width=128)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(rust, "RAN", {"rust": 0, "cpp": 0, "cpp_because": {}})
    monkeypatch.delenv(rust.SWITCH, raising=False)


def test_switch(monkeypatch):
    assert not rust.enabled() and not rust.select(**FORM)
    monkeypatch.setenv(rust.SWITCH, "1")
    assert rust.select(**FORM) and not rust.select(k=512, width=128)
    assert rust.RAN == {"rust": 1, "cpp": 2, "cpp_because": {"rows of 512 ids": 1}}
    for v in ("yes", "", "2"):
        monkeypatch.setenv(rust.SWITCH, v)
        with pytest.raises(ValueError):
            rust.enabled()


def test_forms():
    """the page table of every context that is served, and of the longest one of the model, fits"""
    for rows in (33792, 65536, 131072, 262144, 524288):
        assert rust.unsupported(k=2048, width=paged.table_width(rows // paged.BLOCK_ROWS)) is None
    assert rust.unsupported(k=2048, width=272) and rust.unsupported(k=4096, width=16)


def test_missing_toolchain(monkeypatch, tmp_path):
    for root in (None, str(tmp_path)):
        monkeypatch.delenv("TT_METAL_RUST_TOOLCHAIN", raising=False)
        if root:
            monkeypatch.setenv("TT_METAL_RUST_TOOLCHAIN", root)
        with pytest.raises(RuntimeError, match="TT_METAL_RUST_TOOLCHAIN"):
            rust.helper()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("")
    monkeypatch.setitem(sys.modules, "ttnn_rust", None)  # as if it can't be imported
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        rust.helper()


def test_switch_off_needs_no_toolchain():
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused.page_rows import rust\n"
            "assert not rust.select(k=2048, width=128) and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", rust.SWITCH)}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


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
NAMES = ["core", "cores", "lane", "shift", "first"]


class Library:
    """ttnn_rust: a program with its words. A tensor's are its address and its pages"""

    def __init__(self):
        words = lambda t: ([2] * len(t), [w for x in t.values() for w in (x.buffer_address(), x.shape[-2])])  # noqa: E731
        self.builds, self.names, self.safe_program = 0, NAMES, SimpleNamespace(tensor_args=lambda _, t: words(t))

    def kernel(self, source, **constants):
        return SimpleNamespace(KERNEL={"args": self.names}, constants=constants, Args=lambda **kw: [kw[n] for n in NAMES], part=lambda *a: a)

    def fused(self, parts):
        ((tensors, cores),) = parts
        self.builds += 1
        common = self.safe_program.tensor_args(None, tensors)[1]

        def kernel():
            words = {}
            for (x, y), w in cores:
                words.setdefault(x, {})[y] = list(w)
            return SimpleNamespace(common_runtime_args=list(common), runtime_args=words)

        return SimpleNamespace(kernels=[kernel() for _ in range(3)], cbs=[], semaphores=[], custom_program_hash=5)


@pytest.fixture
def library(monkeypatch):
    lib = Library()
    monkeypatch.setattr(rust, "helper", lambda: lib)
    monkeypatch.setattr(rust, "PLANS", rust.fp.MeshCache())
    monkeypatch.setattr(rust, "STATS", {"built": 0, "used_again": 0, "checked": 0})
    monkeypatch.setattr(rust.fp, "plans_mode", lambda: "on")
    monkeypatch.setattr(ttnn, "ProgramDescriptor", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(F, "grid_cores", lambda mesh, n: [SimpleNamespace(core=ttnn.CoreCoord(i % 11, i // 11), index=i) for i in range(min(n, 110))])
    return lib


def view(lane=0, width=128, address=77):
    return paged.PageView(SimpleNamespace(buffer_address=lambda: address, shape=(1, 1, 32, width)), lane, 2048, width * 2048, width)


def test_one_program_for_all_calls(library, monkeypatch):
    """rows, lane, form and addresses are no other program, and each call writes them all; another width or grid is one"""
    ran = []
    monkeypatch.setattr(F, "run", lambda io, d: ran.append((io, d)))
    monkeypatch.setenv(rust.SWITCH, "1")

    def call(rows, lane=0, out=None, first=0, cores=None, width=128, address=500):
        x, pv = Tensor(rows, address), view(lane, width)
        y = page_rows.translate(x, pv, cores, out=out, out_row0=first)
        (io, d), to = ran.pop(), x if out is None else out
        assert y is to and io == [pv.table, x] + ([] if out is None else [out]) and to.topology == "own"
        n = cores or 110
        for k in d.kernels:
            assert k.common_runtime_args == [address, rows, 77, 32, to.address, to.shape[-2]]
            assert [k.runtime_args[i % 11][i // 11] for i in range(n)] == [[i, n, lane, 11, first] for i in range(n)]
        return library.builds

    assert [call(8192), call(3, lane=2), call(1024, address=9), call(3, 1, Tensor(12, 900), 9), call(8192)] == [1] * 5
    assert call(64, cores=7) == 2 and call(64, width=32) == 3 and call(12) == 3
    assert rust.STATS == {"built": 3, "used_again": 5, "checked": 0} and rust.RAN["cpp"] == 0


def test_kept_program_modes(library, monkeypatch):
    call = lambda rows: rust.program(Tensor(rows, 5), view(), Tensor(rows, 5), 0)  # noqa: E731
    monkeypatch.setattr(rust.fp, "plans_mode", lambda: "off")
    call(3), call(3)
    assert library.builds == 2 and rust.STATS["built"] == 0
    monkeypatch.setattr(rust.fp, "plans_mode", lambda: "check")
    monkeypatch.setattr(rust.fp, "describe", lambda d: str([(k.common_runtime_args, k.runtime_args) for k in d.kernels]))
    call(3), call(4)
    assert rust.STATS == {"built": 1, "used_again": 1, "checked": 2}
    from models.demos.blackhole.nc95.tt.fused.moe_grouped.rust import Plan

    monkeypatch.setattr(Plan, "descriptor", lambda self, common, numbers: SimpleNamespace(kernels=self.kernels, custom_program_hash=5))  # forgets to write
    with pytest.raises(RuntimeError, match="is not the one that a new build gives"):
        call(8)


def test_other_arguments_of_the_kernel_are_refused(library):
    library.names = ["core", "cores", "shift", "lane", "first"]
    with pytest.raises(RuntimeError, match="has the arguments"):
        rust.program(Tensor(3, 5), view(), Tensor(3, 5), 0)


def test_switch_off_runs_the_cpp_kernel(library, monkeypatch):
    ran = []
    monkeypatch.setattr(F, "run", lambda io, d: ran.append(d))
    for name, f in dict(core_ranges=lambda *a: "crs", reader=lambda source, *a: source, cb=lambda *a: "cb", program=lambda k, c: k).items():
        monkeypatch.setattr(F, name, f)
    page_rows.translate(Tensor(3, 5), view())
    assert ran == [[page_rows.TRANSLATE]] and library.builds == 0 and rust.RAN["cpp"] == 1


# ---------------------------------------------------------------- the kernel's sources


def test_the_kernels_constants_and_arguments():
    c = {n: v for n, v in re.findall(r"^const (\w+): u32 = ([^;]+);", SOURCE, re.M)}
    assert int(c["K"]) == rust.K == check.K and c["PIECE"] == "K / PIECES" and rust.K // int(c["PIECES"]) == page_rows.CHUNK
    assert int(c["K"]) // int(c["PIECES"]) % int(c["TOGETHER"]) == 0
    assert re.findall(r"(\w+): u32", re.search(r"args \{([^}]*)\}", SOURCE)[1]) == NAMES
    assert re.search(r"constants \{ (\w+) \}", SOURCE)[1] == "TABLE" and 4 * rust.TABLE <= 1024  # of a stack of about 5 KB


def test_the_kernel_is_safe():
    law = open(os.path.join(KDIR, "law.rs")).read()
    assert "#![forbid(unsafe_code)]" in SOURCE and not re.search(r"\bunsafe\b", law)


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


# ---------------------------------------------------------------- the tools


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


def test_times_and_prompts_are_judged():
    ids = timing.ids_of("prompt", 3000, 128 * 2048, np.random.default_rng(0))
    assert [(ids[r] != check.NONE).sum() for r in (0, 9, 2047, 2999)] == [1, 10, 2048, 2048]
    turn = lambda cpp, rust_, cpp2, rust2: {"p": {"cpp": [cpp] * 3, "rust": [rust_] * 3, "cpp2": [cpp2] * 3, "rust2": [rust2] * 3}}  # noqa: E731
    assert prompts.judge(turn(100, 60, 102, 61))["p"] == {"cpp": 101, "rust": 60.5, "change": -40.5, "noise": 2, "ok": True}
    assert prompts.judge(turn(100, 102, 101, 102))["p"]["ok"] is False and prompts.judge(turn(100, 101, 102, 102))["p"]["ok"] is True


@pytest.mark.parametrize("fault", [None, "id", "hidden", "never called", "longer"])
def test_the_prompts_tool(monkeypatch, tmp_path, fault):
    """its whole course with a model of three lines, and what it has to notice"""
    import json

    import torch

    from models.demos.blackhole.nc95.tt import model, runtime

    class Ids(SimpleNamespace):
        shape = (1, 1, 4, 2048)

    def translate(idx, pv, out=None):
        arm = "rust" if rust.enabled() else "cpp"
        rust.RAN[arm] += 1
        x = idx.x + 2048
        if fault == "id" and arm == "rust":
            x[1, 5] += 1
        (idx if out is None else out).x = x
        return idx if out is None else out

    class Model:
        def __init__(self, mesh, **kw):
            pass

        def new_state(self, mtp):
            assert self.paged_order == 5
            return {}

        def reset_state(self, st):
            st.clear()

        def prefill(self, tokens, st, mtp):
            for _ in range(0 if fault == "never called" else 2):
                page_rows.translate(Ids(x=torch.arange(8192).view(4, 2048)), "pv")
            st["h_last"] = Ids(x=torch.tensor([float(len(tokens)) + (fault == "hidden" and rust.enabled())]))
            clock[0] += 2.0 if fault == "longer" and rust.enabled() else 1.0
            return 7, None

    clock = [0.0]
    monkeypatch.setattr(prompts.time, "perf_counter", lambda: clock.__setitem__(0, clock[0] + 0.001) or clock[0])
    monkeypatch.setenv(rust.SWITCH, "0")
    for what, name, f in ((paged, "PAGED", True), (runtime, "open_mesh", lambda n: "mesh"), (runtime, "close_mesh", lambda m: None), (model, "NC95Device", Model),
                          (page_rows, "translate", translate), (F, "allocate", lambda *a: Ids()), (ttnn, "deallocate", lambda x: None),
                          (ttnn, "get_device_tensors", lambda t: [t, t]), (ttnn, "to_torch", lambda t: t.x.clone())):
        monkeypatch.setattr(what, name, f)
    (tmp_path / "p.json").write_text(json.dumps([{"id": i, "tokens": [1] * n} for i, n in (("a", 5), ("b", 9))]))
    monkeypatch.setattr(sys, "argv", ["x", "--prompts", str(tmp_path / "p.json"), "--ids", "a", "b", "--reps", "3", "--out", str(tmp_path / "o.json")])
    assert prompts.main() == (0 if fault is None else 1)
    got = json.load(open(tmp_path / "o.json"))
    assert got["ok"] == (fault is None) and len(got["runs"]) == 4 * 2 * 3 and page_rows.translate is translate
    if fault is None:
        assert got["bits"]["a"] | {"none": 0} == {"tokens": 5, "calls": 2, "rows": [4], "different": 0, "none": 0, "same token and hidden row": True, "ok": True}
    if fault == "id":
        assert got["bits"]["b"]["different"] == 2 * 2
