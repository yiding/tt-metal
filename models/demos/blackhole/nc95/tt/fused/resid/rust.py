# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The norms in safe Rust: ln (NC95_LN_RUST=1), with the core that adds the sums of all cores (kernels/summer.rs).

Same tensors and the same bits as the C++ kernels in the rows that the step has; the other rows of the output are 0 (the
C++ kernels leave there what the input has). The hidden is split over the same number of cores, and one more core adds
their sums, computes the statistic once and gives it back.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SOURCES = {n: os.path.join(KDIR, f"{n}.rs") for n in ("ln", "summer")}
SWITCHES = {"ln": "NC95_LN_RUST"}
MAX_CORES, PAGE, ADDED = 32, 1024, 1  # as in kernels/sums.rs
# How many programs each path launched (or recorded into a trace) in this process, and why the C++ path ran with the
# switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in SWITCHES}
_SUMS = fp.MeshCache()


def enabled(name: str) -> bool:
    v = os.environ.get(SWITCHES[name], "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCHES[name]}={v!r}: 0 (default, the C++ kernels) or 1")
    return v == "1"


def helper(name: str):
    """The module ttnn_rust of the toolchain. Imported only here, so with the switches off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError(f"{SWITCHES[name]}=1 needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust kernels "
                           f"(a folder with bin/tt-rust-kernel), it is {root!r}")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"{SWITCHES[name]}=1 needs the toolchain's Python module ttnn_rust: put {root}/python into "
                           f"PYTHONPATH ({e})") from e
    return ttnn_rust


def unsupported_ln(*, rows: int, bf16: bool, n: int) -> str | None:
    """Why this form takes the C++ path, or None. n: the cores that share the hidden."""
    if not 1 <= rows <= 16:
        return f"{rows} rows"
    if not bf16:
        return "an input that isn't bfloat16"
    if n > MAX_CORES:
        return f"{n} cores"
    return None


def select(name: str, why: str | None) -> bool:
    """Whether this call runs the Rust kernels; counts it in RAN. why: what the form has that they don't."""
    ran = RAN[name]
    if not enabled(name):
        ran["cpp"] += 1
        return False
    if why:
        ran["cpp"] += 1
        ran["cpp_because"][why] = ran["cpp_because"].get(why, 0) + 1
        return False
    ran["rust"] += 1
    return True


def bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def place(s: int, c: int) -> int:
    """kernels/sums.rs, `place`: the first number of core c's sum s in the summer's page"""
    return 256 * (s + 2 * (c % 8 // 4)) + 16 * (4 * (c % 4) + c // 8)


def cores(mesh, n: int):
    """The cores that share the hidden, as resid's default rectangle at the right bottom corner, and the summer next to it."""
    from models.demos.blackhole.nc95.tt.fused import resid

    cs, _ = resid.rect_cores(mesh, n, resid.RECT_AT)
    x, y = int(cs[0].x), int(cs[0].y)
    taken = {(int(c.x), int(c.y)) for c in cs}
    grid = mesh.compute_with_storage_grid_size()
    near = [(x - 1, y + 1), (x - 1, y), (x, y - 1), (int(cs[-1].x) + 1, y), (x, int(cs[-1].y) + 1)]
    summer = next(c for c in near if 0 <= c[0] < grid.x and 0 <= c[1] < grid.y and c not in taken)
    return [(int(c.x), int(c.y)) for c in cs], summer


def sums_page(mesh, summer):
    """The page in the summer's L1 to which the cores write their sums. One per place of the summer, as long as the mesh is
    open: each program overwrites all that it reads there and uses."""
    t = _SUMS.get(mesh, summer)
    if t is None:
        c = ttnn.CoreCoord(*summer)
        spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]), [1, PAGE], ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        t = _SUMS.put(mesh, fp.allocate([1, 1, 1, PAGE], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, config), summer)
    return t


def compute_config(rows: int):
    # A place in Dst for each group of 4 rows and one more: 13 to 16 rows need more than half of Dst.
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=rows > 12)


def program(source: str, name: str, tensors: dict, form: dict, *, n: int, count: int, rows: int, numbers: int, eps: float, norm: int, mesh):
    """The ProgramDescriptor: the n cores that share the hidden (kernels/SOURCE.rs with the constants `form`), then the
    summer. count: the sums of each core. numbers: of a row of the hidden. norm: as the summer's NORM."""
    from models.demos.blackhole.nc95.tt.fused.moe_route.rust import planned

    rust = helper(name)
    at, summer = cores(mesh, n)
    page = sums_page(mesh, summer)
    k = rust.kernel(SOURCES[source], **form)
    s = rust.kernel(SOURCES["summer"], N=n, SUMS=count, ROWS=rows, INV=bits(1.0 / numbers), EPS=bits(eps), NORM=norm)
    parts = ((k, {**tensors, "sums": page}), (s, {"sums": page}))

    def build():
        noc = lambda c: (lambda v: (v.x, v.y))(mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)))  # noqa: E731
        to = [noc(c) for c in at]
        rects = [(*a, *b, (b[0] - a[0] + 1) * (b[1] - a[1] + 1)) for a, b in rust.safe_program.rectangles(to)]
        return rust.fused([
            k.part(parts[0][1], [(c, k.Args(core=i, added=noc(summer))) for i, c in enumerate(at)], compute=compute_config(rows)),
            s.part(parts[1][1], [(summer, s.Args(added=n, to=(to, rects)))], compute=compute_config(1))], semaphores={ADDED: [*at, summer]})

    args = [rust.safe_program.tensor_args(x.KERNEL, t) for x, t in parts]
    key = (SOURCES[source], n, *k.constants.values(), *s.constants.values(), *(w for compile_time, _ in args for w in compile_time))
    return planned(build, key, [addresses for _, addresses in args], mesh)


def ln(x, w_rep, b_rep, eps: float, *, n: int, shard=None):
    """As ln.run: (out, shard tensor or None)."""
    mesh = x.device()
    rows, D = (int(v) for v in tuple(x.shape)[-2:])
    out = fp.allocate([1, 1, rows, D], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    sht = None if shard is None else fp.allocate([1, 1, rows, D], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, shard)
    d = program("ln", "ln", dict(x=x, w=w_rep, b=b_rep, out=out, shard=sht), dict(K=D // 32 // n, ROWS=rows, SHARD=int(sht is not None)),
                n=n, count=2, rows=rows, numbers=D, eps=eps, norm=1, mesh=mesh)
    outs = [out] + ([sht] if sht is not None else [])
    fp.run_program([x, w_rep, b_rep, *outs], d)
    for t in outs:
        t.update_tensor_topology(x.tensor_topology())
    return out, sht
