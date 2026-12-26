# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run another tool with two proofs for the Rust experts_idx kernels (NC95_XIDX_RUST), in one process:

- every kernel file of ``models/`` that a program names resolves inside this workspace (tt-metal looks in the working
  directory first, then under TT_METAL_HOME, where the same file of another revision may be); anything else stops the run
- how many experts_idx calls took the Rust and the C++ program, and why the last one stayed with C++

Both go to the json file RS_RUN_OUT, written at exit; "ok" is false after an exception or an exit status other than 0.

    RS_RUN_OUT=proof.json python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/x.py args...
"""

import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SEEN: set[str] = set()


def resolve(source: str) -> Path:
    """as tt-metal: an absolute path, else the working directory, else TT_METAL_HOME"""
    places = [Path.cwd(), Path(os.environ.get("TT_METAL_HOME", "/nonexistent"))]
    return next((p / source for p in places if (p / source).is_file()), Path(source)).resolve()


def check(source: str) -> None:
    if source in SEEN or "\n" in source:
        return
    at = resolve(source)
    if "models/" in source and ROOT not in at.parents:
        raise RuntimeError(f"kernel {source} is {at}, not a file of {ROOT}")
    SEEN.add(source)


class Checked:
    """ttnn.KernelDescriptor, with a look at the source of each one that is made"""

    def __init__(self, of):
        self._of = of

    def __call__(self, *args, **kw):
        k = self._of(*args, **kw)
        check(str(k.kernel_source))
        return k

    def __getattr__(self, name):
        return getattr(self._of, name)


def install() -> None:
    import ttnn

    if Path.cwd().resolve() != ROOT:
        raise SystemExit(f"run from {ROOT}, not {Path.cwd()}: kernel files come from the working directory")
    if not isinstance(ttnn.KernelDescriptor, Checked):
        ttnn.KernelDescriptor = Checked(ttnn.KernelDescriptor)


def main() -> int:
    install()
    tool, sys.argv = sys.argv[1], sys.argv[1:]
    status = 1
    try:
        runpy.run_path(tool, run_name="__main__")
        status = 0
    except SystemExit as e:
        status = e.code if isinstance(e.code, int) else int(e.code is not None)
    finally:
        xidx = sys.modules.get("models.demos.blackhole.nc95.tt.fused.experts_idx.rust")
        proof = {"ok": status == 0, "status": status, "tool": tool, "args": sys.argv[1:], "root": str(ROOT),
                 "rust_switch": os.environ.get("NC95_XIDX_RUST", "0"), "ran": xidx and xidx.RAN,
                 "kernels": sorted(s for s in SEEN if "models/" in s)}
        if out := os.environ.get("RS_RUN_OUT"):
            json.dump(proof, open(out, "w"), indent=1)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
