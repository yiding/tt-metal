# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Programs of kernels in safe Rust that are built once and used again: the library's `kept` (ttnn_rust), under a key. How a program holds
the arguments of its kernels is the library's business, so nothing here or in our callers reads or writes them in a descriptor."""

from __future__ import annotations

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


class Programs:
    """The kept programs of a kernel, or of several. limit: so many keys, then all are dropped"""

    def __init__(self, limit: int = 256):
        self.cache, self.limit, self.stats = fp.MeshCache(), limit, {"built": 0, "used_again": 0, "checked": 0}

    def __len__(self):
        return len(self.cache)

    def program(self, rust, mesh, key: tuple, parts, cores, semaphores: dict | None = None):
        """The ProgramDescriptor of this call.

        parts(*cores): the kernels' `part`s with this call's tensors and shared numbers, in a list; without cores, all of them None.
        cores(): for each part [((x, y), the core's arguments)], called only when the program is built.
        key: all that the cores and their arguments follow from, the kernels and their constants. Nothing notices what is missing in it, but
        QWEN38_FUSED_PLANS=check, which compares each call's program with a new one (on: the default; off: always a new one). The
        layouts of the tensors needn't be in it: `renew` refuses another one, and then there is one program for each.

        Don't keep the program after the launch: the library changes it for the next one, or has to copy it."""
        mode, semaphores, desc = fp.plans_mode(), semaphores or {}, None
        new = lambda make, **more: make(parts(*cores()), semaphores, **more)  # noqa: E731
        if mode == "off":
            return new(rust.fused)
        mine = parts()
        # Which tensors aren't there belongs to the key: the library's short way only takes a call with the same ones as the kept program's first
        there = tuple([any(t is not None for t in x) if isinstance(x, (list, tuple)) else x is not None for p in mine for x in p["tensors"].values()])
        same, kept = dict(key=key), self.cache.get(mesh, *key, there)
        if kept is None:
            if len(self.cache) >= self.limit:
                self.cache.clear()
            kept = self.cache.put(mesh, [], *key, there)
        for k in kept:  # nearly always one
            try:
                desc = k.renew(mine, semaphores, same)
                self.stats["used_again"] += 1
                break
            except ValueError:
                pass
        if desc is None:
            kept.append(new(rust.kept, sizes=same))
            desc = kept[-1].program
            self.stats["built"] += 1
        if mode == "check":
            other = new(rust.fused)
            if (other.custom_program_hash, fp.describe(other)) != (desc.custom_program_hash, fp.describe(desc)):
                raise RuntimeError(f"the kept program is not the one that a new build gives: {str(key)[:300]}")
            self.stats["checked"] += 1
        return desc
