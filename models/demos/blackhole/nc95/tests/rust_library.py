# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A made-up ttnn_rust for no-device tests of our callers. How a real program has the arguments of its kernels is the library's business (one table,
or in each kernel), so a test asks the library for them: `words` and `own`, never a descriptor."""

import os
import re
import sys
from collections import namedtuple
from types import SimpleNamespace

Built = namedtuple("Built", "source constants tensors cores shared")


def flat(values) -> list:
    return [x for v in values for x in (flat(v) if isinstance(v, (list, tuple)) else [v])]


class Program:
    """as a ttnn.ProgramDescriptor: one object that a kept program changes for its next call"""


class Library:
    def __init__(self):
        self.built, self.kepts = [], []  # what each program was built from, a list if it has several parts; the kept programs
        self.given = []  # (tensors, shared numbers) of each call's first part
        self.classes = {}  # a kernel's Args and enums, in place of dicts
        self.forgets = False  # a `renew` that does nothing, for the check mode
        self.exchanges, self.kept_exchanges = [], 0  # of `cards`: each program's parts by card, its semaphores and `same`; how many are kept
        lib = self

        class Kept:
            def __init__(self, parts, semaphores={}, sizes=None):
                self.program, self.sizes, self.form, self.semaphores = lib._new(parts, semaphores), sizes, lib._form(parts), semaphores
                self.renewed = self.copies = 0
                lib.kepts.append(self)
                self.alone = sys.getrefcount(self.program)

            def renew(self, parts, semaphores={}, sizes=None):
                assert all(p["args"] is None for p in parts) and sizes and sizes == self.sizes, "without arguments only if the same sizes are named"
                if lib._form(parts) != self.form or semaphores != self.semaphores:
                    raise ValueError("another program than the kept one")
                if sys.getrefcount(self.program) != self.alone:
                    self.copies += 1
                    old, self.program = self.program, Program()
                    vars(self.program).update(vars(old))
                if not lib.forgets:
                    self.program.common = lib._common(parts)
                self.renewed += 1
                lib._seen(parts)
                return self.program

        self.kept = Kept

    def kernel(self, source, **constants):
        text = open(source).read() if os.path.isfile(source) else ""
        KERNEL = {}
        for kind in ("args", "shared"):
            found = re.search(r"\n    " + kind + r" \{([^}]*)\}", text)
            KERNEL[kind] = re.findall(r"(\w+):", found[1]) if found else []

        def part(tensors, cores=None, compute=None, defines=(), shared=None, card=None):
            assert not text or set(shared or ()) == set(KERNEL["shared"]), (KERNEL["shared"], shared)
            return dict(source=source, constants=constants, tensors=tensors, args=cores, compute=compute, defines=list(defines), shared=shared, **({} if card is None else dict(card=card)))

        return SimpleNamespace(KERNEL=KERNEL, source=source, constants=constants, part=part,
                               program=lambda tensors, cores, shared=None: self.fused([part(tensors, cores, shared=shared)]),
                               **dict(Args=lambda **kw: kw, Shared=lambda **kw: kw) | self.classes)

    Link = namedtuple("Link", "index")

    def cards(self, mesh):
        """two cards that exchange rows: what both programs are made of. That they fit together the library checks, only with real tensors"""
        def program(build, semaphores={}, same={}):
            self.exchanges.append(([build(card) for card in range(2)], semaphores, same))
            return Program()

        def kept(build, semaphores={}, same={}):
            form = lambda build: [self._form(build(card)) for card in range(2)]  # noqa: E731
            first = form(build)

            def renew(build, same={}):
                if form(build) != first:
                    raise ValueError("another program than the kept one")
                return program(build, semaphores, same)

            self.kept_exchanges += 1
            return SimpleNamespace(program=program(build, semaphores, same), renew=renew)

        return SimpleNamespace(program=program, kept=kept)

    @staticmethod
    def _form(parts):
        """what a kept program can't change; a test gives a tensor another layout by its `format`"""
        layout = lambda ts: next((getattr(t, "format", None) for t in flat([ts]) if t is not None), "absent")  # noqa: E731
        return [(p["source"], p["constants"], p["defines"], {n: layout(t) for n, t in p["tensors"].items()}) for p in parts]

    @staticmethod
    def _common(parts):
        return [[*(0 if t is None else t.buffer_address() for t in flat(p["tensors"].values())), *(int(x) for x in flat((p["shared"] or {}).values()))] for p in parts]

    def _seen(self, parts):
        self.given.append((parts[0]["tensors"], parts[0]["shared"]))

    def _new(self, parts, semaphores):
        self._seen(parts)
        cores = [c for p in parts for c, _ in p["args"]]
        assert len(set(cores)) == len(cores), "a core is there twice"
        made = [Built(p["source"], p["constants"], p["tensors"], p["args"], p["shared"]) for p in parts]
        self.built.append(made if len(made) > 1 else made[0])
        d = Program()
        d.common, d.args, d.semaphores, d.custom_program_hash = self._common(parts), [dict(p["args"]) for p in parts], semaphores, hash(str(self._form(parts)))
        return d

    @property
    def renewed(self):
        return sum(k.renewed for k in self.kepts)

    def fused(self, parts, semaphores={}):
        return self._new(parts, semaphores)

    @staticmethod
    def words(program, part: int = 0) -> list:
        """what a part's cores share: the tensors' addresses, 0 for one that isn't there, then the shared numbers"""
        return list(program.common[part])

    @staticmethod
    def own(program, part: int = 0) -> dict:
        """each core's own arguments, by name"""
        return dict(program.args[part])

    @staticmethod
    def describe(program) -> str:
        """in place of q38fn's `describe`, for the check mode"""
        return str((program.common, program.args, program.semaphores))
