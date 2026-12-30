# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Results that were written down once, for checks of numbers that have no other exact reference.

The first kernels, in C++, and those in Rust gave the same bits; tools/recorded/NAME.json has a hash of each case's inputs and one of its
results, from the last revision that had both (2a040200). experts_idx.json, moe_route.json and the moe_grouped files are newer: halves of the
experts on each card, from 6453e9fc, whose kernels had passed float64, the accuracy test of the model and, for each row of moe_grouped's product, the bits of whole experts. The cases that end in "bf8" (weights in bf8) are
the first bf8 kernels' of 30 Dec 2026, judged by float64 and the model's KL. A check calls `same(key, inputs, results)` for each case, which is true if the
bits are still these. Other inputs, for example by another torch, and a case that nobody wrote down are errors, not differences: the
check then says nothing about the kernel. A kernel that is meant to give other bits needs a judge of its own (float64), and then new
records: --record in the checks writes them. --unrecorded is for forms that aren't in the file: the check then judges only by its reference.
"""

from __future__ import annotations

import hashlib
import json
import os

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recorded")


def digest(tensors) -> str:
    """of the bits, types and shapes of these torch tensors (or numpy arrays)"""
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous() if hasattr(t, "detach") else t
        h.update(f"{str(t.dtype).split('.')[-1]}{list(t.shape)}".encode())
        if hasattr(t, "detach"):
            import torch

            t = t.reshape(-1).view(torch.uint8).numpy() if t.numel() else t.numpy()
        h.update(t.tobytes())
    return h.hexdigest()[:20]


def arguments(ap) -> None:
    ap.add_argument("--record", action="store_true", help="write the results down instead of comparing them")
    ap.add_argument("--unrecorded", action="store_true", help="also cases that aren't recorded, judged by the reference alone")


class Records:
    def __init__(self, name: str, record: bool = False, unrecorded: bool = False):
        self.path, self.record, self.unrecorded, self.missing = os.path.join(FOLDER, f"{name}.json"), record, unrecorded, 0
        self.cases = json.load(open(self.path)) if os.path.exists(self.path) else {}
        if not self.cases and not record and not unrecorded:
            raise FileNotFoundError(f"{self.path}: nothing was recorded")

    def same(self, key: str, inputs, results) -> bool:
        new = [digest(inputs), digest(results)]
        if self.record:
            if self.cases.get(key, new) != new:
                print(f"recorded {key}: {self.cases[key]} becomes {new}", flush=True)
            self.cases[key] = new
            return True
        if key not in self.cases and self.unrecorded:
            self.missing += 1
            return True
        if key not in self.cases:
            raise KeyError(f"{key} isn't in {self.path}")
        if self.cases[key][0] != new[0]:
            raise ValueError(f"{key}: not the inputs that {self.path} was recorded with")
        return self.cases[key][1] == new[1]

    def close(self) -> None:
        if self.missing:
            print(f"{self.missing} cases aren't recorded in {self.path}", flush=True)
        if self.record:
            os.makedirs(FOLDER, exist_ok=True)
            with open(self.path, "w") as f:
                f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(self.cases.items())) + "\n}\n")  # a line for each case
