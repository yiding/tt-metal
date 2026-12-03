# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D36 (measurement only): the drafter's head calls recorded beside a shadow head on the same rows.

With ``QWEN38_MTP_DRAFT_LM_HEAD_SHADOW`` set the builder attaches ``model_io.shadow_lm_head`` and this recorder. At
every drafter head call of the single-sequence chain (the verify tail's alignment head over its R rows, each draft
row) the captured bodies also run the shadow head on the same hidden rows, and both heads' sampling candidate rows
(``lm_head.sampling_candidates``: per shard the top 32 logits and their global ids) land in persistent buffers. After
each pass (``Qwen38TTNNMTPChain.complete_pass``) the host reads them, with the verify head's own candidate rows when
the split verify keeps them (the target's p rows), and appends one pickled record per pass to
``QWEN38_MTP_DRAFT_LM_HEAD_SHADOW_OUT`` (``.<pid>`` appended).

The drafts themselves stay the drafter head's: the shadow measures the other head's first-order effect conditioned
on the drafter head's own chain. The batch path (``mtp_batch``) records nothing.
"""

from __future__ import annotations

import os
import pickle
from typing import Any

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    SAMPLING_CANDIDATE_ROW_SHAPE,
    Qwen38TTNNSamplingCandidateConstants,
)

SHADOW_OUT_ENV = "QWEN38_MTP_DRAFT_LM_HEAD_SHADOW_OUT"
ROW_WIDTH = SAMPLING_CANDIDATE_ROW_SHAPE[3]
MAX_ROWS = 8  # verify rows (k + 1) the tail buffers are sized for
MAX_DRAFT_STEPS = 8


class Qwen38TTNNDraftHeadShadow:
    def __init__(self, mesh_device, mesh_contract, main_head, shadow_head) -> None:
        self.mesh_device = mesh_device
        self.main_head = main_head
        self.shadow_head = shadow_head
        self.constants = Qwen38TTNNSamplingCandidateConstants.build(mesh_device, mesh_contract)

        def up(rows):
            return ttnn.from_torch(
                torch.zeros((1, 1, rows, ROW_WIDTH), dtype=torch.float32),
                dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )

        self.tail = {rows: (up(rows), up(rows)) for rows in range(1, MAX_ROWS + 1)}
        self.draft = [(up(1), up(1)) for _ in range(MAX_DRAFT_STEPS)]
        path = os.environ.get(SHADOW_OUT_ENV, "").strip()
        self.path = f"{path}.{os.getpid()}" if path else None
        self.passes = 0

    # -- device side (inside the captured tail and draft)

    def _record(self, hidden_rows, logits, targets) -> None:
        main_target, shadow_target = targets
        self.main_head.sampling_candidates(logits, self.constants, into=main_target)
        shadow_logits = self.shadow_head(hidden_rows)
        self.shadow_head.sampling_candidates(shadow_logits, self.constants, into=shadow_target)
        ttnn.deallocate(shadow_logits.tensor)

    def record_tail(self, hidden_rows, logits, *, rows: int) -> None:
        self._record(hidden_rows, logits, self.tail[rows])

    def record_draft(self, step: int, hidden_row, logits) -> None:
        self._record(hidden_row, logits, self.draft[step])

    # -- host side (after each pass)

    @staticmethod
    def _read(tensor) -> torch.Tensor:
        values = ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])
        return values.reshape(-1, ROW_WIDTH).to(torch.float32).clone()

    def after_pass(self, chain: Any, record: Any) -> None:
        if self.path is None:
            return
        verify = chain.verify
        rows = int(verify.rows)
        steps = int(verify.drafts) - 1
        split = getattr(verify, "split", None)
        p_rows = None
        if split is not None and getattr(split, "candidates_readback", None) is not None:
            p_rows = self._read(split.candidates_readback)[:rows]
        decision = record.decision
        entry = {
            "chain": id(chain),
            "index": record.index,
            "position": record.position,
            "tokens": tuple(record.tokens),
            "accepted": record.accepted,
            "committed": tuple(record.committed),
            "argmaxes": tuple(record.argmaxes[:rows]),
            "next_token": record.next_token,
            "first_draft": record.first_draft,
            "next_tokens": tuple(chain.next_tokens),
            "form": chain.traces.form,
            "draft_policy": None if decision is None else repr(getattr(decision, "draft_policy", None)),
            "tail_main": self._read(self.tail[rows][0]),
            "tail_shadow": self._read(self.tail[rows][1]),
            "draft_main": torch.cat([self._read(self.draft[j][0]) for j in range(steps)]),
            "draft_shadow": torch.cat([self._read(self.draft[j][1]) for j in range(steps)]),
            "p_rows": p_rows,
        }
        with open(self.path, "ab") as handle:
            pickle.dump(entry, handle)
        self.passes += 1


def shadow_of(model) -> Qwen38TTNNDraftHeadShadow | None:
    return getattr(model, "draft_head_shadow", None)


def read_records(path: str) -> list[dict[str, Any]]:
    out = []
    with open(path, "rb") as handle:
        while True:
            try:
                out.append(pickle.load(handle))
            except EOFError:
                return out
