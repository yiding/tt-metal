# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D42: the early next pass. A decode pass's first launch (the verify, or the split verify's head) enqueued up to its
first host-routed cut, the cut left outstanding, and resumed later; and the switch that enables the early next pass.

Lab note: ``2026-12-04 - q38fn d42 early next pass``. The serve's engine step returns to vLLM between two passes and
the cards sit idle while the plugin's Python runs (~1.6 ms per step at seqs 1). With the early next pass the pass
driver enqueues pass N+1's commit, PLE rows, control row and the head up to its first cut right after pass N's
readback, before it returns, so that Python runs under the head's first layers. The device runs the same programs in
the same order: :func:`launch_prefix` does what :meth:`segments.Qwen38SegmentReplayer.run` does up to the first
host-routed cut (the pass hooks, i.e. the expert cache's boundary, then the segments; for an overlapped cut also the
shared expert's segment), :func:`resume_prefix` what it does from that cut on (service it, run the rest).

Only the replayer's public pieces are used (``pass_hooks``, ``service_host_routed``, ``run(trace, start)``,
``flush_deferred``), plus its ``_enqueue`` (the timed enqueue the replay loop itself uses), ``_trace_cut_start`` (the
cut trace's record) and ``_depth`` (the resume services its cut as inside a replay, so D43's deferred cut bookkeeping
lands where :meth:`run` puts it: after the next segment's enqueue).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn import segments as segments_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

EARLY_NEXT_PASS_ENV = "QWEN38_EARLY_NEXT_PASS"
EARLY_NEXT_PASS_TP = (2,)  # default on where it was gated (TP2); "1" turns it on at any width, "0" off


def tp_default_flag_from_env(name: str, environ: Any = os.environ, *, tp: int | None = None) -> bool:
    """A switch in ``QWEN38_EARLY_NEXT_PASS``'s style: unset = on at TP2 only; ``1`` on, ``0`` off."""

    value = environ.get(name, "").strip().lower()
    if value in ("", "default"):
        return (TP_SIZE if tp is None else tp) in EARLY_NEXT_PASS_TP
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be 0 or 1, got {value!r}")


def early_next_pass_from_env(environ: Any = os.environ, *, tp: int | None = None) -> bool:
    """``QWEN38_EARLY_NEXT_PASS``: unset = on at TP2 only; ``1`` on, ``0`` off."""

    return tp_default_flag_from_env(EARLY_NEXT_PASS_ENV, environ, tp=tp)


# SL1 F2 (``2026-12-11 - lanes switch traces and single-lane early pass``): the lanes adapter's early next pass when a
# single lane is live (its own B=1 pass, through the lane driver), beside the batch pass's. Needs
# QWEN38_EARLY_NEXT_PASS.
LANE_EARLY_NEXT_PASS_ENV = "QWEN38_LANE_EARLY_NEXT_PASS"


def lane_early_next_pass_from_env(environ: Any = os.environ, *, tp: int | None = None) -> bool:
    """``QWEN38_LANE_EARLY_NEXT_PASS``: unset = on at TP2 only; ``1`` on, ``0`` off."""

    return tp_default_flag_from_env(LANE_EARLY_NEXT_PASS_ENV, environ, tp=tp)


@dataclass
class Qwen38PendingCut:
    """A launch stopped at its first host-routed cut: ``next_index`` is the segment after it (after the shared
    expert's segment for an overlapped cut); ``event`` the read queue's fence (an overlapped cut on a second queue)."""

    replay: Any
    cut: Any
    next_index: int
    overlapped: bool
    event: Any = None


# A launch with no outstanding cut (a whole trace enqueued: an unsegmented trace, or one without host-routed cuts).
LAUNCHED = "launched"


def launch_prefix(trace_id: Any, enqueue: Callable[[Any], Any]) -> Qwen38PendingCut | str:
    """Enqueue ``trace_id`` up to its first host-routed cut and return the pending cut; a trace that is not a
    segmented replay (or has no host-routed cut) is enqueued whole by ``enqueue`` (:data:`LAUNCHED`)."""

    if not isinstance(trace_id, segments_module.Qwen38SegmentedReplay):
        enqueue(trace_id)
        return LAUNCHED
    replayer, trace = trace_id.replayer, trace_id.trace
    if trace.released:
        raise segments_module.Qwen38SegmentError(f"segmented trace {trace.label!r} was released")
    if trace.cq_id != replayer.cq_id:
        raise segments_module.Qwen38SegmentError(
            f"segmented trace {trace.label!r} was captured on cq {trace.cq_id}, not {replayer.cq_id}"
        )
    if not trace.host_routed_cuts:
        enqueue(trace_id)
        return LAUNCHED
    if replayer._depth != 0:
        raise segments_module.Qwen38SegmentError("an early launch while another replay is running on the replayer")
    for hook in replayer.pass_hooks:  # as run(trace) from segment 0: the expert cache's pass boundary
        hook(trace)
    # counters.runs: counted once, by the resume's run(trace, next_index) (or here for a launch that ends here)
    segments = len(trace.trace_ids)
    index = 0
    while True:
        replayer._enqueue(trace.trace_ids[index])
        if replayer._deferred:  # as run(): earlier bookkeeping under the segment just enqueued (none is left normally)
            replayer.flush_deferred()
        if index == segments - 1:
            replayer.counters.runs += 1
            return LAUNCHED
        cut = trace.cuts[index]
        index += 1
        if cut.kind == segments_module.PAUSE:
            raise segments_module.Qwen38SegmentError(f"segmented trace {trace.label!r} has a pause: not a pass launch")
        if cut.kind != segments_module.HOST_ROUTED:
            raise segments_module.Qwen38SegmentError(
                f"segmented trace {trace.label!r}: {cut.label!r} ({cut.kind}) without its read"
            )
        if replayer.cut_trace is not None:
            replayer._trace_cut_start(cut)
        resume = trace.cuts[index] if index < len(trace.cuts) else None
        if resume is None or resume.kind != segments_module.RESUME:
            return Qwen38PendingCut(trace_id, cut, index, overlapped=False)
        # overlapped: the shared expert's segment goes in now; the read waits only for the segment before the cut
        event = (
            None
            if replayer.read_cq_id == replayer.cq_id
            else ttnn.record_event(replayer.mesh_device, cq_id=replayer.cq_id)
        )
        replayer._enqueue(trace.trace_ids[index])
        index += 1
        if replayer.cut_trace is not None:
            replayer.cut_trace[-1][segments_module.CUT_TRACE_FIELDS.index("shared_enqueued")] = replayer._enqueued_ns
        return Qwen38PendingCut(trace_id, cut, index, overlapped=True, event=event)


def resume_prefix(pending: Qwen38PendingCut | str) -> None:
    """Service the pending cut and replay the rest of its trace (non-blocking past the last segment), as
    :meth:`segments.Qwen38SegmentReplayer.run` does from that cut on."""

    if pending == LAUNCHED:
        return
    replayer, trace = pending.replay.replayer, pending.replay.trace
    if replayer.wake is not None:
        # the CPU workers spin from here (run() wakes them at the cut's enqueue; here the plugin's Python ran between,
        # and spinning workers would only slow it down). Host-side only: the device order is unchanged.
        replayer.wake()
    # serviced as inside run() (depth 1): the cut's deferred bookkeeping (D43, ``defer``) then runs right after the
    # next segment's enqueue, as in run(), not at the end of the service (where a service outside a replay flushes)
    replayer._depth += 1
    try:
        if not pending.overlapped:
            replayer.service_host_routed(pending.cut)
        elif pending.event is None:
            replayer.service_host_routed(pending.cut, read_cq_id=replayer.read_cq_id)
        else:
            ttnn.wait_for_event(replayer.read_cq_id, pending.event)
            replayer.service_host_routed(pending.cut, read_cq_id=replayer.read_cq_id)
    finally:
        replayer._depth -= 1
    if pending.next_index < trace.segments:
        end = replayer.run(trace, pending.next_index)  # flushes the deferred bookkeeping under its first enqueue
        if end != trace.segments:
            raise segments_module.Qwen38SegmentError(f"segmented trace {trace.label!r} stopped at segment {end}")
    else:
        replayer.counters.runs += 1
        replayer.flush_deferred()  # as run() on its return
