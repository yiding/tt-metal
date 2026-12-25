"""N38 job tools: the open's time split and the trace region per decoder key (logged, never gated).

``install()`` wraps the S5 Streamer's open parts with timers before the model opens; ``open_split(t_open_s)`` then
splits the NC95Device open into ``images_s`` (the streamed layers' host images read), ``prepin_s`` (each streamed
layer uploaded once: pins its host tensors) and ``rest_s`` (weights, the cache path, everything else).
``trace_log(d, mesh)``: a decoder's trace region in use after each capture (MB per card, the region's running total)
with each key's own share, the capture times (the "warm": eager compile run + capture per key) and the DRAM view
(largest free block) after the captures. Every capture is also bracketed (``captures``): DRAM allocated before / after
(a mesh opened with trace_region_size 0, as n38_tf_rows', puts trace buffers in ordinary DRAM, top-down: the
allocated delta is the trace plus the capture's few KB of outputs), the TRACE region after, the segment count."""

from __future__ import annotations

import functools
import time

_T: dict = {}


def install() -> None:
    from models.demos.blackhole.nc95.tt import stream as ST

    if getattr(ST.Streamer, "_n38_timed", False):
        return
    init, prepin = ST.Streamer.__init__, ST.Streamer.prepin

    @functools.wraps(init)
    def timed_init(self, *a, **kw):
        t0 = time.perf_counter()
        try:
            return init(self, *a, **kw)
        finally:
            _T["stream_init_s"] = _T.get("stream_init_s", 0.0) + time.perf_counter() - t0

    @functools.wraps(prepin)
    def timed_prepin(self, *a, **kw):
        t0 = time.perf_counter()
        try:
            return prepin(self, *a, **kw)
        finally:
            _T["prepin_s"] = _T.get("prepin_s", 0.0) + time.perf_counter() - t0

    ST.Streamer.__init__, ST.Streamer.prepin = timed_init, timed_prepin
    ST.Streamer._n38_timed = True

    from models.demos.blackhole.nc95.tt import runtime as RT
    from models.demos.blackhole.nc95.tt import segments as SG

    capture = SG.Tracer.capture

    @functools.wraps(capture)
    def bracketed(self, fn, label="step", on_begin=None):
        a0 = RT.dram_view(self.mesh_device)["allocated_gb"]
        t0 = time.perf_counter()
        h, out = capture(self, fn, label, on_begin=on_begin)
        dv = RT.dram_view(self.mesh_device)
        _T.setdefault("captures", []).append(
            {"label": str(label), "s": round(time.perf_counter() - t0, 3), "segments": self.segments(h),
             "dram_delta_mb": round((dv["allocated_gb"] - a0) * 1e3, 3),
             "trace_region_mb": round(RT.trace_mb(self.mesh_device), 3), "largest_free_gb": round(dv["largest_free_gb"], 4)})
        return h, out

    SG.Tracer.capture = bracketed


def open_split(t_open_s: float) -> dict:
    init, pin = _T.get("stream_init_s", 0.0), _T.get("prepin_s", 0.0)
    return {"open_s": round(t_open_s, 2), "images_s": round(init - pin, 2), "prepin_s": round(pin, 2),
            "rest_s": round(t_open_s - init, 2), "streamed": "stream_init_s" in _T}


def trace_log(d, mesh) -> dict:
    from models.demos.blackhole.nc95.tt import runtime as RT

    keys = list(d.trace_mb)
    tot = [d.trace_mb[k] for k in keys]
    own = [round(t - (tot[i - 1] if i else 0.0), 3) for i, t in enumerate(tot)]
    return {"keys": [str(k) for k in keys], "region_mb": [round(t, 3) for t in tot], "own_mb": own,
            "capture_s": [round(d.capture_s.get(k, 0.0), 2) for k in keys], "dram": RT.dram_view(mesh),
            "captures": list(_T.get("captures", []))}
