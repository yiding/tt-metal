"""`with capture(mesh) as tid:` records a trace. When the body fails, the capture is ended too: otherwise ttnn never lets the process exit, and it keeps the cards."""
from contextlib import contextmanager


@contextmanager
def capture(mesh, cq_id=0):
    import ttnn

    tid = ttnn.begin_trace_capture(mesh, cq_id=cq_id)
    try:
        yield tid
    except BaseException:
        for step in (lambda: ttnn.end_trace_capture(mesh, tid, cq_id=cq_id), lambda: ttnn.release_trace(mesh, tid)):
            try:
                step()
            except Exception:  # noqa: BLE001 -- the body's failure is the one to report
                pass
        raise
    ttnn.end_trace_capture(mesh, tid, cq_id=cq_id)
