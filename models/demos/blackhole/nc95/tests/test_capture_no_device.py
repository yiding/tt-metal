import pytest
import ttnn

from models.demos.blackhole.nc95.tools.capture import capture


@pytest.fixture
def calls(monkeypatch):
    calls = []
    monkeypatch.setattr(ttnn, "begin_trace_capture", lambda mesh, cq_id=0: calls.append("begin") or 7)
    monkeypatch.setattr(ttnn, "end_trace_capture", lambda mesh, tid, cq_id=0: calls.append(("end", tid)))
    monkeypatch.setattr(ttnn, "release_trace", lambda mesh, tid: calls.append(("release", tid)))
    return calls


def test_a_capture_ends_and_stays(calls):
    with capture("mesh") as tid:
        calls.append("body")
    assert tid == 7 and calls == ["begin", "body", ("end", 7)]


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
@pytest.mark.parametrize("end_fails", [False, True])
def test_a_failing_body_ends_the_capture_too(calls, monkeypatch, error, end_fails):
    if end_fails:
        monkeypatch.setattr(ttnn, "end_trace_capture", lambda *a, **k: calls.append(("end", 7)) or 1 / 0)
    with pytest.raises(error, match="the body"):
        with capture("mesh"):
            raise error("the body")
    assert calls == ["begin", ("end", 7), ("release", 7)]
