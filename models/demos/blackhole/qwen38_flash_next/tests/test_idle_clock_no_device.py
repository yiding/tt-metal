"""PW2: the idle AI clock controller (tools/device_idle_clock.py) and its adapter hooks, with the driver faked.

Covers the state machine (idle only after N s with no step, never during one; a step after an idle wakes the cards
before its body), the lock (a step arriving while the idle message is in flight waits for it, then wakes), shutdown
(the thread joined, the cards parked at long idle, the handles closed), a failed wake (the step body never runs), the switch,
and the adapter: every entry point of every serving class marked, the controller armed only after the decode warm-up
on a real mesh, stopped before the shutdown release.
"""

from __future__ import annotations

import threading
import time

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import device_idle_clock as idle_clock
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as vllm_batch
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as vllm_mtp
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as vllm_mtp_batch


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeCards:
    """Records the messages in order (shared with the step bodies through ``log``)."""

    def __init__(self, log: list[str] | None = None) -> None:
        self.log = [] if log is None else log
        self.closed = False
        self.fail_busy = False
        self.idle_gate: threading.Event | None = None  # set: idle() blocks until it is released
        self.idle_entered = threading.Event()

    def busy(self) -> None:
        if self.fail_busy:
            raise idle_clock.IdleClockError("no reply")
        self.log.append("busy")

    def idle(self) -> None:
        self.idle_entered.set()
        if self.idle_gate is not None:
            assert self.idle_gate.wait(5.0)
        self.log.append("idle")

    def close(self) -> None:
        self.closed = True


def controller(log: list[str] | None = None, after: float = 2.0):
    clock = FakeClock()
    cards = FakeCards(log)
    return idle_clock.IdleClockController(cards, after, clock=clock, poll_s=0.01), cards, clock


def test_idles_only_after_the_quiet_time_no_device() -> None:
    ctl, cards, clock = controller()
    assert not ctl.poll_once()
    clock.now += 1.9
    assert not ctl.poll_once()
    clock.now += 0.2
    assert ctl.poll_once()
    assert ctl.idled and cards.log == ["idle"]
    assert not ctl.poll_once()  # already idled: nothing sent twice
    assert ctl.summary()["idles"] == 1 and cards.log == ["idle"]


def test_step_after_idle_wakes_before_its_body_no_device() -> None:
    log: list[str] = []
    ctl, cards, clock = controller(log)
    clock.now += 5
    assert ctl.poll_once()
    with ctl.step():
        log.append("body")
    assert log == ["idle", "busy", "body"]
    with ctl.step():  # awake: no message
        log.append("body")
    assert log == ["idle", "busy", "body", "body"]
    summary = ctl.summary()
    assert (summary["idles"], summary["wakes"], summary["marks"]) == (1, 1, 2)
    # the quiet time restarts at the step's end
    clock.now += 1.0
    assert not ctl.poll_once()


def test_never_idles_inside_a_step_no_device() -> None:
    log: list[str] = []
    ctl, cards, clock = controller(log)
    with ctl.step():
        clock.now += 100  # a long prefill
        assert not ctl.poll_once()
        with ctl.step():  # nested entry points
            clock.now += 100
        assert not ctl.poll_once()
    assert log == []
    clock.now += 1.0
    assert not ctl.poll_once()
    clock.now += 1.5
    assert ctl.poll_once()


def test_step_arriving_mid_idle_waits_then_wakes_no_device() -> None:
    log: list[str] = []
    ctl, cards, clock = controller(log)
    cards.idle_gate = threading.Event()
    clock.now += 5
    idler = threading.Thread(target=ctl.poll_once)
    idler.start()
    assert cards.idle_entered.wait(5.0)  # the idle message is in flight, the lock held

    stepped = threading.Event()

    def step() -> None:
        with ctl.step():
            log.append("body")
        stepped.set()

    stepper = threading.Thread(target=step)
    stepper.start()
    time.sleep(0.05)
    assert not stepped.is_set() and log == []  # blocked on the lock
    cards.idle_gate.set()
    idler.join(5.0)
    stepper.join(5.0)
    assert log == ["idle", "busy", "body"]
    assert ctl.summary()["lock_wait_ms_max"] >= 40.0


def test_daemon_thread_idles_and_stop_keeps_the_cards_idle_no_device() -> None:
    log: list[str] = []
    ctl, cards, clock = controller(log, after=0.05)
    ctl.clock = time.monotonic
    ctl.start()
    deadline = time.monotonic() + 5.0
    while not ctl.idled and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctl.idled and log == ["idle"]
    thread = ctl.thread
    ctl.stop()
    assert not thread.is_alive()
    assert log == ["idle"] and ctl.idled and cards.closed  # already idled: nothing sent
    ctl.stop()  # idempotent
    with ctl.step():  # after stop: no message, no thread
        log.append("body")
    assert log == ["idle", "body"]
    assert not ctl.poll_once()


def test_stop_while_awake_parks_the_cards_no_device() -> None:
    log: list[str] = []
    ctl, cards, clock = controller(log)
    ctl.start()
    ctl.stop()  # a force-kill after the teardown starts leaves them there (vLLM's shutdown), not at the busy clock
    assert log == ["idle"] and cards.closed and ctl.summary()["idles"] == 1


def test_failed_wake_keeps_the_body_from_running_no_device() -> None:
    log: list[str] = []
    ctl, cards, clock = controller(log)
    clock.now += 5
    assert ctl.poll_once()
    cards.fail_busy = True
    with pytest.raises(idle_clock.IdleClockError):
        with ctl.step():
            log.append("body")
    assert log == ["idle"] and ctl.idled and ctl.depth == 0
    cards.fail_busy = False
    with ctl.step():
        log.append("body")
    assert log == ["idle", "busy", "body"]


def test_failed_idle_counts_as_idled_no_device() -> None:
    log: list[str] = []
    ctl, cards, clock = controller(log)

    def broken() -> None:
        raise idle_clock.IdleClockError("timeout")

    cards.idle = broken
    clock.now += 5
    assert not ctl.poll_once()
    assert ctl.idled and ctl.summary()["errors"] == 1
    with ctl.step():  # the next step wakes every card all the same
        log.append("body")
    assert log == ["busy", "body"]


def test_switch_no_device() -> None:
    assert idle_clock.idle_after_from_env({}) == 30.0
    assert idle_clock.idle_after_from_env({"QWEN38_IDLE_CLOCK_S": "2"}) == 2.0
    assert idle_clock.idle_after_from_env({"QWEN38_IDLE_CLOCK_S": "0"}) == 0.0
    for bad in ("x", "-1"):
        with pytest.raises(idle_clock.IdleClockError):
            idle_clock.idle_after_from_env({"QWEN38_IDLE_CLOCK_S": bad})
    assert idle_clock.controller_from_env({"QWEN38_IDLE_CLOCK_S": "0"}, cards_factory=FakeCards) is None
    made = idle_clock.controller_from_env({}, cards_factory=FakeCards)
    assert made.idle_after_s == 30.0 and made.thread is None
    with pytest.raises(idle_clock.IdleClockError):
        idle_clock.IdleClockController(FakeCards(), 0)


def test_kmd_cards_send_only_clock_messages_no_device() -> None:
    cards = object.__new__(idle_clock.KmdClockCards)
    cards.timeout_s = 0.1
    for message in (0x33, 0x21, 0x35):  # forced clock, power setting, anything else: refused before any ioctl
        with pytest.raises(idle_clock.IdleClockError):
            cards._send(-1, message)
    # PW3 added the two exact GDDR PHY words (test_idle_gddr_no_device checks their bits)
    assert set(idle_clock._ALLOWED_MESSAGES) == {0x52, 0x54, 0x221, 0x20221}


# -- the adapter hooks -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [
        vllm_adapter.Qwen38ForCausalLM,
        vllm_mtp.Qwen38MTPForCausalLM,
        vllm_batch.Qwen38BatchForCausalLM,
        vllm_mtp_batch.Qwen38MTPBatchForCausalLM,
    ],
)
def test_every_serving_entry_point_is_marked_no_device(cls) -> None:
    for name in vllm_adapter.IDLE_CLOCK_ENTRY_POINTS:
        method = getattr(cls, name, None)
        if method is None:
            continue
        assert getattr(method, "_idle_clock_marked", False), f"{cls.__name__}.{name}"
    assert getattr(cls.release_persistent_capture, "_idle_clock_marked", False)
    assert "decode_forward" in dir(cls) and "prefill_forward" in dir(cls)


class ScriptedAdapter(vllm_adapter.Qwen38ForCausalLM):
    """The hooks alone: entry points that log, one calling its base through super() (as the serving classes do)."""

    def __init__(self, log: list[str]) -> None:  # no chain: only the hook state
        self.log = log
        self.idle_clock = None
        self.idle_clock_armable = True
        self.closed = False
        self._idle_clock_depth = 0

    def warmup_model_decode(self, **kwargs) -> None:
        self.log.append(f"warmup armed={self.idle_clock is not None}")

    def prefill_forward(self, **kwargs) -> str:
        self.log.append("prefill")
        return "out"

    def decode_forward(self, **kwargs) -> str:
        self.log.append(f"decode depth={self.idle_clock.depth if self.idle_clock else None}")
        return self.prefill_forward()

    def release_request(self, slot: int) -> None:
        self.log.append("release")

    def release_persistent_capture(self) -> None:
        self.log.append(f"shutdown armed={self.idle_clock is not None}")


def scripted(monkeypatch, armable: bool = True):
    log: list[str] = []
    made: list[idle_clock.IdleClockController] = []

    def from_env(**kwargs):  # PW3: the adapter also passes the stage 2 fence and tripwire factory
        ctl = idle_clock.IdleClockController(FakeCards(log), 2.0, clock=FakeClock(), poll_s=60.0)
        made.append(ctl)
        return ctl

    monkeypatch.setattr(idle_clock, "controller_from_env", from_env)
    monkeypatch.setattr(vllm_adapter.atexit, "register", lambda fn: fn)
    adapter = ScriptedAdapter(log)
    adapter.idle_clock_armable = armable
    return adapter, log, made


def test_adapter_arms_after_warmup_and_wakes_before_steps_no_device(monkeypatch) -> None:
    adapter, log, made = scripted(monkeypatch)
    assert adapter.prefill_forward() == "out"  # before the warm-up: no controller
    adapter.warmup_model_decode(enable_trace=False)
    assert log == ["prefill", "warmup armed=False"] and len(made) == 1
    ctl = adapter.idle_clock
    assert ctl.thread is not None
    adapter.warmup_model_decode(enable_trace=True)  # the second warm-up phase is a marked step; no second controller
    assert len(made) == 1 and ctl.marks == 1
    ctl.clock.now += 5
    assert ctl.poll_once()
    assert adapter.decode_forward() == "out"
    assert log[-4:] == ["idle", "busy", "decode depth=1", "prefill"]  # one wake for the nested call
    assert ctl.depth == 0 and ctl.wakes == 1
    adapter.release_request(0)
    ctl.clock.now += 5
    assert ctl.poll_once()
    adapter.release_persistent_capture()
    assert log[-2:] == ["idle", "shutdown armed=False"]  # stopped (parked, no wake) before the release body
    assert adapter.idle_clock is None and not ctl.thread.is_alive() and ctl.cards.closed


def test_adapter_never_arms_off_device_no_device(monkeypatch) -> None:
    adapter, log, made = scripted(monkeypatch, armable=False)
    adapter.warmup_model_decode()
    adapter.decode_forward()
    assert made == [] and adapter.idle_clock is None


def test_armable_only_on_a_real_mesh_outside_the_simulator_no_device(monkeypatch) -> None:
    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    assert not vllm_adapter.idle_clock_armable("mesh")

    class FakeMesh:
        pass

    FakeMesh.__module__ = "ttnn._ttnn.multi_device"
    assert vllm_adapter.idle_clock_armable(FakeMesh())
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/data/config/libttsim_bh.so")
    assert not vllm_adapter.idle_clock_armable(FakeMesh())


def test_host_swap_calls_are_marked_no_device(monkeypatch) -> None:
    adapter, log, made = scripted(monkeypatch)

    class FakeSwap:
        def pump(self, *, reused=(), needed=(), idle=False) -> int:
            log.append(f"pump idle={idle}")
            return 1

        def describe(self) -> dict:
            return {}

    class Holder:
        swap = None

    adapter.sequence = Holder()
    swap = FakeSwap()
    adapter.attach_kv_swap(swap)
    assert swap.pump(idle=True) == 1  # before arming: a plain call
    adapter.warmup_model_decode()
    ctl = adapter.idle_clock
    ctl.clock.now += 5
    assert ctl.poll_once()
    assert swap.pump(idle=True) == 1  # the connector's idle pump wakes the cards first
    assert log[-3:] == ["idle", "busy", "pump idle=True"] and ctl.wakes == 1
    assert not getattr(swap.describe, "__wrapped__", None)  # host-only calls stay unwrapped
    adapter.release_persistent_capture()
