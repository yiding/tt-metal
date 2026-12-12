"""PW3: stage 2 of the idle controller (GDDR PHY down while idled) and the device tripwire, with the driver faked.

Covers the order of the device-facing actions (arm, fence, long idle, PHY down; PHY up, go busy, disarm, then the
step), a step arriving while the idle sequence runs, every failure path (a failed or slow PHY up faults the controller
and no step runs after it; a failed fence or long idle leaves the PHY up), shutdown (PHY up, then the clock parked),
the switch and its refusals, the exact PHY words, and the tripwire against the real ``ttnn`` module: every hooked entry
point raises while armed on a device argument and does not while disarmed.
"""

from __future__ import annotations

import sys
import threading
import time
import types

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import device_idle_clock as idle_clock
from models.demos.blackhole.qwen38_flash_next.tools import device_tripwire as tw
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class PhyCards:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.closed = False
        self.fail: set[str] = set()
        self.gate: dict[str, threading.Event] = {}
        self.entered: dict[str, threading.Event] = {n: threading.Event() for n in ("idle", "phy_down", "phy_up")}

    def _do(self, name: str) -> None:
        if name in self.entered:
            self.entered[name].set()
        if name in self.gate:
            assert self.gate[name].wait(5.0)
        if name in self.fail:
            raise idle_clock.IdleClockError(f"{name}: no reply")
        self.log.append(name)

    def busy(self) -> None:
        self._do("busy")

    def idle(self) -> None:
        self._do("idle")

    def phy_down(self) -> None:
        self._do("phy_down")

    def phy_up(self) -> None:
        self._do("phy_up")

    def close(self) -> None:
        self.closed = True


class FakeWire:
    """The tripwire's controller-facing side (the real one is tested below against ttnn)."""

    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.armed = False
        self.allowed_depth = 0
        self.arm_ok = True
        self.installed = True

    def arm(self, timeout_s: float) -> bool:
        if not self.arm_ok:
            return False
        self.armed = True
        self.log.append("arm")
        return True

    def release_arming_thread(self) -> None:
        self.log.append("release")

    def disarm(self) -> None:
        self.armed = False
        self.log.append("disarm")

    def uninstall(self) -> None:
        self.armed = False
        self.installed = False
        self.log.append("uninstall")

    def allowed(self):
        wire = self

        class Allowed:
            def __enter__(self):
                wire.allowed_depth += 1

            def __exit__(self, *exc):
                wire.allowed_depth -= 1

        return Allowed()

    def summary(self) -> dict:
        return {"tripwire_fired": 0}


def gddr_controller(after: float = 2.0):
    log: list[str] = []
    cards = PhyCards(log)
    wire = FakeWire(log)
    fenced: list[int] = []

    def fence() -> None:
        assert wire.armed and wire.allowed_depth == 1  # armed first, the fence itself allowed
        if "fence" in cards.fail:
            raise RuntimeError("fence failed")
        log.append("fence")
        fenced.append(1)

    clock = FakeClock()
    ctl = idle_clock.IdleClockController(cards, after, clock=clock, poll_s=0.01, fence=fence, tripwire=wire)
    return ctl, cards, wire, clock, log


IDLE_ORDER = ["arm", "fence", "idle", "release", "phy_down"]
WAKE_ORDER = ["phy_up", "busy", "disarm"]


def test_idle_order_fence_then_clock_then_phy_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    clock.now += 1.9
    assert not ctl.poll_once() and log == []
    clock.now += 0.2
    assert ctl.poll_once()
    assert log == IDLE_ORDER and ctl.phy_down and wire.armed
    assert not ctl.poll_once() and log == IDLE_ORDER  # nothing twice
    summary = ctl.summary()
    assert (summary["gddr"], summary["phy_downs"], summary["phy_ups"], summary["faulted"]) == (True, 1, 0, None)


def test_wake_order_phy_then_busy_then_work_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    clock.now += 5
    assert ctl.poll_once()
    with ctl.step():
        assert not wire.armed and not ctl.phy_down
        log.append("body")
        with ctl.step():  # nested: no second wake
            log.append("inner")
    assert log == IDLE_ORDER + WAKE_ORDER + ["body", "inner"]
    with ctl.step():  # awake: no message
        log.append("body")
    assert log[-1] == "body" and log.count("phy_up") == 1
    assert (ctl.wakes, ctl.phy_ups) == (1, 1)


def test_never_idles_inside_a_step_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    with ctl.step():
        clock.now += 100
        assert not ctl.poll_once()
    assert log == []


def test_step_arriving_mid_idle_waits_then_wakes_no_device() -> None:
    for stage in ("idle", "phy_down"):  # the step arrives during the long idle, then during the PHY down message
        ctl, cards, wire, clock, log = gddr_controller()
        cards.gate[stage] = threading.Event()
        clock.now += 5
        idler = threading.Thread(target=ctl.poll_once)
        idler.start()
        assert cards.entered[stage].wait(5.0)
        done = threading.Event()

        def step() -> None:
            with ctl.step():
                log.append("body")
            done.set()

        stepper = threading.Thread(target=step)
        stepper.start()
        time.sleep(0.05)
        assert not done.is_set() and "body" not in log  # waits for the idle sequence (the lock)
        cards.gate[stage].set()
        idler.join(5.0)
        stepper.join(5.0)
        assert done.is_set()
        assert log == IDLE_ORDER + WAKE_ORDER + ["body"], stage


def test_failed_phy_up_faults_and_no_step_runs_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    clock.now += 5
    assert ctl.poll_once()
    cards.fail.add("phy_up")
    with pytest.raises(idle_clock.IdleClockError):
        with ctl.step():
            log.append("body")
    assert "body" not in log and ctl.faulted and wire.armed  # device calls stay refused
    cards.fail.clear()
    for _ in range(2):  # no retry: every later step raises before anything is sent
        with pytest.raises(idle_clock.IdleClockError, match="faulted"):
            with ctl.step():
                log.append("body")
    assert "body" not in log and "phy_up" not in log and ctl.depth == 0
    clock.now += 100
    assert not ctl.poll_once()  # a faulted controller sends nothing more
    assert ctl.summary()["faulted"]


def test_failed_busy_after_phy_up_faults_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    clock.now += 5
    assert ctl.poll_once()
    cards.fail.add("busy")
    with pytest.raises(idle_clock.IdleClockError):
        with ctl.step():
            log.append("body")
    assert "body" not in log and ctl.faulted and wire.armed


def test_failed_fence_or_idle_leaves_the_phy_up_no_device() -> None:
    for failing in ("fence", "idle"):
        ctl, cards, wire, clock, log = gddr_controller()
        cards.fail.add(failing)
        clock.now += 5
        assert not ctl.poll_once()
        assert "phy_down" not in log and not ctl.phy_down and not wire.armed and ctl.errors == 1
        cards.fail.clear()
        with ctl.step():  # counted idled: go busy only, no PHY message
            log.append("body")
        assert "phy_up" not in log and log[-2:] == ["disarm", "body"] and not ctl.faulted, failing


def test_failed_phy_down_still_wakes_the_phy_first_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    cards.fail.add("phy_down")
    clock.now += 5
    ctl.poll_once()
    assert ctl.phy_down and wire.armed  # unknown: may be down on a card
    cards.fail.clear()
    with ctl.step():
        log.append("body")
    assert log[-4:] == WAKE_ORDER + ["body"]


def test_arm_timeout_skips_the_idle_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    wire.arm_ok = False
    clock.now += 5
    assert not ctl.poll_once()
    assert log == [] and ctl.arm_skips == 1 and not ctl.idled
    wire.arm_ok = True
    assert ctl.poll_once() and log == IDLE_ORDER


def test_stop_brings_the_phy_up_then_parks_the_clock_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    ctl.start()
    clock.now += 5
    deadline = time.monotonic() + 5
    while not ctl.phy_down and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctl.phy_down
    ctl.stop()
    assert log == IDLE_ORDER + ["phy_up", "uninstall"]  # the clock stays at long idle; PHY up; wire removed
    assert cards.closed and not ctl.phy_down and not wire.installed and not ctl.thread.is_alive()
    with ctl.step():  # after stop: no message
        log.append("body")
    assert log[-1] == "body"


def test_stop_while_awake_parks_the_clock_with_the_phy_up_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    ctl.stop()
    assert log == ["uninstall", "idle"]


def test_failed_phy_up_at_stop_keeps_the_wire_armed_no_device() -> None:
    ctl, cards, wire, clock, log = gddr_controller()
    clock.now += 5
    assert ctl.poll_once()
    cards.fail.add("phy_up")
    ctl.stop()
    assert ctl.faulted and wire.armed and wire.installed and cards.closed
    with pytest.raises(idle_clock.IdleClockError):
        with ctl.step():
            pass


def test_switch_and_refusals_no_device() -> None:
    assert idle_clock.gddr_from_env({})  # PW4: on by default
    assert not idle_clock.gddr_from_env({"QWEN38_IDLE_GDDR": "0"})
    assert idle_clock.gddr_from_env({"QWEN38_IDLE_GDDR": "1"})
    with pytest.raises(idle_clock.IdleClockError):
        idle_clock.gddr_from_env({"QWEN38_IDLE_GDDR": "yes"})
    ok = {"QWEN38_IDLE_GDDR": "1", "TT_METAL_INSPECTOR_RPC": "0"}
    assert idle_clock.gddr_refusal(ok) is None
    assert "INSPECTOR" in idle_clock.gddr_refusal({})
    for name in ("TT_METAL_WATCHER", "TT_METAL_DPRINT_CORES", "TT_METAL_DEVICE_PROFILER"):
        assert name in idle_clock.gddr_refusal({**ok, name: "1"})
    assert idle_clock.gddr_refusal({**ok, "TT_METAL_WATCHER": "0"}) is None
    log: list[str] = []
    made = []

    def factory():
        made.append(FakeWire(log))
        return made[-1]

    def cards():
        return PhyCards(log)

    ctl = idle_clock.controller_from_env(ok, cards, fence=lambda: None, tripwire_factory=factory)
    assert ctl.gddr and ctl.tripwire is made[0]
    for environ, kwargs in (
        ({"QWEN38_IDLE_GDDR": "1"}, {"fence": lambda: None, "tripwire_factory": factory}),  # inspector on
        ({**ok, "TT_METAL_WATCHER": "10"}, {"fence": lambda: None, "tripwire_factory": factory}),
        (ok, {}),  # no fence on this path
    ):
        ctl = idle_clock.controller_from_env(environ, cards, **kwargs)
        assert ctl is not None and not ctl.gddr and ctl.tripwire is None
    assert len(made) == 1  # a refused stage 2 installs no tripwire
    assert idle_clock.controller_from_env({**ok, "QWEN38_IDLE_CLOCK_S": "0"}, cards, fence=lambda: None) is None
    assert not idle_clock.controller_from_env({}, cards).gddr  # the default asks, but no fence on this path: stage 1
    made.clear()
    default = idle_clock.controller_from_env(
        {"TT_METAL_INSPECTOR_RPC": "0"}, cards, fence=lambda: None, tripwire_factory=factory
    )
    assert default.gddr and default.idle_after_s == 30.0 and len(made) == 1  # unset QWEN38_IDLE_GDDR: stage 2 on
    off = idle_clock.controller_from_env(
        {"TT_METAL_INSPECTOR_RPC": "0", "QWEN38_IDLE_GDDR": "0"}, cards, fence=lambda: None, tripwire_factory=factory
    )
    assert not off.gddr and len(made) == 1  # 0: stage 1 only, no tripwire
    with pytest.raises(idle_clock.IdleClockError):
        idle_clock.IdleClockController(PhyCards(log), 2.0, fence=lambda: None)  # a fence without a tripwire


def test_phy_words_cover_the_phy_bit_only_no_device() -> None:
    for word, on in ((idle_clock.GDDR_PHY_DOWN, 0), (idle_clock.GDDR_PHY_UP, 1)):
        assert word & 0xFF == 0x21  # POWER_SETTING
        assert (word >> 8) & 0xFF == 2  # domains 0 (AICLK) and 1 (MRISC PHY) only: never TENSIX (2) or L2CPU (3)
        assert (word >> 16) & 0b01 == 0  # AICLK flag 0, as the driver's own aggregate
        assert (word >> 16) & 0b10 == on << 1
        assert word >> 18 == 0
    assert (idle_clock.GDDR_PHY_DOWN, idle_clock.GDDR_PHY_UP) == (0x221, 0x20221)


def kmd_cards(replies):
    cards = object.__new__(idle_clock.KmdClockCards)
    cards.timeout_s = 0.1
    cards.fds = [3, 4]
    cards.paths = ["/dev/tenstorrent/0", "/dev/tenstorrent/1"]
    sent = []

    def send(fd, message, timeout_s=None):
        sent.append((fd, message, timeout_s))
        delay, status = replies.pop(0)
        time.sleep(delay)
        return status

    cards._send = send
    return cards, sent


def test_kmd_phy_messages_check_status_and_latency_no_device() -> None:
    cards, sent = kmd_cards([(0, 0), (0, 0)])
    cards.phy_up()
    assert sent == [(3, 0x20221, idle_clock.PHY_TIMEOUT_S), (4, 0x20221, idle_clock.PHY_TIMEOUT_S)]
    cards, sent = kmd_cards([(0, 0), (0, 0)])
    cards.phy_down()
    assert [m for _, m, _ in sent] == [0x221, 0x221]
    cards, sent = kmd_cards([(0, 0), (0, 5)])
    with pytest.raises(idle_clock.IdleClockError, match="status 5"):
        cards.phy_up()
    cards, sent = kmd_cards([(idle_clock.PHY_UP_MAX_S + 0.05, 0), (0, 0)])
    with pytest.raises(idle_clock.IdleClockError, match="reply after"):  # a slow reply: the firmware may have dropped it
        cards.phy_up()
    assert len(sent) == 1  # stopped at the first bad card


# -- the tripwire against the real ttnn module --------------------------------------------------------------------------


class Dev:
    """Stands in for a device object (the predicate below), never reaches C++ as one."""


@pytest.fixture
def wire():
    ttnn = pytest.importorskip("ttnn")
    import torch

    marked = ttnn.from_torch(torch.zeros(2, 2))  # a host tensor the predicate calls a device tensor
    wire = tw.DeviceTripwire(lambda value: isinstance(value, Dev) or value is marked)
    wire.install(ttnn)
    try:
        yield wire, ttnn, marked
    finally:
        wire.uninstall()


def test_tripwire_hooks_every_listed_entry_point_no_device(wire) -> None:
    wire, ttnn, _ = wire
    from ttnn import decorators

    names = set(wire.hooked)
    assert {"ttnn.decorators.FastOperation.__call__", "ttnn.decorators.Operation.__call__"} <= names
    for name in tw.NATIVE_DEVICE_CALLS:
        if hasattr(ttnn, name):
            assert getattr(getattr(ttnn, name), "_device_tripwire", None) is not None, name
    for cls_name, methods in (("Tensor", tw.TENSOR_DEVICE_METHODS), ("MeshDevice", tw.MESH_DEVICE_METHODS)):
        for name in methods:
            assert f"ttnn.{cls_name}.{name}" in names, (cls_name, name)
    classes = (decorators.FastOperation, decorators.Operation)
    originals = [cls.__dict__["__call__"] for cls in classes]
    # PW4b: the operation hooks are installed only while armed; the busy path runs the original __call__
    assert all(getattr(original, "_device_tripwire", None) is None for original in originals)
    assert wire.arm(1.0)
    for cls in classes:
        assert getattr(cls.__dict__["__call__"], "_device_tripwire", None) is not None
    wire.disarm()
    assert [cls.__dict__["__call__"] for cls in classes] == originals
    assert len(ttnn.query_registered_operations()) > 400


def test_tripwire_every_operation_raises_while_armed_no_device(wire) -> None:
    wire, ttnn, _ = wire
    operations = ttnn.query_registered_operations()
    assert wire.arm(1.0)
    wire.release_arming_thread()
    for operation in operations:
        with pytest.raises(tw.DeviceTripwireError):
            operation(Dev())
        with pytest.raises(tw.DeviceTripwireError):
            operation(input_tensor=[Dev()])  # keyword, inside a list
    assert wire.fired == 2 * len(operations)
    wire.disarm()
    for operation in operations[:20]:  # disarmed: the call goes through (and fails on the stand-in argument)
        with pytest.raises(Exception) as caught:
            operation(Dev())
        assert not isinstance(caught.value, tw.DeviceTripwireError)
    assert wire.fired == 2 * len(operations)


def test_tripwire_native_calls_and_methods_no_device(wire) -> None:
    wire, ttnn, marked = wire
    natives = [name for name in tw.NATIVE_DEVICE_CALLS if hasattr(ttnn, name)]
    assert wire.arm(1.0)
    wire.release_arming_thread()
    for name in natives:
        with pytest.raises(tw.DeviceTripwireError):
            getattr(ttnn, name)(Dev())
    for name in tw.TENSOR_DEVICE_METHODS:
        with pytest.raises(tw.DeviceTripwireError):
            getattr(marked, name)()
    for name in tw.MESH_DEVICE_METHODS:
        with pytest.raises(tw.DeviceTripwireError):
            getattr(ttnn.MeshDevice, name)(Dev())  # the bound object is the device
    wire.disarm()
    for name in natives:
        if name.startswith("open_"):  # disarmed, these would open the cluster (UMD) before checking the argument
            continue
        with pytest.raises(Exception) as caught:
            getattr(ttnn, name)(Dev())
        assert not isinstance(caught.value, tw.DeviceTripwireError), name
    assert marked.cpu().storage_type() == ttnn.StorageType.HOST  # disarmed: the real method runs
    assert marked.to_torch().shape == (2, 2)


def test_tripwire_host_work_passes_while_armed_no_device(wire) -> None:
    wire, ttnn, marked = wire
    import torch

    assert wire.arm(1.0)
    wire.release_arming_thread()
    host = ttnn.from_torch(torch.ones(2, 2))  # no device argument: host-only work passes
    assert host.to_torch().sum() == 4
    default = tw.DeviceTripwire()
    assert not default.is_device_object(host) and default.is_device_object(Dev()) is False
    with pytest.raises(tw.DeviceTripwireError):
        ttnn.from_torch(torch.ones(2, 2), device=Dev())


def test_tripwire_patches_imported_copies_no_device(wire) -> None:
    wire, ttnn, _ = wire
    original = ttnn.synchronize_device._device_tripwire
    holder = types.ModuleType("models.tripwire_holder_test")
    holder.synchronize_device = original  # a `from ttnn import synchronize_device` made before install
    sys.modules[holder.__name__] = holder
    try:
        fresh = tw.DeviceTripwire(lambda value: isinstance(value, Dev))
        wire.uninstall()
        assert ttnn.synchronize_device is original and holder.synchronize_device is original
        fresh.install(ttnn)
        assert holder.synchronize_device is not original
        assert fresh.arm(1.0)
        fresh.release_arming_thread()
        with pytest.raises(tw.DeviceTripwireError):
            holder.synchronize_device(Dev())
        fresh.uninstall()
        assert holder.synchronize_device is original
    finally:
        del sys.modules[holder.__name__]


def test_tripwire_threads_and_allowance_no_device(wire) -> None:
    wire, ttnn, _ = wire
    assert wire.arm(1.0)
    with pytest.raises(TypeError):  # the arming thread passes (the controller's fence) until released
        ttnn.synchronize_device(Dev())
    errors = []

    def other() -> None:
        try:
            ttnn.synchronize_device(Dev())
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert isinstance(errors[0], tw.DeviceTripwireError)
    wire.release_arming_thread()
    with pytest.raises(tw.DeviceTripwireError):
        ttnn.synchronize_device(Dev())
    with wire.allowed():
        with pytest.raises(TypeError):
            ttnn.synchronize_device(Dev())
    assert wire.summary()["tripwire_fired"] == 2


def test_tripwire_arm_waits_for_a_call_in_flight_no_device() -> None:
    wire = tw.DeviceTripwire(lambda value: isinstance(value, Dev))
    inside = threading.Event()
    release = threading.Event()

    def slow(*args):
        inside.set()
        assert release.wait(5.0)

    hooked = wire._wrap("slow", slow, method=False)
    thread = threading.Thread(target=hooked, args=(Dev(),))
    thread.start()
    assert inside.wait(5.0)
    assert not wire.arm(0.05) and not wire.armed  # still inside: no arm
    started = time.monotonic()
    threading.Timer(0.1, release.set).start()
    assert wire.arm(5.0)  # returns once the call has left
    assert time.monotonic() - started >= 0.09
    thread.join()
    results = []
    runner = threading.Thread(target=lambda: results.append(_call_capture(hooked)))  # a call after the arm
    runner.start()
    runner.join()
    assert isinstance(results[0], tw.DeviceTripwireError)


def test_tripwire_operation_hooks_round_trip_no_device(wire) -> None:
    wire, ttnn, _ = wire
    from ttnn import decorators

    classes = (decorators.FastOperation, decorators.Operation)
    originals = [cls.__dict__["__call__"] for cls in classes]
    native = ttnn.synchronize_device
    assert getattr(native, "_device_tripwire", None) is not None  # the pybind entry points stay installed
    for _ in range(3):
        assert wire.arm(1.0)
        hooks = [cls.__dict__["__call__"] for cls in classes]
        assert all(hook._device_tripwire is original for hook, original in zip(hooks, originals))
        wire.disarm()
        assert all(cls.__dict__["__call__"] is original for cls, original in zip(classes, originals))
        assert ttnn.synchronize_device is native
    assert wire.summary()["tripwire_op_installs"] == 3
    assert wire.arm(1.0)
    wire.uninstall()  # armed: everything back, operations and pybind entry points
    assert all(cls.__dict__["__call__"] is original for cls, original in zip(classes, originals))
    assert getattr(ttnn.synchronize_device, "_device_tripwire", None) is None and not wire.armed


def test_tripwire_operation_held_before_install_hits_the_hook_no_device(wire) -> None:
    wire, ttnn, _ = wire
    add = ttnn.add  # fetched (and its call site warmed) before the hooks exist

    def site(op):
        return op(Dev())

    for _ in range(2000):  # past the specializing interpreter's warm-up: the CALL site is specialized
        with pytest.raises(Exception) as caught:
            site(add)
        assert not isinstance(caught.value, tw.DeviceTripwireError)
    assert wire.arm(1.0)
    wire.release_arming_thread()
    with pytest.raises(tw.DeviceTripwireError):
        site(add)
    with pytest.raises(tw.DeviceTripwireError):
        add(Dev())
    wire.disarm()
    with pytest.raises(Exception) as caught:
        site(add)
    assert not isinstance(caught.value, tw.DeviceTripwireError)


class _FakeOperation:
    inside = threading.Event()
    release = threading.Event()

    def __init__(self, park: bool) -> None:
        self.park = park
        self.python_fully_qualified_name = "fake.op"

    def __call__(self, *args):
        if self.park:
            type(self).inside.set()
            assert type(self).release.wait(5.0)
        return "ran"


def test_tripwire_waits_for_a_thread_inside_an_original_operation_no_device() -> None:
    wire = tw.DeviceTripwire(lambda value: isinstance(value, Dev))
    original = _FakeOperation.__dict__["__call__"]
    wire.add_operation_classes("test", {"_FakeOperation": _FakeOperation})
    _FakeOperation.inside.clear()
    _FakeOperation.release.clear()
    parked = _FakeOperation(park=True)
    results = []
    thread = threading.Thread(target=lambda: results.append(parked(Dev())))  # inside the original, unhooked
    thread.start()
    try:
        assert _FakeOperation.inside.wait(5.0)
        assert not wire.arm(0.05) and not wire.armed  # its frame is on the stack: no arm
        assert _FakeOperation.__dict__["__call__"] is original  # a failed arm removes the hooks again
        held = _FakeOperation(park=False)  # an op object fetched while no hook was installed
        started = time.monotonic()
        threading.Timer(0.1, _FakeOperation.release.set).start()
        assert wire.arm(5.0)  # returns once the parked call has returned
        assert time.monotonic() - started >= 0.09
        thread.join(5.0)
        assert results == ["ran"]
        errors = []
        other = threading.Thread(target=lambda: errors.append(_call_capture(held)))
        other.start()
        other.join()
        assert isinstance(errors[0], tw.DeviceTripwireError)
        wire.disarm()
        assert _FakeOperation.__dict__["__call__"] is original
        assert held(Dev()) == "ran"
    finally:
        _FakeOperation.release.set()
        thread.join(5.0)
        wire.uninstall()
        assert _FakeOperation.__dict__["__call__"] is original


def test_tripwire_count_mode_no_device(monkeypatch) -> None:
    assert not tw.count_from_env({}) and tw.count_from_env({"QWEN38_TRIPWIRE_COUNT": "1"})
    with pytest.raises(ValueError):
        tw.count_from_env({"QWEN38_TRIPWIRE_COUNT": "yes"})
    wire = tw.DeviceTripwire(lambda value: isinstance(value, Dev), count=True)
    original = _FakeOperation.__dict__["__call__"]
    wire.add_operation_classes("test", {"_FakeOperation": _FakeOperation})
    wire.installed = True  # the operation part only (install() would hook the real ttnn)
    wire.install_ops()
    try:
        op = _FakeOperation(park=False)
        native = wire._wrap("native", lambda *a: "n", method=False)
        for _ in range(3):
            op(1)
        native(2)
        assert wire.arm(1.0)
        wire.disarm()
        assert _FakeOperation.__dict__["__call__"] is not original  # count mode: the hooks stay
        assert wire.take_counts() == {"test._FakeOperation.__call__": 3, "fake.op": 3, "native": 1}
        assert wire.take_counts() == {}
    finally:
        wire.uninstall()
    assert _FakeOperation.__dict__["__call__"] is original


def _call_capture(fn):
    try:
        fn(Dev())
    except Exception as error:
        return error
    return None


# -- the adapter --------------------------------------------------------------------------------------------------------


def test_adapter_passes_the_fence_on_a_mesh_no_device(monkeypatch) -> None:
    seen = {}

    def from_env(**kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(idle_clock, "controller_from_env", from_env)
    adapter = object.__new__(vllm_adapter.Qwen38ForCausalLM)
    adapter.__dict__.update(idle_clock=None, idle_clock_armable=True, closed=False, idle_clock_mesh="mesh")
    adapter._arm_idle_clock()
    assert seen["tripwire_factory"] is vllm_adapter.installed_device_tripwire
    synced = []
    fake_ttnn = types.SimpleNamespace(synchronize_device=lambda mesh, *a: synced.append((mesh, a)))
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    seen["fence"]()
    assert synced == [("mesh", ())]  # no queue id: every command queue of the mesh
    seen.clear()
    adapter.__dict__.update(idle_clock_armable=True, idle_clock_mesh=None)
    adapter._arm_idle_clock()
    assert seen["fence"] is None  # no mesh: stage 2 refuses (controller_from_env)


# -- the retention checksum (debug hook) --------------------------------------------------------------------------------


def test_checksum_finds_compares_and_rotates_no_device(tmp_path, monkeypatch) -> None:
    import torch

    from models.demos.blackhole.qwen38_flash_next.tools import device_idle_checksum as ck

    class FakeTensor:
        def __init__(self, n, device=True):
            self.data = torch.arange(n, dtype=torch.int32)
            self.device_storage = device

        def storage_type(self):
            return "StorageType.DEVICE" if self.device_storage else "StorageType.HOST"

        def is_allocated(self):
            return True

        def logical_volume(self):
            return self.data.numel()

        def element_size(self):
            return 4

        def devices(self):
            return [0, 1]

    fake_ttnn = types.SimpleNamespace(
        Tensor=FakeTensor, get_device_tensors=lambda t: [t, t], to_torch=lambda t: t.data.clone()
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    holder_type = type("Holder", (), {"__module__": "models.fake"})
    root = holder_type()
    root.weights = [FakeTensor(1024) for _ in range(3)]
    root.kv_pages = {"layer0": FakeTensor(512)}
    root.expert_cache = holder_type()
    root.expert_cache.slots = (FakeTensor(256),)
    root.host_only = FakeTensor(64, device=False)
    root.foreign = types.SimpleNamespace(hidden=FakeTensor(8))  # not a model object: not walked
    import functools

    partial_held = FakeTensor(128)
    root.hook = functools.partial(print, partial_held)  # held by a partial: walked
    found = ck.find_device_tensors(root, fake_ttnn)
    assert any(tensor is partial_held for _, tensor in found)
    del root.hook
    found = ck.find_device_tensors(root, fake_ttnn)
    assert [path for path, _ in found] == [
        "root.expert_cache.slots[0]",
        "root.kv_pages['layer0']",
        "root.weights[0]",
        "root.weights[1]",
        "root.weights[2]",
    ]
    control = tmp_path / "mode"
    check = ck.IdleChecksum(root, str(control), budget_mb=4096 / 2**20)  # 4 KiB per category
    check.before()  # no control file: nothing
    assert check.pending is None
    control.write_text("full")
    check.before()
    check.after()
    assert (check.checks, check.full_checks, check.tensors, check.mismatches) == (1, 1, 5, 0)
    control.write_text("sample")
    check.before()
    assert {path for path, _, _ in check.pending} == {
        "root.expert_cache.slots[0]", "root.kv_pages['layer0']", "root.weights[0]"
    }
    root.weights[0].data[7] ^= 1  # a bit flip while "asleep"
    check.after()
    assert check.mismatches == 1 and check.mismatch_names == ["root.weights[0]"]
    check.before()  # rotates to the next weight
    assert "root.weights[1]" in {path for path, _, _ in check.pending}
    check.after()
    assert check.mismatches == 1
    check.max_unpacked = 1024  # 4 KiB weights unpack past the cap: skipped and counted
    control.write_text("full")
    check.before()
    assert len(check.pending) == 2 and check.skipped_bytes == 3 * 4096


def test_after_wake_hook_runs_disarmed_before_the_step_no_device() -> None:
    log: list[str] = []
    cards = PhyCards(log)
    wire = FakeWire(log)
    clock = FakeClock()
    calls = []

    def hook() -> None:
        assert not wire.armed
        log.append("hook")
        if calls:
            raise RuntimeError("hook failed")
        calls.append(1)

    ctl = idle_clock.IdleClockController(
        cards, 2.0, clock=clock, poll_s=0.01, fence=lambda: log.append("fence"), tripwire=wire, after_wake=hook
    )
    for _ in range(2):
        clock.now += 5
        assert ctl.poll_once()
        with ctl.step():
            log.append("body")
        assert log[-5:] == WAKE_ORDER + ["hook", "body"]
    assert ctl.errors == 1 and ctl.faulted is None  # a failing debug hook is counted, never blocks the step
