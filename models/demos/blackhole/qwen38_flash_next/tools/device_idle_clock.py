"""Idle AI clock for a serving process: the cards' AI clock drops to the firmware's long-idle floor after N seconds
with no model call, and comes back before the next one touches the device.

The firmware (tt-system-firmware 19.x) runs the AI clock at its maximum while the host's "go busy" latch is set and
at its minimum (800 MHz on a p150a) after "go long idle"; nothing on the card detects idleness by itself. UMD sends
"go busy" when it opens the device and "go long idle" only at its close, so a server that sits idle for hours keeps
the clock at the maximum (about 19 W per card more than long idle; [[2026-12-12 - power consumption scoping]]).

The messages go through the kernel driver only (tt-kmd >= 2.12, ``TENSTORRENT_IOCTL_SMC_MSG`` on the driver's own ARC
queue): no UMD, no TLB mappings. Each card node is opened ``O_RDWR | O_APPEND``, which makes the fd non-exclusive and
power-neutral (it adds nothing to the driver's power aggregation and its close changes no power state), so it coexists
with the serving process's own UMD handle. Only the two clock messages are sent: never a forced clock, and never the
Tensix / GDDR PHY / L2CPU power bits.

``IdleClockController`` is the state machine: every model entry point runs inside :meth:`IdleClockController.step`,
which, under one lock, wakes the cards synchronously (waiting for each card's acknowledgement) if they were idled and
counts the call as activity; a daemon thread idles the cards once no call has been inside a step for ``idle_after_s``.
A device enqueue therefore never follows an idle without a wake in between. Work a background thread puts on the
device while idled (expert uploads, PLE, vision) still runs, at the 800 MHz floor.

Switch: ``QWEN38_IDLE_CLOCK_S`` (seconds of no model call before idling; default 30, 0 turns the controller off).
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import logging
import os
import struct
import threading
import time
from typing import Any, Callable, Iterator, Protocol, Sequence

logger = logging.getLogger("vllm.qwen38_flash_next.idle_clock")  # under vLLM's configured "vllm" logger

IDLE_CLOCK_ENV = "QWEN38_IDLE_CLOCK_S"
DEFAULT_IDLE_AFTER_S = 30.0

# tt-kmd 2.12 include/uapi ioctl numbers (_IO(0xFA, n)) and the SMC message struct (argsz, flags, 2 reserved, 8 words)
_IOC_SMC_MSG = (0xFA << 8) | 17
_SMC_POST, _SMC_POLL = 1, 2
_SMC_STRUCT = "<IIII8I"
_SMC_ARGSZ = struct.calcsize(_SMC_STRUCT)
# tt-system-firmware include/tenstorrent/smc_msg.h (v19.17.1)
AICLK_GO_BUSY = 0x52
AICLK_GO_LONG_IDLE = 0x54
_ALLOWED_MESSAGES = (AICLK_GO_BUSY, AICLK_GO_LONG_IDLE)


class IdleClockError(RuntimeError):
    pass


def idle_after_from_env(environ: Any = None) -> float:
    """``QWEN38_IDLE_CLOCK_S`` in seconds (unset: the default; 0: off)."""

    raw = (os.environ if environ is None else environ).get(IDLE_CLOCK_ENV, "").strip()
    if not raw:
        return DEFAULT_IDLE_AFTER_S
    try:
        value = float(raw)
    except ValueError as error:
        raise IdleClockError(f"{IDLE_CLOCK_ENV} must be a number of seconds, got {raw!r}") from error
    if value < 0:
        raise IdleClockError(f"{IDLE_CLOCK_ENV} must be >= 0, got {raw!r}")
    return value


class ClockCards(Protocol):
    def busy(self) -> None: ...

    def idle(self) -> None: ...

    def close(self) -> None: ...


class KmdClockCards:
    """Every ``/dev/tenstorrent/N`` node, opened non-exclusive and power-neutral; sends the two clock messages through
    the driver and waits for each card's reply (status 0) before returning."""

    def __init__(self, paths: Sequence[str] | None = None, timeout_s: float = 2.0) -> None:
        if paths is None:
            paths = sorted(glob.glob("/dev/tenstorrent/[0-9]*"), key=lambda p: int(p.rsplit("/", 1)[1]))
        if not paths:
            raise IdleClockError("no /dev/tenstorrent/N nodes")
        self.paths = list(paths)
        self.timeout_s = timeout_s
        self.fds: list[int] = []
        try:
            for path in self.paths:
                self.fds.append(os.open(path, os.O_RDWR | os.O_APPEND | os.O_CLOEXEC))
        except OSError:
            self.close()
            raise

    def _send(self, fd: int, message: int) -> int:
        if message not in _ALLOWED_MESSAGES:
            raise IdleClockError(f"message {message:#x} is not a clock-only message")
        words = [message] + [0] * 7
        fcntl.ioctl(fd, _IOC_SMC_MSG, bytearray(struct.pack(_SMC_STRUCT, _SMC_ARGSZ, _SMC_POST, 0, 0, *words)), True)
        started = time.monotonic()
        while True:
            reply = bytearray(struct.pack(_SMC_STRUCT, _SMC_ARGSZ, _SMC_POLL, 0, 0, *([0] * 8)))
            try:
                fcntl.ioctl(fd, _IOC_SMC_MSG, reply, True)
            except BlockingIOError:
                if time.monotonic() - started > self.timeout_s:
                    raise IdleClockError(f"no firmware reply to {message:#x} in {self.timeout_s} s") from None
                time.sleep(0.0001)
                continue
            return struct.unpack(_SMC_STRUCT, reply)[4] & 0xFF

    def _all(self, message: int) -> None:
        statuses = [self._send(fd, message) for fd in self.fds]
        if any(statuses):
            raise IdleClockError(f"message {message:#x}: firmware status {statuses} for {self.paths}")

    def busy(self) -> None:
        self._all(AICLK_GO_BUSY)

    def idle(self) -> None:
        self._all(AICLK_GO_LONG_IDLE)

    def close(self) -> None:
        fds, self.fds = self.fds, []
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)


class IdleClockController:
    """The activity lock, the idle thread and the counters (module docstring).

    ``step()`` is reentrant (an entry point that calls another counts once per call, the depth keeps the cards awake
    until the outermost one returns). A wake that fails raises out of the step before any device work: the cards'
    state is then unknown and the step must not run at a clock nobody asked for silently."""

    def __init__(
        self,
        cards: ClockCards,
        idle_after_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        poll_s: float | None = None,
    ) -> None:
        if idle_after_s <= 0:
            raise IdleClockError(f"idle_after_s must be > 0, got {idle_after_s}")
        self.cards = cards
        self.idle_after_s = float(idle_after_s)
        self.clock = clock
        self.poll_s = poll_s if poll_s is not None else min(1.0, self.idle_after_s / 4)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.depth = 0
        self.idled = False
        self.stopped = False
        self.last_activity = clock()
        # counters (cumulative)
        self.idles = 0
        self.wakes = 0
        self.wake_s = 0.0
        self.wake_max_s = 0.0
        self.idle_s = 0.0  # time spent sending the long-idle messages (the lock held)
        self.idle_max_s = 0.0
        self.idled_s = 0.0  # wall time the cards spent idled
        self.idled_since: float | None = None
        self.marks = 0
        self.lock_wait_s = 0.0
        self.lock_wait_max_s = 0.0
        self.mark_s = 0.0  # entry + exit bookkeeping, wakes excluded
        self.errors = 0
        self.logged = (0, 0)

    # -- lifecycle ----------------------------------------------------------------------------------------------------

    def start(self) -> None:
        with self.lock:
            if self.thread is not None or self.stopped:
                return
            self.last_activity = self.clock()
            self.thread = threading.Thread(target=self._run, name="idle-clock", daemon=True)
            self.thread.start()
        logger.info("idle clock: on, long idle after %.1f s with no model call", self.idle_after_s)

    def stop(self) -> None:
        """Stop the thread and park the cards at long idle, then close the driver handles. Idempotent.

        Parked, not woken: vLLM's shutdown force-kills the engine process right after its teardown starts, so UMD's
        close (which sends long idle itself) almost never runs, and a card left at "go busy" stays at the maximum clock
        after the process is gone (~10 W per card, closed). If UMD's close does run, it sees the floor and skips its own
        long idle, RISC reset and unpin; the driver's last close soft-resets and gates the Tensix cores and drops the
        pins anyway. Whatever runs after this (the chain close) runs at the floor clock."""

        if self.stopped:
            return
        self.stop_event.set()
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10.0)
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            if not self.idled:
                try:
                    self.cards.idle()
                    self.idles += 1
                    self.idled = True
                    self.idled_since = self.clock()
                except Exception:
                    self.errors += 1
                    logger.exception("idle clock: the long idle at stop failed")
            with contextlib.suppress(Exception):
                self.cards.close()
        logger.info("idle clock: off; %s", self.summary())

    # -- the step mark ------------------------------------------------------------------------------------------------

    @contextlib.contextmanager
    def step(self) -> Iterator[None]:
        self.enter()
        try:
            yield
        finally:
            self.exit()

    def enter(self) -> None:
        asked = time.perf_counter()
        self.lock.acquire()
        got = time.perf_counter()
        wait = got - asked
        woke = 0.0
        try:
            self.lock_wait_s += wait
            self.lock_wait_max_s = max(self.lock_wait_max_s, wait)
            self.marks += 1
            if self.idled and not self.stopped:
                started = time.perf_counter()
                self._wake_locked()
                woke = time.perf_counter() - started
            self.depth += 1
            self.last_activity = self.clock()
        finally:
            self.lock.release()
            self.mark_s += time.perf_counter() - got - woke

    def exit(self) -> None:
        started = time.perf_counter()
        with self.lock:
            self.depth -= 1
            self.last_activity = self.clock()
        self.mark_s += time.perf_counter() - started

    # -- the idle side ------------------------------------------------------------------------------------------------

    def _wake_locked(self) -> None:
        started = time.perf_counter()
        self.cards.busy()  # raises before the step runs if a card does not acknowledge
        spent = time.perf_counter() - started
        self.idled = False
        self.wakes += 1
        self.wake_s += spent
        self.wake_max_s = max(self.wake_max_s, spent)
        if self.idled_since is not None:
            self.idled_s += self.clock() - self.idled_since
            self.idled_since = None

    def poll_once(self) -> bool:
        """Idle the cards if no step is running and none ran for ``idle_after_s``; True when it idled them."""

        with self.lock:
            if self.stopped or self.idled or self.depth > 0:
                return False
            if self.clock() - self.last_activity < self.idle_after_s:
                return False
            started = time.perf_counter()
            try:
                self.cards.idle()
            except Exception:
                # a card may have taken the message: count the cards as idled so the next step wakes them all
                self.errors += 1
                self.idled = True
                self.idled_since = self.clock()
                logger.exception("idle clock: long idle failed; the next step wakes the cards")
                return False
            spent = time.perf_counter() - started
            self.idle_s += spent
            self.idle_max_s = max(self.idle_max_s, spent)
            if spent > 0.05:  # a step arriving meanwhile waits for it (lock_wait_ms_max)
                logger.warning("idle clock: long idle took %.1f ms", 1e3 * spent)
            self.idled = True
            self.idles += 1
            self.idled_since = self.clock()
            return True

    def _run(self) -> None:
        while not self.stop_event.wait(self.poll_s):
            try:
                self.poll_once()
            except Exception:  # never let the thread die silently mid-serve
                logger.exception("idle clock: poll failed")

    # -- counters -----------------------------------------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        marks = max(self.marks, 1)
        wakes = max(self.wakes, 1)
        idled_s = self.idled_s + (self.clock() - self.idled_since if self.idled_since is not None else 0.0)
        return {
            "idle_after_s": self.idle_after_s,
            "idles": self.idles,
            "wakes": self.wakes,
            "errors": self.errors,
            "wake_ms_mean": round(1e3 * self.wake_s / wakes, 3),
            "wake_ms_max": round(1e3 * self.wake_max_s, 3),
            "idle_send_ms_total": round(1e3 * self.idle_s, 3),
            "idle_send_ms_max": round(1e3 * self.idle_max_s, 3),
            "idled_s_total": round(idled_s, 1),
            "marks": self.marks,
            "mark_us_mean": round(1e6 * self.mark_s / marks, 3),
            "lock_wait_us_mean": round(1e6 * self.lock_wait_s / marks, 3),
            "lock_wait_ms_max": round(1e3 * self.lock_wait_max_s, 3),
        }

    def log_if_changed(self) -> None:
        """One cumulative line when an idle or a wake happened since the last one (called at request release)."""

        current = (self.idles, self.wakes)
        if current != self.logged:
            self.logged = current
            logger.info("idle clock (cumulative): %s", self.summary())


def controller_from_env(
    environ: Any = None, cards_factory: Callable[[], ClockCards] = KmdClockCards
) -> IdleClockController | None:
    """The controller ``QWEN38_IDLE_CLOCK_S`` asks for (None when off), not started."""

    idle_after_s = idle_after_from_env(environ)
    if idle_after_s == 0:
        logger.info("idle clock: off (%s=0)", IDLE_CLOCK_ENV)
        return None
    return IdleClockController(cards_factory(), idle_after_s)
