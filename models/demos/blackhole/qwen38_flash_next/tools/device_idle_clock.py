"""Idle AI clock for a serving process: the cards' AI clock drops to the firmware's long-idle floor after N seconds
with no model call, and comes back before the next one touches the device.

The firmware (tt-system-firmware 19.x) runs the AI clock at its maximum while the host's "go busy" latch is set and
at its minimum (800 MHz on a p150a) after "go long idle"; nothing on the card detects idleness by itself. UMD sends
"go busy" when it opens the device and "go long idle" only at its close, so a server that sits idle for hours keeps
the clock at the maximum (about 19 W per card more than long idle; [[2026-12-12 - power consumption scoping]]).

The messages go through the kernel driver only (tt-kmd >= 2.12, ``TENSTORRENT_IOCTL_SMC_MSG`` on the driver's own ARC
queue): no UMD, no TLB mappings. Each card node is opened ``O_RDWR | O_APPEND``, which makes the fd non-exclusive and
power-neutral (it adds nothing to the driver's power aggregation and its close changes no power state), so it coexists
with the serving process's own UMD handle. Only the two clock messages and stage 2's two GDDR PHY words are sent:
never a forced clock, and never the Tensix / L2CPU power bits.

``IdleClockController`` is the state machine: every model entry point runs inside :meth:`IdleClockController.step`,
which, under one lock, wakes the cards synchronously (waiting for each card's acknowledgement) if they were idled and
counts the call as activity; a daemon thread idles the cards once no call has been inside a step for ``idle_after_s``.
A device enqueue therefore never follows an idle without a wake in between. Work a background thread puts on the
device while idled (expert uploads, PLE, vision) still runs, at the 800 MHz floor.

Switch: ``QWEN38_IDLE_CLOCK_S`` (seconds of no model call before idling; default 30, 0 turns the controller off).

Stage 2 (PW3; on by default since PW4 wherever the idle clock is on; ``QWEN38_IDLE_GDDR=0`` keeps stage 1 only): the
GDDR PHY is powered down too while idled. Stage 2 refuses (stage 1 only, one warning) while a debug service that may
read device memory on its own is on: the inspector RPC server (``TT_METAL_INSPECTOR_RPC`` must be 0; the vLLM serve
launcher sets it to 0 unless set), the watcher, device print or the device profiler. No device DRAM access may happen while the PHY is down (an access may hang the cards until a host-side PCIe
reset), so the guarantee is structural:

- idle, under the controller lock with no step inside: the :mod:`device_tripwire` is armed (its operation
  ``__call__`` hooks are installed now and removed at the wake, so the busy path runs none of them; from then on every
  ttnn call in the process that could reach a device raises, except the controller's own), the fence runs (the adapter's:
  ``ttnn.synchronize_device`` on every command queue of the mesh), the clock goes to long idle (0x54), then the PHY
  goes down (``POWER_SETTING`` with the validity count covering AICLK and MRISC-PHY only, AICLK left at 0: never the
  Tensix bit);
- wake, in the step path before the step runs: PHY up (the acknowledgement must come back with status 0 and within
  :data:`PHY_UP_MAX_S`), clock busy (0x52), the tripwire disarmed (operation hooks removed); any failure faults the controller: the step raises
  and every later step raises too (the cards' memory state is unknown; nothing is retried).

The firmware replies to ``POWER_SETTING`` only after every memory RISC has finished the PHY message (``mrisc_message``
waits for each one, up to 1 s), but its handler drops the result and always replies status 0 (v19.17.1
``bh_power.c`` ``power_setting_msg_handler``), so a timed-out wake would still read as success: an acknowledgement
slower than :data:`PHY_UP_MAX_S` (normal: 3-4 ms) counts as a failure.

Rule while a server sits idle: nothing else may touch the cards' memory (another UMD process, tt-smi, tt-triage or any
tool that reads device memory against a held card). ``/data/tools/tt-hw`` enforces this for agents (one card process
at a time); a person running such a tool by hand against a serving card is outside it.
"""

from __future__ import annotations

import collections
import contextlib
import fcntl
import glob
import json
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
# POWER_SETTING (0x21): word0 = 0x21 | (valid count << 8) | (flags << 16); the firmware applies the domains whose index is
# below the count, in bh_power.h order AICLK (0), MRISC PHY (1), TENSIX (2), L2CPU (3). Count 2 with AICLK 0 (the
# driver's own aggregate already has the AICLK bit clear): the PHY bit only changes. The two exact words are the only
# POWER_SETTING words this module can send.
POWER_SETTING = 0x21
GDDR_PHY_DOWN = POWER_SETTING | (2 << 8)  # 0x00000221: MRISC PHY off, AICLK flag 0
GDDR_PHY_UP = POWER_SETTING | (2 << 8) | (0b10 << 16)  # 0x00020221: MRISC PHY on, AICLK flag 0
_ALLOWED_MESSAGES = (AICLK_GO_BUSY, AICLK_GO_LONG_IDLE, GDDR_PHY_DOWN, GDDR_PHY_UP)
IDLE_GDDR_ENV = "QWEN38_IDLE_GDDR"
PHY_UP_MAX_S = 0.5  # slower than this: the firmware may have dropped the message (module docstring)
PHY_TIMEOUT_S = 3.0
# debug services whose threads may read device memory on their own: stage 2 refuses to run with them on
_DEBUG_ENV_PREFIXES = ("TT_METAL_WATCHER", "TT_METAL_DPRINT", "TT_METAL_DEVICE_PROFILER", "TT_METAL_PROFILER")


class IdleClockError(RuntimeError):
    pass


def gddr_from_env(environ: Any = None) -> bool:
    """``QWEN38_IDLE_GDDR``: stage 2 asked for (default 1; 0: stage 1 only)."""

    raw = (os.environ if environ is None else environ).get(IDLE_GDDR_ENV, "").strip()
    if raw == "0":
        return False
    if raw in ("", "1"):
        return True
    raise IdleClockError(f"{IDLE_GDDR_ENV} must be 0 or 1, got {raw!r}")


def gddr_refusal(environ: Any = None) -> str | None:
    """Why stage 2 cannot run in this process (None: it can): a debug service whose own thread may read device memory
    while the PHY is down (inspector RPC server, watcher, device print, device profiler)."""

    environ = os.environ if environ is None else environ
    if environ.get("TT_METAL_INSPECTOR_RPC", "").strip() != "0":
        return "TT_METAL_INSPECTOR_RPC is not 0 (the inspector RPC server thread)"
    for name, value in environ.items():
        if name.startswith(_DEBUG_ENV_PREFIXES) and value.strip() not in ("", "0"):
            return f"{name} is set"
    return None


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


class PhyCards(ClockCards, Protocol):
    def phy_down(self) -> Any: ...

    def phy_up(self) -> Any: ...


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

    def _send(self, fd: int, message: int, timeout_s: float | None = None) -> int:
        if message not in _ALLOWED_MESSAGES:
            raise IdleClockError(f"message {message:#x} is not an allowed clock / PHY message")
        timeout_s = self.timeout_s if timeout_s is None else timeout_s
        words = [message] + [0] * 7
        fcntl.ioctl(fd, _IOC_SMC_MSG, bytearray(struct.pack(_SMC_STRUCT, _SMC_ARGSZ, _SMC_POST, 0, 0, *words)), True)
        started = time.monotonic()
        while True:
            reply = bytearray(struct.pack(_SMC_STRUCT, _SMC_ARGSZ, _SMC_POLL, 0, 0, *([0] * 8)))
            try:
                fcntl.ioctl(fd, _IOC_SMC_MSG, reply, True)
            except BlockingIOError:
                if time.monotonic() - started > timeout_s:
                    raise IdleClockError(f"no firmware reply to {message:#x} in {timeout_s} s") from None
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

    def _phy(self, message: int) -> list[float]:
        """One PHY word to every card, one after the other; each reply must be status 0 within the slow limit."""

        elapsed = []
        for fd, path in zip(self.fds, self.paths):
            started = time.monotonic()
            status = self._send(fd, message, PHY_TIMEOUT_S)
            spent = time.monotonic() - started
            elapsed.append(spent)
            if status:
                raise IdleClockError(f"PHY message {message:#x}: firmware status {status} on {path}")
            if spent > PHY_UP_MAX_S:
                raise IdleClockError(f"PHY message {message:#x}: reply after {1e3 * spent:.0f} ms on {path}")
        return elapsed

    def phy_down(self) -> list[float]:
        return self._phy(GDDR_PHY_DOWN)

    def phy_up(self) -> list[float]:
        return self._phy(GDDR_PHY_UP)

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
        fence: Callable[[], None] | None = None,
        tripwire: Any = None,
        arm_timeout_s: float = 0.5,
        after_wake: Callable[[], None] | None = None,
    ) -> None:
        if idle_after_s <= 0:
            raise IdleClockError(f"idle_after_s must be > 0, got {idle_after_s}")
        if (fence is None) != (tripwire is None):
            raise IdleClockError("stage 2 needs both the fence and the tripwire")
        # stage 2 (GDDR PHY down while idled): on with a fence and a tripwire (module docstring)
        self.gddr = fence is not None
        self.fence = fence
        self.tripwire = tripwire
        self.arm_timeout_s = arm_timeout_s
        self.after_wake = after_wake  # stage 2 debug (the retention checksum): runs after the wake, before the step
        self.phy_down = False  # the PHY may be down: set before the down message is sent, cleared after a good up
        self.faulted: str | None = None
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
        self.phy_downs = 0
        self.phy_ups = 0
        self.phy_up_s = 0.0
        self.phy_up_max_s = 0.0
        self.fence_s = 0.0
        self.fence_max_s = 0.0
        self.arm_skips = 0  # idles skipped because a thread stayed inside a ttnn call (retried at the next poll)
        self.events: collections.deque[str] = collections.deque(maxlen=256)  # device-facing actions, in order

    # -- lifecycle ----------------------------------------------------------------------------------------------------

    def start(self) -> None:
        with self.lock:
            if self.thread is not None or self.stopped:
                return
            self.last_activity = self.clock()
            self.thread = threading.Thread(target=self._run, name="idle-clock", daemon=True)
            self.thread.start()
        logger.info(
            "idle clock: on, long idle after %.1f s with no model call%s",
            self.idle_after_s,
            "; stage 2: GDDR PHY down while idled" if self.gddr else "",
        )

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
            if self.gddr and self.phy_down and self.faulted is None:
                # the PHY comes back up at stop, so whatever runs after (UMD's close, the chain close) finds memory up
                try:
                    self._phy_up_locked()
                except Exception:
                    logger.critical("idle clock: PHY up at stop failed; device calls stay refused", exc_info=True)
            if self.gddr and self.faulted is None and not self.phy_down:
                self.tripwire.uninstall()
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
            if self.faulted is not None:
                raise IdleClockError(f"idle clock faulted ({self.faulted}); no device work until the cards are checked")
            if self.gddr and self.phy_down:  # stopped included: the step must not run with memory down
                started = time.perf_counter()
                self._wake_locked()
                woke = time.perf_counter() - started
            elif self.idled and not self.stopped:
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
            outermost = self.depth == 0
        self.mark_s += time.perf_counter() - started
        if outermost and self.tripwire is not None and getattr(self.tripwire, "count", False):
            # debug (QWEN38_TRIPWIRE_COUNT=1): the hooked calls since the last model call ended, this one included
            counts = self.tripwire.take_counts()
            logger.info("device tripwire counts: %s", json.dumps(counts, sort_keys=True))

    # -- the idle side ------------------------------------------------------------------------------------------------

    def _fault(self, why: str) -> None:
        self.faulted = why
        self.errors += 1
        logger.critical("idle clock: FAULT: %s; every later step raises, device calls stay refused", why)

    def _phy_up_locked(self) -> None:
        started = time.perf_counter()
        try:
            self.events.append("phy_up")
            self.cards.phy_up()
        except Exception as error:
            self._fault(f"PHY up failed: {error}")
            raise IdleClockError(f"PHY up failed: {error}") from error
        spent = time.perf_counter() - started
        self.phy_down = False
        self.phy_ups += 1
        self.phy_up_s += spent
        self.phy_up_max_s = max(self.phy_up_max_s, spent)

    def _wake_locked(self) -> None:
        started = time.perf_counter()
        if self.gddr:
            if self.phy_down:
                self._phy_up_locked()  # memory first; raises (faulted) before anything else
            try:
                self.events.append("busy")
                self.cards.busy()
            except Exception as error:
                self._fault(f"go busy after the PHY wake failed: {error}")
                raise
            self.tripwire.disarm()
            self.events.append("disarm")
            if self.after_wake is not None:
                try:
                    self.after_wake()
                except Exception:  # a debug hook: logged and counted, never blocks the step
                    self.errors += 1
                    logger.exception("idle clock: the after-wake hook failed")
        else:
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
            if self.gddr:
                return self._idle_gddr_locked()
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

    def _idle_gddr_locked(self) -> bool:
        """Stage 2 idle (lock held, no step inside): arm, fence, long idle, PHY down. Any failure before the PHY
        message leaves the PHY up and the cards awake (disarmed; retried at the next poll)."""

        if self.faulted is not None:
            return False
        started = time.perf_counter()
        self.events.append("arm")
        if not self.tripwire.arm(self.arm_timeout_s):
            self.arm_skips += 1
            self.events.append("arm_skip")
            logger.warning("idle clock: a thread stayed inside a ttnn call; idle skipped")
            return False
        try:
            fenced = time.perf_counter()
            self.events.append("fence")
            with self.tripwire.allowed():
                self.fence()
            spent = time.perf_counter() - fenced
            self.fence_s += spent
            self.fence_max_s = max(self.fence_max_s, spent)
            self.events.append("idle")
            self.cards.idle()
        except Exception:
            # the PHY is untouched (up): the cards are counted idled so the next step sends go busy
            self.tripwire.disarm()
            self.errors += 1
            self.idled = True
            self.idled_since = self.clock()
            logger.exception("idle clock: fence or long idle failed; the PHY stays up")
            return False
        self.idled = True
        self.idles += 1
        self.idled_since = self.clock()
        self.tripwire.release_arming_thread()  # from here this thread is checked like any other
        self.phy_down = True  # before the message: a failed or partial send still needs the up before any step
        self.events.append("phy_down")
        try:
            self.cards.phy_down()
        except Exception:
            self.errors += 1
            logger.exception("idle clock: PHY down failed; the next step sends PHY up first")
            return True
        self.phy_downs += 1
        spent = time.perf_counter() - started
        self.idle_s += spent
        self.idle_max_s = max(self.idle_max_s, spent)
        if spent > 0.05:
            logger.warning("idle clock: stage 2 idle took %.1f ms", 1e3 * spent)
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
            **(
                {
                    "gddr": True,
                    "faulted": self.faulted,
                    "phy_downs": self.phy_downs,
                    "phy_ups": self.phy_ups,
                    "phy_up_ms_mean": round(1e3 * self.phy_up_s / max(self.phy_ups, 1), 3),
                    "phy_up_ms_max": round(1e3 * self.phy_up_max_s, 3),
                    "fence_ms_max": round(1e3 * self.fence_max_s, 3),
                    "arm_skips": self.arm_skips,
                    **self.tripwire.summary(),
                }
                if self.gddr
                else {}
            ),
        }

    def log_if_changed(self) -> None:
        """One cumulative line when an idle or a wake happened since the last one (called at request release)."""

        current = (self.idles, self.wakes)
        if current != self.logged:
            self.logged = current
            logger.info("idle clock (cumulative): %s", self.summary())


def controller_from_env(
    environ: Any = None,
    cards_factory: Callable[[], ClockCards] = KmdClockCards,
    fence: Callable[[], None] | None = None,
    tripwire_factory: Callable[[], Any] | None = None,
    after_wake: Callable[[], None] | None = None,
) -> IdleClockController | None:
    """The controller ``QWEN38_IDLE_CLOCK_S`` / ``QWEN38_IDLE_GDDR`` ask for (None when off), not started. Stage 2 also
    needs the caller's fence and tripwire, and no debug service (``gddr_refusal``); without them it runs stage 1."""

    idle_after_s = idle_after_from_env(environ)
    gddr = gddr_from_env(environ)
    if idle_after_s == 0:
        logger.info("idle clock: off (%s=0; stage 2 off with it)", IDLE_CLOCK_ENV)
        return None
    if gddr:
        refusal = gddr_refusal(environ)
        if refusal is None and (fence is None or tripwire_factory is None):
            refusal = "no fence / tripwire on this path"
        if refusal is not None:
            logger.warning(
                "idle clock: stage 2 (GDDR PHY down while idle) refused: %s; stage 1 only (%s=0 silences this)",
                refusal,
                IDLE_GDDR_ENV,
            )
            gddr = False
    if not gddr:
        return IdleClockController(cards_factory(), idle_after_s)
    tripwire = tripwire_factory()
    return IdleClockController(cards_factory(), idle_after_s, fence=fence, tripwire=tripwire, after_wake=after_wake)
