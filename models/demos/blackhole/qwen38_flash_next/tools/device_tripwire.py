"""A tripwire on this process's ttnn device entry points: while armed, a call that could reach a device raises
:class:`DeviceTripwireError` before the call starts (PW3: nothing may touch device DRAM while the GDDR PHY is powered
down; [[2026-12-12 - power consumption scoping]]).

What it hooks:

- ``ttnn.decorators.FastOperation.__call__`` and ``ttnn.decorators.Operation.__call__``: every registered ttnn
  operation (C++ and Python ones: the ops, ``from_torch`` / ``to_torch`` / ``to_device`` / ``from_device``,
  ``copy_host_to_device_tensor`` / ``copy_device_to_host_tensor``, ``allocate_tensor_on_device``, ``deallocate``,
  ``reallocate``, ``clone``, ``generic_op``, ``ttnn.experimental.*`` ...), however the caller reached them. These two
  are **installed only while armed** (PW4b: ``arm`` installs them, ``disarm`` / ``uninstall`` restore the originals),
  so a busy server runs the original ``__call__``. That is exact: a call looks up ``type(op).__call__`` when it is
  made (the class attribute change also invalidates the interpreter's specialization caches), so an op object held
  from before the install still goes through the hook; and a call already inside the original has that function's
  frame on its thread's stack until it returns (also while in C++), which ``arm`` waits for (the frame scan below).
- Installed permanently by ``install`` (their in-flight calls and stored references are not visible to a frame scan):
  the native (non-operation) ttnn functions in :data:`NATIVE_DEVICE_CALLS` (trace replay and capture, events, queue
  synchronization, global semaphores and circular buffers, device open / close), patched on ``ttnn`` and on every
  loaded ``ttnn.*`` / ``models.*`` module that holds the same function object (``from ttnn import X`` copies).
- The ``ttnn.Tensor`` methods in :data:`TENSOR_DEVICE_METHODS` (``cpu``, ``to``, ``to_torch``, ``deallocate`` ...) and
  the ``ttnn.MeshDevice`` methods in :data:`MESH_DEVICE_METHODS` (``quiesce_devices``, sub-device managers, program
  cache clears ...).

Which calls count as "could reach a device": any whose arguments (positional, keyword, and the items of list / tuple
/ dict arguments, two levels deep) or bound tensor include a device-storage ``ttnn.Tensor``, a ``MeshDevice`` /
``Device``, a ``MeshEvent``, or a global semaphore / circular buffer. A host-only call (``from_torch`` without a
device, ``to_torch`` of a host tensor) passes: background host work (PLE rows, expert staging) is not device work.

``arm()`` installs the operation hooks, marks the wire armed, then waits until no other thread is inside a hooked call
(each hooked call counts itself in before it checks the flag) and no other thread's stack holds a frame of an original
operation ``__call__`` (``sys._current_frames``, walked through ``f_back``), so after ``arm()`` returns no call that
began before it can still be on its way to the device. The arming thread itself, and any thread inside :meth:`DeviceTripwire.allowed`, passes (the
controller's own fence and wake).

Debug (``QWEN38_TRIPWIRE_COUNT=1``, off by default): every hook counts its calls by name (operations by their
fully qualified name too) and the operation hooks stay installed; :meth:`DeviceTripwire.take_counts` returns and
resets the counts (the idle controller logs them after each model call).

C++-internal device work (an op's own sub-calls, destructors freeing buffers in the allocator) does not pass through
Python and is not hooked; the note's host audit covers it.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Iterator

logger = logging.getLogger("vllm.qwen38_flash_next.idle_clock")

NATIVE_DEVICE_CALLS = (
    "_ttnn_execute_trace",
    "execute_trace",
    "begin_trace_capture",
    "end_trace_capture",
    "release_trace",
    "record_event",
    "wait_for_event",
    "event_synchronize",
    "synchronize_device",
    "create_global_semaphore",
    "reset_global_semaphore_value",
    "create_global_circular_buffer",
    "open_device",
    "open_mesh_device",
    "close_device",
    "close_mesh_device",
    "ReadDeviceProfiler",
    "DumpDeviceProfiler",
    "get_latest_programs_perf_data",
)
TENSOR_DEVICE_METHODS = (
    "cpu",
    "to",
    "to_torch",
    "to_torch_with_padded_shape",
    "to_numpy",
    "to_list",
    "item",
    "deallocate",
    "extract_shard",
    "reshape",
    "pad",
    "unpad",
    "pad_to_tile",
    "unpad_from_tile",
)
MESH_DEVICE_METHODS = (
    "quiesce_devices",
    "load_sub_device_manager",
    "clear_loaded_sub_device_manager",
    "create_sub_device_manager",
    "remove_sub_device_manager",
    "set_sub_device_stall_group",
    "reset_sub_device_stall_group",
    "create_submesh",
    "create_submeshes",
    "clear_program_cache",
    "disable_and_clear_program_cache",
)
_DEVICE_TYPE_NAMES = ("MeshDevice", "Device", "IDevice", "MeshEvent", "GlobalSemaphore", "GlobalCircularBuffer")


def count_from_env(environ: Any = None) -> bool:
    """The debug per-hook call counter (``QWEN38_TRIPWIRE_COUNT``; default 0)."""

    value = (os.environ if environ is None else environ).get("QWEN38_TRIPWIRE_COUNT", "0").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"QWEN38_TRIPWIRE_COUNT must be 0 or 1, got {value!r}")
    return value == "1"


class DeviceTripwireError(RuntimeError):
    """A device call while the tripwire is armed (the GDDR PHY may be down): refused before it started."""


def default_is_device_object(value: Any) -> bool:
    name = type(value).__name__
    if name == "Tensor":
        try:
            return "DEVICE" in str(value.storage_type())
        except Exception:  # an unallocated / deallocated tensor: treat as device (the strict side)
            return True
    return name in _DEVICE_TYPE_NAMES


class DeviceTripwire:
    def __init__(self, is_device_object: Callable[[Any], bool] = default_is_device_object, count: bool = False) -> None:
        self.is_device_object = is_device_object
        self.count = count  # debug: count hooked calls by name; the operation hooks then stay installed
        self.counts: dict[str, int] = {}
        self.ops_installed = False
        self.op_installs = 0
        self._op_hooks: list[tuple[Any, Any, Any]] = []  # (class, original __call__, hook)
        self._op_codes: frozenset[Any] = frozenset()  # the originals' code objects (the frame scan)
        self.armed = False
        self.installed = False
        self.fired = 0
        self.fired_names: dict[str, int] = {}
        self.arms = 0
        self.arm_wait_s = 0.0
        self.arm_wait_max_s = 0.0
        self.hooked: list[str] = []
        self._restore: list[tuple[Any, str, Any]] = []
        self._tls = threading.local()
        self._inside: dict[int, int] = {}  # thread id -> depth inside hooked calls (only touched by that thread)
        self._arming_thread: int | None = None

    # -- the check ------------------------------------------------------------------------------------------------

    def _touches_device(self, bound: Any, args: tuple, kwargs: dict) -> bool:
        check = self.is_device_object
        if bound is not None and check(bound):
            return True
        for value in (*args, *kwargs.values()):
            if check(value):
                return True
            if isinstance(value, (list, tuple)):
                for item in value:
                    if check(item) or (isinstance(item, (list, tuple)) and any(check(x) for x in item)):
                        return True
            elif isinstance(value, dict):
                if any(check(x) for x in value.values()):
                    return True
        return False

    def _enter(self, name: str, bound: Any, args: tuple, kwargs: dict) -> None:
        ident = threading.get_ident()
        self._inside[ident] = self._inside.get(ident, 0) + 1  # counted in before the flag is read (see arm)
        if not self.armed or getattr(self._tls, "allowed", 0) or ident == self._arming_thread:
            return
        if self._touches_device(bound, args, kwargs):
            self._inside[ident] -= 1
            self.fired += 1
            self.fired_names[name] = self.fired_names.get(name, 0) + 1
            logger.error("device tripwire: %s called while the GDDR PHY may be down (refused)", name)
            raise DeviceTripwireError(f"{name}: a device call while the GDDR PHY may be down")

    def _exit(self) -> None:
        self._inside[threading.get_ident()] -= 1

    def _wrap(self, name: str, original: Callable[..., Any], method: bool) -> Callable[..., Any]:
        wire = self

        counts = self.counts

        if method and self.count:

            @functools.wraps(original)
            def hooked(self_: Any, *args: Any, **kwargs: Any) -> Any:
                counts[name] = counts.get(name, 0) + 1
                wire._enter(name, self_, args, kwargs)
                try:
                    return original(self_, *args, **kwargs)
                finally:
                    wire._exit()

        elif self.count:

            @functools.wraps(original)
            def hooked(*args: Any, **kwargs: Any) -> Any:
                counts[name] = counts.get(name, 0) + 1
                wire._enter(name, None, args, kwargs)
                try:
                    return original(*args, **kwargs)
                finally:
                    wire._exit()

        elif method:

            @functools.wraps(original)
            def hooked(self_: Any, *args: Any, **kwargs: Any) -> Any:
                wire._enter(name, self_, args, kwargs)
                try:
                    return original(self_, *args, **kwargs)
                finally:
                    wire._exit()

        else:

            @functools.wraps(original)
            def hooked(*args: Any, **kwargs: Any) -> Any:
                wire._enter(name, None, args, kwargs)
                try:
                    return original(*args, **kwargs)
                finally:
                    wire._exit()

        hooked._device_tripwire = original  # type: ignore[attr-defined]
        return hooked

    def _operation_call(self, original: Callable[..., Any], hook_name: str = "ttnn operation") -> Callable[..., Any]:
        wire = self
        counts = self.counts

        if self.count:

            @functools.wraps(original)
            def hooked(op: Any, *args: Any, **kwargs: Any) -> Any:
                op_name = getattr(op, "python_fully_qualified_name", "ttnn operation")
                counts[hook_name] = counts.get(hook_name, 0) + 1
                counts[op_name] = counts.get(op_name, 0) + 1
                wire._enter(op_name, None, args, kwargs)
                try:
                    return original(op, *args, **kwargs)
                finally:
                    wire._exit()

        else:

            @functools.wraps(original)
            def hooked(op: Any, *args: Any, **kwargs: Any) -> Any:
                wire._enter(getattr(op, "python_fully_qualified_name", "ttnn operation"), None, args, kwargs)
                try:
                    return original(op, *args, **kwargs)
                finally:
                    wire._exit()

        hooked._device_tripwire = original  # type: ignore[attr-defined]
        return hooked

    # -- install ------------------------------------------------------------------------------------------------

    def install(self, ttnn: Any) -> list[str]:
        """Hook the permanent entry points and prepare the operation hooks (installed while armed; always in the
        debug count mode). Idempotent; returns the names."""

        if self.installed:
            return self.hooked
        from ttnn import decorators

        self.add_operation_classes(
            "ttnn.decorators",
            {name: getattr(decorators, name, None) for name in ("FastOperation", "Operation")},
        )
        holders = [
            module
            for name, module in list(sys.modules.items())
            if module is not None and (name == "ttnn" or name.startswith(("ttnn.", "models.")))
        ]
        for name in NATIVE_DEVICE_CALLS:
            original = getattr(ttnn, name, None)
            if original is None or getattr(original, "_device_tripwire", None) is not None:
                continue
            hooked = self._wrap(f"ttnn.{name}", original, method=False)
            for module in holders:
                namespace = getattr(module, "__dict__", {})
                for attr, value in list(namespace.items()):
                    if value is original:
                        setattr(module, attr, hooked)
                        self._restore.append((module, attr, original))
            self.hooked.append(f"ttnn.{name}")
        for cls_name, names in (("Tensor", TENSOR_DEVICE_METHODS), ("MeshDevice", MESH_DEVICE_METHODS)):
            cls = getattr(ttnn, cls_name)
            for name in names:
                original = cls.__dict__.get(name)
                if original is None:
                    continue
                setattr(cls, name, self._wrap(f"ttnn.{cls_name}.{name}", original, method=True))
                self._restore.append((cls, name, original))
                self.hooked.append(f"ttnn.{cls_name}.{name}")
        self.installed = True
        if self.count:
            self.install_ops()
        logger.info(
            "device tripwire: %d entry points (operation __call__ hooks %s): %s",
            len(self.hooked),
            "always installed, counting calls" if self.count else "installed only while armed",
            ", ".join(self.hooked),
        )
        return self.hooked

    def add_operation_classes(self, prefix: str, classes: dict[str, Any]) -> None:
        """Prepare the ``__call__`` hooks of these operation classes (installed while armed)."""

        codes = set(self._op_codes)
        for cls_name, cls in classes.items():
            if cls is None or "__call__" not in cls.__dict__:
                continue
            original = cls.__dict__["__call__"]
            if getattr(original, "_device_tripwire", None) is not None:
                raise RuntimeError(f"{cls_name}.__call__ is already hooked by another tripwire")
            name = f"{prefix}.{cls_name}.__call__"
            self._op_hooks.append((cls, original, self._operation_call(original, name)))
            codes.add(original.__code__)
            self.hooked.append(name)
        self._op_codes = frozenset(codes)

    def install_ops(self) -> None:
        """Hook the operations' ``__call__`` (idempotent)."""

        if self.ops_installed:
            return
        for cls, _, hook in self._op_hooks:
            setattr(cls, "__call__", hook)
        self.ops_installed = True
        self.op_installs += 1

    def uninstall_ops(self) -> None:
        """Restore the operations' original ``__call__`` (not in the debug count mode, where they stay)."""

        if not self.ops_installed or (self.count and self.installed):
            return
        for cls, original, _ in self._op_hooks:
            setattr(cls, "__call__", original)
        self.ops_installed = False

    def uninstall(self) -> None:
        self.installed = False
        self.uninstall_ops()
        self._op_hooks = []
        self._op_codes = frozenset()
        for owner, attr, original in reversed(self._restore):
            setattr(owner, attr, original)
        self._restore = []
        self.armed = False

    def take_counts(self) -> dict[str, int]:
        """Debug count mode: the counts since the last call (reset)."""

        taken = dict(self.counts)
        self.counts.clear()
        return taken

    def _in_original_operation(self, ident: int) -> bool:
        """Another thread's stack holds a frame of an original operation ``__call__``."""

        codes = self._op_codes
        if not codes:
            return False
        for thread, frame in sys._current_frames().items():
            if thread == ident:
                continue
            while frame is not None:
                if frame.f_code in codes:
                    return True
                frame = frame.f_back
        return False

    # -- arming -------------------------------------------------------------------------------------------------

    def arm(self, timeout_s: float = 5.0) -> bool:
        """The operation hooks installed, armed, and no other thread inside a hooked call or an original operation
        ``__call__``; False (disarmed, operation hooks removed) when one stays inside past the timeout. The calling
        thread passes until :meth:`release_arming_thread`."""

        started = time.perf_counter()
        ident = threading.get_ident()
        self._arming_thread = ident
        self.install_ops()
        self.armed = True
        while any(depth > 0 for thread, depth in list(self._inside.items()) if thread != ident) or (
            self._in_original_operation(ident)
        ):
            if time.perf_counter() - started > timeout_s:
                self.disarm()
                return False
            time.sleep(0.0005)
        waited = time.perf_counter() - started
        self.arms += 1
        self.arm_wait_s += waited
        self.arm_wait_max_s = max(self.arm_wait_max_s, waited)
        return True

    def release_arming_thread(self) -> None:
        """From here the arming thread is checked like any other (the PHY is down)."""

        self._arming_thread = None

    def disarm(self) -> None:
        """Disarmed, and the operations' original ``__call__`` back (the busy path runs no operation hook)."""

        self.armed = False
        self._arming_thread = None
        self.uninstall_ops()

    @contextlib.contextmanager
    def allowed(self) -> Iterator[None]:
        """The controller's own device calls on this thread (fence, wake checks) pass while armed."""

        self._tls.allowed = getattr(self._tls, "allowed", 0) + 1
        try:
            yield
        finally:
            self._tls.allowed -= 1

    def summary(self) -> dict[str, Any]:
        return {
            "tripwire_fired": self.fired,
            "tripwire_fired_names": dict(self.fired_names),
            "tripwire_arms": self.arms,
            "tripwire_op_installs": self.op_installs,
            "tripwire_arm_wait_ms_max": round(1e3 * self.arm_wait_max_s, 3),
        }
