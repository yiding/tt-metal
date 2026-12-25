# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The host's report of a kernel that recorded a failed check and stopped, with the watcher off.

Each case runs in its own process, as a wait that isn't covered would never return. On the Blackhole simulator; with
FAILED_CHECK_ON_CARD=1 on a Blackhole card.
"""

import os
import re
import subprocess
import sys
import tempfile
import time

import pytest

KERNEL = "tests/tt_metal/tt_metal/test_kernels/misc/failed_check.cpp"
FINISH, FAIL, HANG = 0, 1, 2  # requests to the kernel
SLOW_ENV = "TT_METAL_SLOW_DISPATCH_MODE"
# Several times the interval at which a stalled wait looks at the cores. A failed check has to be reported within it.
HANG_SECONDS = 20
CASE_SECONDS = 600

on_card = os.environ.get("FAILED_CHECK_ON_CARD") == "1"
pytestmark = pytest.mark.skipif(
    not on_card and "ttsim_bh" not in os.environ.get("TT_METAL_SIMULATOR", ""),
    reason="needs the Blackhole simulator, or FAILED_CHECK_ON_CARD=1 and a card",
)


class Session:
    """A device, one op on core (1, 0), and the two words in L1 through which the kernel takes requests."""

    def __init__(self, processor):
        import torch
        import ttnn

        self.ttnn, self.torch = ttnn, torch
        self.device = ttnn.open_device(device_id=0, trace_region_size=1 << 16)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))])
        shard = ttnn.ShardSpec(cores, (1, 16), ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.words = ttnn.to_device(self._host_words(FINISH), self.device, memory_config=config)
        if processor == "compute":
            kernel_config = ttnn.ComputeConfigDescriptor()
        else:
            kernel_config = ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default
            )
        kernel = ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=cores,
            compile_time_args=[self.words.buffer_address()],
            config=kernel_config,
        )
        self.program = ttnn.ProgramDescriptor(kernels=[kernel])

    def _host_words(self, request):
        words = self.torch.zeros(1, 16, dtype=self.torch.int32)
        words[0, 0] = request
        return self.ttnn.from_torch(words, dtype=self.ttnn.uint32, layout=self.ttnn.ROW_MAJOR_LAYOUT)

    def request(self, request):
        self.ttnn.copy_host_to_device_tensor(self._host_words(request), self.words)

    def launch(self):
        self.ttnn.generic_op([self.words, self.words], self.program)

    def check_finishes(self):
        self.request(FINISH)
        self.launch()
        assert self.ttnn.to_torch(self.words)[0, 1].item() == 7, "the kernel did not run"

    def fail_and_wait(self, wait):
        """Run the kernel with a failing check and wait for it as `wait` says."""
        ttnn, device = self.ttnn, self.device
        if wait == "trace":
            trace = ttnn.begin_trace_capture(device, cq_id=0)
            self.launch()
            ttnn.end_trace_capture(device, trace, cq_id=0)
            self.request(FAIL)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            return
        self.request(FAIL)
        self.launch()
        if wait == "read":
            ttnn.to_torch(self.words)
        elif wait == "event":
            ttnn.event_synchronize(ttnn.record_event(device, 0))
        else:
            ttnn.synchronize_device(device)


def child(case, processor, wait):
    session = Session(processor)
    session.check_finishes()
    if case == "hang":
        session.request(HANG)
        session.launch()
        print("HANGING", flush=True)
        session.ttnn.synchronize_device(session.device)
        return
    start = time.monotonic()
    try:
        session.fail_and_wait(wait)
    except RuntimeError as e:
        print(f"REPORT after {time.monotonic() - start:.1f} s:", " ".join(str(e).split()), flush=True)
    else:
        raise AssertionError("the wait returned as if the program had finished")
    if case == "kill":  # leave the stopped core and its record behind for the next process
        os._exit(0)
    session.ttnn.close_device(session.device)
    print("CLOSED", flush=True)
    if case == "reopen":
        session = Session(processor)
        session.check_finishes()
        session.ttnn.synchronize_device(session.device)
        session.ttnn.close_device(session.device)
        print("REOPENED", flush=True)


def run_child(case, processor, wait, slow, timeout=CASE_SECONDS):
    """Returns the output, and the exit code or None if the process was stopped at the timeout."""
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_WATCHER", SLOW_ENV)}
    env["TT_METAL_DISABLE_L1_ECC_HALT"] = "1"  # the report must not depend on the ECC halt
    if slow:
        env[SLOW_ENV] = "1"
    if not on_card:
        env.setdefault("TT_METAL_DISABLE_SFPLOADMACRO", "1")  # the simulator doesn't have it

    def text():  # through its own file handle, as the child writes at the position of `log`
        with open(log.name, errors="replace") as f:
            return f.read()

    with tempfile.NamedTemporaryFile("w") as log:
        command = [sys.executable, __file__, case, processor, wait]
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            if case == "hang":
                deadline = time.monotonic() + timeout
                while "HANGING" not in text() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.2)
                timeout = HANG_SECONDS
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            process.kill()
            process.wait()
        output = text()
    print(output)
    return output, code


def check_report(output, processor):
    risc = "TRISC1" if processor == "compute" else "NCRISC"
    reports = re.findall(r"^REPORT after ([\d.]+) s: (.*)$", output, re.M)
    assert len(reports) == 1, "no report"
    seconds, report = reports[0]
    assert float(seconds) < HANG_SECONDS
    # The core is named by its logical coordinates first.
    assert re.search(
        rf"Chip 0 core 1-0 \(virtual \d+-\d+\): {risc} tripped an assert on line 1234\b.*Current kernel: {KERNEL}\.",
        report,
    ), report


@pytest.mark.parametrize("slow", [False, True], ids=["fast_dispatch", "slow_dispatch"])
@pytest.mark.parametrize("processor", ["dm", "compute"])
def test_report_and_reopen(processor, slow):
    output, code = run_child("reopen", processor, "sync", slow)
    check_report(output, processor)
    assert code == 0 and "REOPENED" in output


@pytest.mark.parametrize(
    "wait, slow",
    [("read", False), ("event", False), ("trace", False), ("read", True), ("event", True)],
    ids=["read-fast", "event-fast", "trace-fast", "read-slow", "event-slow"],
)
def test_waits(wait, slow):
    output, code = run_child("close", "dm", wait, slow)
    check_report(output, "dm")
    assert code == 0 and "CLOSED" in output


@pytest.mark.parametrize("slow", [False, True], ids=["fast_dispatch", "slow_dispatch"])
def test_plain_hang_is_not_reported(slow):
    output, code = run_child("hang", "dm", "sync", slow)
    assert "HANGING" in output
    assert code is None, "the wait on a hanging kernel ended"
    assert "tripped an assert" not in output


def test_record_of_a_killed_process_is_not_reported():
    """The simulator starts afresh in each process, so this one says something only on a card."""
    output, code = run_child("kill", "dm", "sync", False)
    check_report(output, "dm")
    assert code == 0
    output, code = run_child("reopen", "dm", "sync", False)
    check_report(output, "dm")
    assert code == 0 and "REOPENED" in output


if __name__ == "__main__":
    child(*sys.argv[1:])
