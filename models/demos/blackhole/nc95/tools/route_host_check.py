# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_route with its record sent to the host's memory (the library's HostPlaces) against the same call with the record in DRAM. Simulator or cards.

--parts:
  bits    for each of --rows and --patterns, and three rows of the table: outputs and record have the same bits in both forms. The places are full of rubbish before the
          launch; afterwards the rubbish is still there wherever the kernel has nothing to write, and the record has none of it
  trace   a recording with two routes, each with its own places, and behind each a program on the same cores whose first act is a write and a barrier
          (the next kernel's counters must not miss an acknowledgement). --replays of it with nobody looking, beside uploads and downloads on the other queue: they have to
          end. Then replays with other inputs, each read while the cards go on: the same records as without a recording
--tp 2: card 0 sends, card 1 doesn't; both have the same outputs.

    TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python python models/demos/blackhole/nc95/tools/route_host_check.py --out x.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools import route_rust_check as RC
from models.demos.blackhole.nc95.tools.capture import capture
from models.demos.blackhole.nc95.tt import runtime as R

LAUNCHES, ROWS, K, L = 3, 16, RC.K, RC.L

BEHIND = """
#include "api/dataflow/dataflow_api.h"
// First a write and a barrier. Then it waits long enough for any acknowledgement that is still on its way, and says so if the counters differ.
void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto to = TensorAccessor(args, get_arg_val<uint32_t>(0), 64);
    const uint32_t page = get_arg_val<uint32_t>(1), l1 = get_write_ptr(cb);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1) = get_arg_val<uint32_t>(2);
    noc_async_write_page(page, to, l1);
    if (!get_arg_val<uint32_t>(4)) noc_async_write_barrier();  // without it: a control, the counters have to differ here
    for (volatile uint32_t i = 0; i < (get_arg_val<uint32_t>(4) ? 0 : 2000); i++);
    const uint32_t here = noc_nonposted_writes_acked[noc_index], there = NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED);
    if (here != there) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1) = 0xBAD00000 | ((there - here) & 0xFFFF);
        noc_async_write_page(page + get_arg_val<uint32_t>(3), to, l1);
        noc_async_write_barrier();
    }
}
"""


class Sent:
    """The form that sends, next to Bench's that writes a record in DRAM"""

    def __init__(self, b):
        from models.demos.blackhole.nc95.cpu.moe import _lib
        from models.demos.blackhole.nc95.tt.fused.moe_route import rust

        self.b, self.rng = b, np.random.default_rng(5)
        self.places = rust.helper().HostPlaces(b.mesh, LAUNCHES, ROWS, b.MR.place_lines(L), card=0)
        self.place = self.places.view.strides[1]  # bytes, with the flag's
        self.memory = np.frombuffer(self.places.memory, np.uint32, LAUNCHES * ROWS * self.place // 4, self.places.first)
        R.on_close(b.mesh, self.places.close)
        self.unpack = _lib().nc95_places_record
        words = self.place // 4
        self.written = np.zeros(words, bool)  # of a place: what the kernel writes
        self.written[: L // 2 + K] = self.written[L // 2 + 12 : L // 2 + 12 + K] = self.written[-16:] = True

    def call(self, i, row, launch):
        b = self.b
        return b.MR.run(i["logits"], i["bias"], k=K, scale=RC.SCALE, remap=b.MR.Remap(b.table, row, None, i["lat"], host=lambda r: self.places.at(launch, r)))

    def record(self, launch, T, seconds=60.0):
        """Waits for it; the record as Bench.read has it"""
        words = self.places.wait(launch, seconds, T)
        out = torch.zeros(self.b.MR.record_words(T, K, L), dtype=torch.int32)
        self.unpack(words.ctypes.data, T, self.place, L * 2, K, out.data_ptr())
        return out.to(torch.int64) & 0xFFFFFFFF

    def rubbish(self):
        """All places full of it: NaN, as fp32 and as bf16, and anything"""
        m = self.memory
        self.places.over()
        m[:] = self.rng.integers(0, 1 << 32, len(m), np.uint32) | 0x7F807F80
        self.places.clear()
        return m.copy()

    def untouched(self, before, launch, T):
        """How many words changed that the kernel had no business with"""
        n = LAUNCHES * ROWS * len(self.written)
        changed = (self.memory != before)[:n].reshape(LAUNCHES, ROWS, -1)
        changed[launch, :T] &= ~self.written
        return int(changed.sum())


def bits(s, T, name):
    b = s.b
    b.start(f"host rows{T} {name}")
    x, bias = RC.pattern(name, T, b.g)
    lat, r = torch.randn(T, L, generator=b.g).bfloat16(), {"part": "bits", "rows": T, "pattern": name, "bad": {}}
    for planted in (False, True):
        i = b.inputs(x, bias, lat, planted)
        for row in range(3):
            want = b.outs(i, row, planted)
            launch, before = (row + T) % LAUNCHES, s.rubbish()
            if planted:
                b.dirty()
            ids, ws = s.call(i, row, launch)
            record = s.record(launch, T)
            got = b.read(ids, ws)
            got[0]["record"] = record
            for x_ in (ids, ws):
                b.ttnn.deallocate(x_)
            for n, (y, z) in enumerate(zip(want, got)):
                if n:
                    y.pop("record")
                if d := RC.differ(y, z):
                    r["bad"][f"table {row}, planted {planted}, card {n}"] = d
            if n := s.untouched(before, launch, T):
                r["bad"][f"table {row}, planted {planted}: words written elsewhere"] = n
    r["ok"] = not r["bad"]
    return r


def behind(b, T, out, value, control=False):
    """The program right behind a route, on all of its cores and both of their data movement processors"""
    from models.demos.blackhole.nc95.tt.fused import resid
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    t = b.ttnn
    cores = resid.cores_for(b.mesh, rust.TILES * len(rust.shares(T)) + T)
    which = t.CoreRangeSet([t.CoreRange(c, c) for c in cores])
    n, kernels = len(cores) * 2, []
    for p, config in enumerate((t.ReaderConfigDescriptor, t.WriterConfigDescriptor)):
        kernels.append(t.KernelDescriptor(kernel_source=BEHIND, source_type=t.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=which,
                                          compile_time_args=[p] + fp.tensor_accessor_args(out), config=config(),
                                          runtime_args=[(c, [out.buffer_address(), 2 * i + p, value + 2 * i + p, n, int(control)]) for i, c in enumerate(cores)]))
    cbs = [t.CBDescriptor(total_size=64, core_ranges=which, format_descriptors=[t.CBFormatDescriptor(buffer_index=p, data_format=t.uint32, page_size=64)]) for p in (0, 1)]
    t.generic_op([out, out], t.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return n


def trace(s, T, replays):
    b, t, places = s.b, s.b.ttnn, s.places
    b.start(f"host trace {T}")
    r = {"part": "trace", "rows": T, "bad": {}}
    steps = [(*RC.pattern(p, T, b.g), torch.randn(T, L, generator=b.g).bfloat16()) for p in ("random", "quant", "tile", "random")]
    i = b.inputs(*steps[0])
    marks = b.dev(torch.zeros(1, 1, 512, 16, dtype=torch.int32), t.uint32, t.ROW_MAJOR_LAYOUT)
    big = torch.zeros(1, 1, 1024, 1024)
    up_h, up_d, down_d = b.host(big, t.float32), b.dev(big, t.float32), b.dev(big, t.float32)

    def load(j):
        x, bias, lat = steps[j]
        for h, d in ((b.host(x.reshape(1, 1, T, RC.EA), t.float32), i["logits"]), (b.host(lat.reshape(1, 1, T, L), t.bfloat16), i["lat"]),
                     (b.host(bias.reshape(1, 1, 1, RC.EA).expand(1, 1, 32, RC.EA), t.float32), i["bias"])):
            t.copy_host_to_device_tensor(h, d)

    def both():
        out = []
        for launch, row in ((0, 0), (2, 1)):
            out.append(s.call(i, row, launch))
            r["programs behind"] = behind(b, T, marks, 1000 * (launch + 1))
        return out

    def read(o):
        records = [s.record(0, T), s.record(2, T)]
        outs = [b.read(*x) for x in o]
        for x, rec in zip(outs, records):
            x[0]["record"] = rec
        return outs

    want = []
    for j in range(len(steps)):
        load(j)
        want.append([b.outs(i, row) for row in (0, 1)])
    load(0)
    places.over()
    places.clear()
    eager = read(both())  # builds the programs
    entries = b.mesh.num_program_cache_entries()
    with capture(b.mesh) as tid:
        o = both()
    if b.mesh.num_program_cache_entries() != entries:
        r["bad"]["new programs"] = b.mesh.num_program_cache_entries() - entries
    t0, cqs = time.time(), getattr(b.mesh, "nc95_cqs", 1)
    for n in range(replays):  # nobody looks
        if cqs > 1 and n % 4 == 0:
            t.copy_host_to_device_tensor(up_h, up_d, cq_id=1, blocking=False)
            down = t.get_device_tensors(down_d)[0].cpu(blocking=False, cq_id=1)  # noqa: F841 -- kept until the next one
        t.execute_trace(b.mesh, tid, cq_id=0, blocking=False)
    t.synchronize_device(b.mesh, cq_id=0)
    t1 = time.time()
    t.synchronize_device(b.mesh)
    r["replays"], r["ms per replay"], r["ms of traffic behind them"] = replays, round((t1 - t0) * 1e3 / max(1, replays), 3), round((time.time() - t1) * 1e3, 3)
    got = [eager]
    for j in range(1, len(steps)):
        load(j)
        places.over()  # the replays that nobody looked at, and the last ones read
        places.clear()
        t.execute_trace(b.mesh, tid, cq_id=0, blocking=False)
        got.append(read(o))
    t.release_trace(b.mesh, tid)
    for j, (w, g) in enumerate(zip(want, got)):
        for m, (x, y) in enumerate(zip(w, g)):
            for n, (one, two) in enumerate(zip(x, y)):
                if n:
                    one.pop("record")
                if d := RC.differ(one, two):
                    r["bad"][f"step {j}, call {m}, card {n}"] = d
    if not RC.differ(got[1][0][0], got[2][0][0]):
        r["bad"]["the replays"] = "did nothing"
    n = r["programs behind"]
    for card in range(b.tp):
        m = t.to_torch(t.get_device_tensors(marks)[card].cpu()).to(torch.int64).reshape(512, 16)[:, 0] & 0xFFFFFFFF
        if not torch.equal(m[:n], 3000 + torch.arange(n)):
            r["bad"][f"card {card}: the programs behind"] = m[:n].tolist()
        if m[n : 2 * n].any():
            r["bad"][f"card {card}: acknowledgements that came after the next program's start"] = [f"{int(v):#x}" for v in m[n : 2 * n] if v][:8]
    behind(b, T, marks, 0, control=True)
    m = t.to_torch(t.get_device_tensors(marks)[0].cpu()).to(torch.int64).reshape(512, 16)[:, 0] & 0xFFFFFFFF
    r["control: cores that saw a late acknowledgement"] = f"{int((m[n : 2 * n] >> 20 == 0xBAD).sum())} of {n}"
    if not m[n : 2 * n].any() and not os.environ.get("TT_METAL_SIMULATOR"):  # the simulator's writes are acknowledged at once
        r["bad"]["control"] = "no core saw one"
    r["ok"] = not r["bad"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["bits", "trace"])
    ap.add_argument("--rows", type=int, nargs="*", default=[*range(1, 13), 16])
    ap.add_argument("--patterns", nargs="*", default=["random", "quant"])
    ap.add_argument("--trace-rows", type=int, nargs="*", default=[1, 3, 12])
    ap.add_argument("--replays", type=int, default=100)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--cqs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    R.set_tp(a.tp)
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust

    rust.helper()
    mesh = R.open_mesh(a.tp, trace_region_size=8 << 20, cqs=a.cqs)
    res = {"args": vars(a), "flags": os.environ.get("TT_METAL_RUST_FLAGS", ""), "cases": []}
    try:
        s = Sent(RC.Bench(mesh, a.tp, a.seed))
        p = s.places
        res["places"] = {"first": [hex(x) for x in p.at(0, 0).words], "l1": hex(int(p.socket.get_config_buffer_address()))}
        print("PLACES", json.dumps(res["places"]), flush=True)
        todo = [(bits, (T, n)) for T in a.rows for n in a.patterns] if "bits" in a.parts else []
        todo += [(trace, (T, a.replays)) for T in a.trace_rows] if "trace" in a.parts else []
        for f, x in todo:
            t0 = time.time()
            r = f(s, *x) | {"seconds": round(time.time() - t0, 1)}
            res["cases"].append(r)
            print("CASE", json.dumps(r), flush=True)
    finally:
        R.close_mesh(mesh)
    res["ok"] = all(c["ok"] for c in res["cases"]) and len(res["cases"]) > 0
    print("ALL OK" if res["ok"] else "FAIL", sum(c["ok"] for c in res["cases"]), "/", len(res["cases"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
