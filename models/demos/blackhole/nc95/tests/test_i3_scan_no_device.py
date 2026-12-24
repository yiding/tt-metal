# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""I3 stage A without a device: kernels/samp_scan.h compiled for the host against samp.h's exact row test (Row::pass)
and head_argmax's key rule, and the switches (default on) with their defines."""

import re
import subprocess
from pathlib import Path

import pytest

K = Path(__file__).resolve().parents[1] / "tt/fused/kernels"

MAIN = r"""
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#define tt_l1_ptr
#define FORCE_INLINE inline
#include "samp.h"
#include "samp_scan.h"
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
int main() {
    std::mt19937 g(1);
    std::vector<uint32_t> sp = {0u, 0x80000000u, 1u, 0x80000001u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
                                0x007fffffu, 0x807fffffu, bits(1.f), bits(-1.f), bits(20.f), bits(-20.f), 0xffffffffu, 0x7fffffffu};
    long n = 0, pass_miss = 0, pass_extra = 0, max_miss = 0;
    auto rnd = [&]() { uint32_t k = g() % 4; return k == 0 ? sp[g() % sp.size()] : k == 1 ? g() : bits((int(g() % 4001) - 2000) / 50.f); };
    for (long it = 0; it < 400000; ++it) {
        uint32_t w[8];
        for (auto& x : w) x = rnd();
        int32_t lk = samp::key_of(rnd());
        if (it % 5 == 0) lk = int(g() % 5) - 2;                      // cuts around zero
        if (it % 7 == 0) lk = samp::key_of(w[g() % 8]) + int(g() % 3) - 1;  // cuts at / next to an element
        bool exact = false;
        for (auto x : w) exact |= samp::key_of(x) >= lk;
        const bool got = samp::any_pass(w, lk);
        pass_miss += exact && !got;
        pass_extra += !exact && got;
        {  // argmax: strictly above any running maximum; the largest key wraps to a full scan
            bool ex = false;
            for (auto x : w) ex |= samp::key_of(x) > lk;
            max_miss += ex && !samp::any_pass(w, int32_t(uint32_t(lk) + 1u));
        }
        ++n;
    }
    std::printf("%ld %ld %ld %ld\n", n, pass_miss, pass_extra, max_miss);
}
"""


def test_prefilter_never_drops(tmp_path):
    (tmp_path / "m.cpp").write_text(MAIN)
    subprocess.run(["g++", "-std=c++17", "-O2", f"-I{K}", str(tmp_path / "m.cpp"), "-o", str(tmp_path / "m")], check=True)
    n, miss, extra, max_miss = map(int, subprocess.run([str(tmp_path / "m")], capture_output=True, text=True, check=True).stdout.split())
    assert n == 400000 and miss == 0 and max_miss == 0
    assert extra < n // 100  # tight: it only admits more around the canonical zeros


@pytest.mark.parametrize("name", ["head_sample", "head_argmax"])
def test_switches(name, monkeypatch):
    """default on; NC95_SAMPLE_LIST=0 NC95_SCAN_LOOP=0 = no define (the pre-I3 kernel); each switch acts alone"""
    import importlib

    mod = importlib.import_module(f"models.demos.blackhole.nc95.tt.fused.{name}")

    def load(**env):
        for v in ("NC95_SAMPLE_LIST", "NC95_SCAN_LOOP", "NC95_SAMPLE_ZONES", "NC95_SAMPLE_LIST_CAP"):
            monkeypatch.delenv(v, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        m = importlib.reload(mod)
        assert not m.ZONES
        return m, dict(m._defines()) if name == "head_sample" else None

    try:
        m, d = load()
        assert m.LOOP and (d is None or d == {"SAMP_LIST": "64", "SAMP_LOOP": "1"})
        m, d = load(NC95_SAMPLE_LIST="0", NC95_SCAN_LOOP="0")
        assert not m.LOOP and not d and not getattr(m, "LIST", False)
        m, d = load(NC95_SCAN_LOOP="0")
        assert not m.LOOP and (d is None or d == {"SAMP_LIST": "64"})
        m, d = load(NC95_SAMPLE_LIST="0")
        assert m.LOOP and (d is None or d == {"SAMP_LOOP": "1"})
    finally:
        load()


def test_i3_code_only_under_defines():
    """with no define the kernels carry no I3 include or list / loop statement"""
    for n in ("head_sample", "head_argmax"):
        src = (K.parent / n / "kernels/writer.cpp").read_text()
        depth, out = [], []
        for line in src.splitlines():
            s = line.strip()
            if s.startswith("#if"):
                depth.append("off" if re.match(r"#if defined\(SAMP_", s) else "on")
            elif s.startswith("#else") and depth:
                depth[-1] = "on"
            elif s.startswith("#endif") and depth:
                depth.pop()
            elif "off" not in depth and not s.startswith("//"):
                out.append(line)
        live = "\n".join(out)
        assert "samp_scan" not in live and "SAMP_LIST" not in live and "any_pass" not in live and "any_ge" not in live, n
