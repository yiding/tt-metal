# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of moe_route's multi-core form (N40): the core count rule, the CB table against kernels/cbs.h,
the per-core L1 budget, and a host model of the scan + merge (the kernels' topk_scan / topk_merge) against one scan
over all experts on tied and random keys (imports ttnn; opens no device)."""

import os
import re
import struct

import pytest

ttnn = pytest.importorskip("ttnn")
torch = pytest.importorskip("torch")

from models.demos.blackhole.nc95.tt.fused import moe_route as MR  # noqa: E402

KDIR = os.path.join(os.path.dirname(MR.__file__), "kernels")


def _cbs_h():
    text = open(os.path.join(KDIR, "cbs.h")).read()
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"constexpr uint32_t (\w+) = (\d+);", text)}


def test_core_count_rule():
    assert MR.mc_cores(16, 16) == 16
    assert MR.mc_cores(16, 12) == 8
    assert MR.mc_cores(16, 5) == 4
    assert MR.mc_cores(16, 1) == 1
    assert MR.mc_cores(16, 64) == 16  # never more cores than expert tiles
    assert MR.mc_cores(16) == MR.mc_cores(16, MR.CORES)


def test_cb_table_matches_header():
    h = _cbs_h()
    assert h["list_page_bytes"] == MR.LIST_PAGE
    names = {"cb_lg": 0, "cb_bias": 1, "cb_sc": 2, "cb_keys": 3, "cb_mask": 4, "cb_w": 5, "cb_one": 6, "cb_rh": 7,
             "cb_rl": 8, "cb_rsf": 9, "cb_ids": 10, "cb_ws": 11, "cb_off": 12, "cb_keys2": 13, "cb_wu": 14,
             "cb_wall": 17, "cb_lists": 18, "cb_thr": 19, "cb_g": 20, "cb_gw": 21}
    for n, i in names.items():
        assert h[n] == i, n
    for T in (1, 3, 6, 16):
        WST = (T * 10 + 31) // 32
        for dense in (False, True):
            t = MR.mc_cb_table(T, 16, 1, 16, WST, dense)
            idx = [e[0] for e in t]
            assert len(idx) == len(set(idx))
            assert (5 in idx) == dense
            # the fp32 CBs the compute unpacks to DST exactly: the single form's plus wall and the gathered tile
            assert {h["cb_wall"], h["cb_g"]} <= set(MR.MC_UNPACK_FP32)
            assert 2 * T * 10 * 4 <= MR.LIST_PAGE


def test_l1_per_core():
    # every core holds the whole table; stay well below the single-core form's 448 KB of ET-sized CBs
    for C in (2, 4, 8, 16):
        G = 16 // C
        total = sum(b * n for _i, _d, b, n in MR.mc_cb_table(16, 16, G, C, 5, True))
        assert total <= (256 if C >= 8 else 512) * 1024, (C, total)


def _sortable(x: float) -> int:
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    return (~b & 0xFFFFFFFF) if b & 0x80000000 else (b | 0x80000000)


def _scan(keys, i0, i1, k):
    """topk_scan (topk_scan.h) of one row: ids i0..i1-1 in order, ties to the lower id."""
    tk, ti = [], []
    for i in range(i0, i1):
        v = keys[i]
        if len(tk) == k and v <= tk[-1]:
            continue
        p = len(tk) if len(tk) < k else k - 1
        if len(tk) < k:
            tk.append(0)
            ti.append(0)
        while p > 0 and tk[p - 1] < v:
            tk[p], ti[p] = tk[p - 1], ti[p - 1]
            p -= 1
        tk[p], ti[p] = v, i
    return tk, ti


def _merge(lists, k):
    """topk_merge (topk_scan.h): the largest head, equal keys to the lowest list."""
    head = [0] * len(lists)
    out = []
    for _ in range(k):
        best = None
        for c, (tk, _ti) in enumerate(lists):
            if head[c] < k and (best is None or tk[head[c]] > lists[best][0][head[best]]):
                best = c
        out.append((lists[best][0][head[best]], lists[best][1][head[best]]))
        head[best] += 1
    return [v for v, _ in out], [i for _, i in out]


@pytest.mark.parametrize("C", [2, 4, 8, 16])
@pytest.mark.parametrize("kind", ["random", "tied", "quant"])
def test_scan_merge_equals_one_scan(C, kind):
    g = torch.Generator().manual_seed(C * 7 + len(kind))
    k, EA = 10, 512
    for _ in range(20):
        if kind == "random":
            x = torch.randn(EA, generator=g)
        elif kind == "tied":
            x = torch.zeros(EA)
        else:
            x = (torch.randn(EA, generator=g) * 2).round() / 4
        keys = [_sortable(float(v)) for v in x]
        ref = _scan(keys, 0, EA, k)
        per = EA // C
        lists = [_scan(keys, c * per, (c + 1) * per, k) for c in range(C)]
        assert _merge(lists, k) == ref
