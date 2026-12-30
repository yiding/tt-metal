# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 target run (coordinator 12-25, after T1 stopped in its open): the serving open of the target configuration
with N52's record at open ON (NC95_TRACE_RESIDENT=1, NC95_DSA_RT_WIDTH=2: one key class per decoder, recorded at
its top position) against a REAL SharedBlockPool at the target sizes (2048-row blocks, the pool of
tools/nc95_vllm_core.shared_pool_plan for 4 streams at NC95_KV_POOL_TOKENS=524288, 262,144 rows per lane), with the
backend's record plan for packed lanes (lane 0's SpecDecoder, lanes 1-3's chain units, a LaneSpecDecoder per live
count 2..4). Every row a warm pass or a recorded step touches must have a block and the pool must hold out: T1's
open failed here (`lane 0 rows 262145 past its 262144`: the record step at smax - R grows the lane by
spec_rows_ahead(k) past lane_rows; with 4 lanes at their top positions the pool would also run dry). The fakes are
test_n54_open_warm_no_device's (each grows the pool as the real call does)."""

import pytest

from models.demos.blackhole.nc95.tests import test_n54_open_warm_no_device as OW
from models.demos.blackhole.nc95.tests import test_n54_shared_wiring_no_device as W
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt import paged_pool as S

LANES, K, POOL = 4, 2, 524_288


def _target(monkeypatch):
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder

    plan = core.shared_pool_plan(core.default_max_model_len(POOL, LANES, K), LANES, K, None, POOL)
    rows = plan["lane_rows"]
    monkeypatch.setattr(OW, "MAX_CTX", rows)
    monkeypatch.setattr(W, "BS", S.BLOCK_ROWS if hasattr(S, "BLOCK_ROWS") else core.POOL_BLOCK_ROWS)
    m = W.device(monkeypatch, blocks=plan["blocks"], lanes=LANES, max_ctx=rows)
    m.draft_head = "placed"  # no weights here (tests/test_draft_head_no_device.py)
    # OW._model with this device (it builds W.device itself: rebuild its fakes on ours)
    monkeypatch.setattr(W, "device", lambda mp, blocks, lanes, max_ctx: m)
    m2, cover = OW._model(monkeypatch, plan["blocks"])
    assert m2 is m
    monkeypatch.setattr(RS, "RESIDENT", True)  # (OW turns it off; the record at open is what this checks)
    monkeypatch.setattr(D, "RT_WIDTH", 2)
    monkeypatch.setattr(D, "SELECT", True, raising=False)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (0.0, 192.0))
    monkeypatch.setattr(RS, "table_offset", lambda mesh: 0)
    monkeypatch.setattr(RS, "snapshot", lambda mesh: {})
    monkeypatch.setattr(SV, "_g0", lambda m: None)
    states = W.states
    monkeypatch.setattr(W, "states", lambda m, n=LANES: states(m, n))  # (OW._states makes W.states' default 2)
    sts = OW._states(m)
    assert [st["lane"] for st in sts] == list(range(LANES))
    decs = OW._decoders(m, cover, sts)  # SpecDecoder per lane + the all-lanes LaneSpecDecoder (fakes that grow)
    for d in decs:
        d.traces = {}
    multi = decs[-1]
    multis = []
    for n in range(2, LANES):  # the packed live counts' lanes decoders (lanes 0..n-1)
        d = object.__new__(LaneSpecDecoder)
        d.smax, d.R, d.k, d.B, d.dev, d.use_trace, d.traces = rows, K + 1, K, n, True, True, {}
        ahead = S.spec_rows_ahead(K)

        def lstep(toks, drafts, ps, params=None, n=n):
            for st, p in zip(sts[:n], ps):
                m.kv_grow(st, int(p) + ahead)
                cover(st, min(int(p) + ahead, rows), "lanes_step")
            return None, drafts

        d.step = lstep
        multis.append(d)
    one = decs[:LANES]
    record = [one[0], *[(d, "chain") for d in one[1:]], *multis, multi]  # tools/nc95_vllm: the packed record plan
    return m, sts, one, multis + [multi], record, plan, cover, SimpleNamespace(SV=SV, RS=RS)


def test_target_open_records_within_the_lane_and_the_pool(monkeypatch):
    m, sts, one, multis, record, plan, cover, mods = _target(monkeypatch)
    pool = m._pools.pool
    assert pool.lane_rows == plan["lane_rows"] == 262_144 and (pool.nblocks - 1) * pool.bs == POOL
    decs = [one[0], *multis, *[d for d in one[1:]]]
    info = mods.SV.open_serving(m, sts, decs, seg=8192, sampled=True, forbid=True, record=record, swaps=False)  # (the swap warm needs real states; not this check)
    assert set(info["record"]) and all("skipped" not in v for v in info["record"].values()), info["record"]
    assert max(e for w, _, e in cover.seen if w in ("spec_step", "lanes_step")) <= pool.lane_rows
    assert pool.lanes == {} and sorted(pool.free) == list(range(1, pool.nblocks))  # served from an empty pool
    pool.check()
