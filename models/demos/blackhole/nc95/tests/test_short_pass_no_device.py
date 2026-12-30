# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The short way of a prompt pass (tt/short_pass.py) without a device: which passes take it, what the host reads and writes, and in which order."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import ttnn

from models.demos.blackhole.nc95.tt import short_pass as SP
from models.demos.blackhole.nc95.tt.model import plan_continue, prefill_forms

SEG = 8192
FORMS = prefill_forms(SEG)


def path(**kw):
    return SimpleNamespace(**(dict(manager=SimpleNamespace(masks_pending=False), cpu=object(), recorder=SimpleNamespace(capturing=False), table="table") | kw))


def short(p=None, limit=SP.LIMIT):
    s = SP.ShortPass(p or path())
    s.limit = limit
    s.forms = dict.fromkeys(SP.forms_for(limit, FORMS))
    return s


def test_every_pass_up_to_the_limit_has_a_form_with_buffers():
    assert SP.forms_for(512, FORMS) == (32, 64, 128, 256, 512, 768) and SP.forms_for(0, FORMS) == () and SP.forms_for(20, FORMS) == (32, 64)
    for limit in (1, 32, 200, 500, 512):
        forms = SP.forms_for(limit, FORMS)
        for start in (0, 1, 31, 32, 8160, 8191):
            for n in range(1, limit + 1):
                for a, f, k, F in plan_continue(start + n, start, SEG, 1 << 17, FORMS):
                    assert k > limit or F in forms, (limit, start, n, F)


def test_the_sum_of_the_new_rows_decides():
    s = short()
    assert s.begin([(128, 0, 100)]) and s.on and s.passes == 1
    assert s.begin([(768, 31, 512)]) and not s.begin([(768, 30, 513)]) and not s.on
    assert s.begin([(256, 5, 200), (256, 0, 200), (128, 0, 112)]) and not s.begin([(256, 5, 200), (256, 0, 200), (128, 0, 113)])
    assert not s.begin([(1024, 0, 500)])  # no buffers
    assert s.passes == 3
    assert not short(limit=0).begin([(32, 0, 1)])


@pytest.mark.parametrize("kw", [dict(manager=None), dict(cpu=None), dict(recorder=SimpleNamespace(capturing=True))])
def test_a_check_without_its_parts_takes_the_long_way(kw):
    assert not short(path(**kw)).begin([(32, 0, 20)])


def test_no_pass_between_a_step_and_its_switch():
    s = short(path(manager=SimpleNamespace(masks_pending=True)))
    with pytest.raises(RuntimeError, match="before the last step"):
        s.layer(SimpleNamespace(cache_row=0), 0, 20, 32)


def test_the_host_picks_ids_and_weights_from_the_tiles():
    from models.demos.blackhole.nc95.tt.cache_path import _shards

    rng = np.random.default_rng(1)
    for F in (32, 96, 256):
        ids = np.stack([rng.permutation(512)[:10] for _ in range(F)])
        weights = rng.random((F, 512), np.float32)
        host = lambda x, dtype: _shards(ttnn.from_torch(torch.from_numpy(x).view(1, 1, F, -1), dtype=dtype, layout=ttnn.TILE_LAYOUT))[0][1]  # noqa: E731
        raw = host(ids.astype(np.int32), ttnn.uint32).view(torch.int32).numpy(), host(weights, ttnn.float32).view(torch.float32).numpy()
        for n in (1, 17, F):
            got = SP.slot_ids(raw[0], n, 10)
            assert (got == ids[:n]).all()
            assert (SP.slot_weights(raw[1], got, 512) == np.take_along_axis(weights[:n], ids[:n], 1)).all()


def test_rows_that_the_next_sum_does_not_write_are_zero():
    f = object.__new__(SP.Form)
    f.rows, f.used = torch.zeros(64, 4), (0, 0)
    rng = np.random.default_rng(2)
    for _ in range(300):
        a = int(rng.integers(0, 32))
        n = int(rng.integers(a + 1, 65))
        f.clear(a, n)
        f.rows[a:n] = 7.0
        assert (f.rows[:a] == 0).all() and (f.rows[n:] == 0).all() and (f.rows[a:n] == 7).all()


@pytest.mark.parametrize("cq", [0, 1])
def test_the_order_of_a_layer(monkeypatch, cq):
    """read behind what is computed, on the second queue; the cards get their other work before the host waits; the missed experts of the new rows only"""
    log, F, a, n = [], 32, 3, 9
    monkeypatch.setattr(SP, "ttnn", SimpleNamespace(
        record_event=lambda mesh, cq_id: log.append(f"event {cq_id}") or cq_id, wait_for_event=lambda cq, e: log.append(f"{cq} waits for {e}"),
        copy_device_to_host_tensor=lambda x, host, blocking, cq_id: log.append(f"read {x} {cq_id}") or blocking and 1 / 0,
        event_synchronize=lambda e: log.append(f"arrived {e}"), copy_host_to_device_tensor=lambda x, to, cq_id, blocking: log.append(f"write {to} {cq_id}") or blocking and 1 / 0))
    ids = np.arange(F * 10).reshape(F, 10) % 512
    raw_ids, raw_w = np.zeros((1, 4, 16, 16), np.int32), np.zeros((16, 4, 16, 16), np.float32)
    raw_ids[0, 0, :, :10], raw_ids[0, 2, :, :10] = ids[:16], ids[16:]
    f = object.__new__(SP.Form)
    f.__dict__.update(F=F, k=10, latent=768, experts=512, used=(0, 0), out="rows", image="image", rows=torch.zeros(F, 768), host=["h"] * 3, ids=raw_ids.reshape(-1), weights=raw_w.reshape(-1),
                      lat=torch.arange(F).view(F, 1).expand(F, 768).to(torch.bfloat16).contiguous())

    def routed(layer, lat, got, weights, miss, out):
        assert layer == 13 and lat.shape == (n - a, 768) and lat[0, 0] == a and (got.numpy() == ids[a:n]).all() and (miss.numpy() == (ids[a:n] % 2 == 1)).all()
        log.append("cpu")
        out.fill_(1.0)
    p = path(manager=SimpleNamespace(masks_pending=False, misses=lambda layer, x: x % 2 == 1), cpu=SimpleNamespace(routed=routed), mesh="mesh", replayer=SimpleNamespace(read_cq_id=cq))
    s = SP.ShortPass(p)
    s.forms[F] = f
    layer = s.layer(SimpleNamespace(cache_layer=13, cache_row=4), a, n, F)
    layer.beside = lambda: log.append("beside")
    assert (layer.table, layer.entry, layer.host) == ("table", 4, "rows")
    layer.start("idx", "routing", "lat")
    layer.finish()
    first = ["event 0", "1 waits for 0"] if cq else []
    assert log == [*first, f"read idx {cq}", f"read routing {cq}", f"read lat {cq}", f"event {cq}", "beside", f"arrived {cq}", "cpu", "write rows 0"]
    assert (f.rows[a:n] == 1).all() and not f.rows[:a].any() and not f.rows[n:].any() and (s.pairs, s.missed) == (60, 30)
