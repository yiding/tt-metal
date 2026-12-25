# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_write``'s other forms (``QWEN38_GR_WRITE_PACKED``: the packed form, the short injection read) against the
default program on the 32-row tile under ``fp.live_rows_hint(R)``, bitwise, one process, TP2:

- ``zero`` padding, as the MTP verify / batch passes have it (block and residual 0 past R; the injection 1 to row 7 and
  0 after it, as the hinted gr_read leaves it): both forms equal in all 32 rows;
- ``any`` bits in the live rows over zero padding: equal in all rows, except where the product is NaN for the packed
  form (it adds the product from DST, the default program packs it to L1 first). The upload flushes denormals and turns
  every NaN into one pattern, so of the special values infinities, that NaN and overflowing products reach the program;
- ``stale`` (random) padding, which the packed form does not claim to pass on: the short read equal in all rows, the
  packed form in the live rows, with 0 in rows 16..31.

Every program first runs on other operands, so the cores' buffers hold stale values.

Run (simulator x2 or hardware under /data/tools/tt-hw), either model's dims (``QWEN38_MODEL``):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_write_packed_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_device import upload
from models.demos.blackhole.qwen38_flash_next.ttnn import gr
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_write as w
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or TP_SIZE != 2,
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x 2 mesh",
)

LIVE = (1, 4, 5, 8, 9, 10, 13, 15, 16)
SHAPES = {
    "block": (1, 1, 32, gr.HIDDEN_SIZE),
    "residual": (1, gr.RESIDUAL_BRANCHES, 32, gr.HIDDEN_SIZE),
    "injection": (1, 1, 32, gr.RESIDUAL_BRANCHES),
}


def operands(kind, live, seed):
    rng = torch.Generator().manual_seed(seed)
    host = {n: torch.randn(s, generator=rng).to(torch.bfloat16) for n, s in SHAPES.items()}
    host["injection"] = (2 * torch.sigmoid(host["injection"].float())).to(torch.bfloat16)
    host["block"][..., 7:9] = 0
    host["residual"][..., 40:42] = 0
    host["block"][..., 100:110] *= 1e30
    host["residual"][..., 200:300] *= 1e-30
    if kind == "any":
        for n, s in SHAPES.items():
            host[n] = torch.randint(-(2**15), 2**15, s, generator=rng, dtype=torch.int16).view(torch.bfloat16)
    if kind != "stale":
        host["block"][..., live:, :] = 0
        host["residual"][..., live:, :] = 0
        host["injection"][..., live:, :] = 0
        host["injection"][..., live : max(live, 8), :] = 1
    return host


def place(mesh, host):
    return [
        upload(mesh, host["block"], ttnn.bfloat16, shard_dim=3),
        upload(mesh, host["residual"], ttnn.bfloat16, shard_dim=3),
        upload(mesh, host["injection"], ttnn.bfloat16),
    ]


def bits(tensor):
    return torch.cat(download_shards(tensor), dim=-1).view(torch.int16)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("kind", ["zero", "any", "stale"])
def test_gr_write_forms_bitwise_the_default_program(mesh_device, monkeypatch, kind):
    lives = [int(v) for v in os.environ.get("GR_WRITE_LIVE", "").split()] or LIVE
    for live in lives:
        host = operands(kind, live, 9100 + live)
        product_nan = (host["block"].float() * host["injection"].float()[0, 0].T[None, :, :, None]).isnan()
        ours, other = place(mesh_device, host), place(mesh_device, operands("zero", live, 9200 + live))
        got = {}
        for switch, form in (("0", w.PLAIN), ("1", w.PACKED), ("injection", w.INJECTION)):
            monkeypatch.setenv(w.PACKED_ENV, switch)
            with fp.live_rows_hint(live):
                assert w.form_of(ours[1]) == form
                for output in (w.gr_write(*other), w.gr_write(*ours)):
                    got[form] = bits(output)
                    ttnn.deallocate(output)
        want = got[w.PLAIN]
        differ = {form: got[form] != want for form in (w.PACKED, w.INJECTION)}
        counts = {f: (int(d[..., :live, :].sum()), int(d[..., live:, :].sum())) for f, d in differ.items()}
        nans = int((differ[w.PACKED] & product_nan).sum())
        if kind == "any":
            sent = host["block"].view(torch.int16)
            print(f"GRW operands: {int((bits(ours[0]) != sent).sum())} block bits changed by the upload, "
                  f"{int(host['block'].isnan().sum())} NaN there, {int(product_nan.sum())} NaN products")  # fmt: skip
        print(f"GRW {kind} live {live}: differ (live, padding) {counts}, of the packed form's {nans} at NaN products; "
              f"nonzero padding of the default {int((want[..., live:, :] != 0).sum())}")  # fmt: skip
        for tensor in ours + other:
            ttnn.deallocate(tensor)
        assert counts[w.INJECTION] == (0, 0), (kind, live)
        assert not (differ[w.PACKED] & ~product_nan)[..., :live, :].any(), (kind, live)
        assert not got[w.PACKED][..., 16:, :].any(), (kind, live)
        if kind == "stale":
            assert (want[..., 16:, :] != 0).any(), "the default program passes stale padding on"
        else:
            assert counts[w.PACKED][1] == 0, (kind, live)
            assert not want[..., live:, :].any(), (kind, live)
