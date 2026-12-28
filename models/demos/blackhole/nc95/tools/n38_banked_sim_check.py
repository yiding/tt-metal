# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 (S3 open item, run at S2): tt/banked_host.banked_image of the interleaved tensorbin bytes == the bytes of a real
bank buffer written by tt/fused/xlayout.relayout (one device; simulator or card).

Per case (the nc95 w1 / w2 unit shapes, a few experts): a random bfp4_b [1, E, K, N] tensor is dumped as a host
tensorbin (the weight cache's form: tiles in row-major order per expert) and uploaded; xlayout.relayout writes its bank
buffer; the buffer is read back to the host and dumped. Its data region (tiles of the [1, 1, 32, 32 * tiles] shard
tensor in width order = bank 0's tiles, bank 1's, ...) must equal banked_image(source bytes).reshape(-1) byte for
byte; and interleaved_from_image of it must give the source bytes back.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n38_banked_sim_check.py
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from models.demos.blackhole.nc95.tt import banked_host as BH
from models.demos.blackhole.nc95.tt import runtime as R


def tensorbin_bytes(path: Path) -> np.ndarray:
    from models.demos.blackhole.qwen38_flash_next.cpu.cache_format import read_tensorbin_header

    h = read_tensorbin_header(path)
    assert len(h.shards) == 1, h.shards
    s = h.shards[0]
    return np.fromfile(path, np.uint8)[s.offset : s.offset + s.size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    E = a.experts
    cases = [("w1", 768, 2048, 1, 1), ("w2", 2048, 768, 1, 2)]  # nc95's half experts: w1 one-column units, w2 (column, k quarter)
    ok, res = True, []
    tmp = Path(tempfile.mkdtemp(prefix="n38_banked_"))
    try:
        for name, K, N, bw, ks in cases:
            wh = torch.randn(1, E, K, N, generator=torch.Generator().manual_seed(7))
            host = ttnn.from_torch(wh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(str(tmp / f"{name}.src.tensorbin"), host)
            src = tensorbin_bytes(tmp / f"{name}.src.tensorbin")
            w = ttnn.from_torch(wh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
            wb, lay = XL.relayout(w, bw, ks, 0, cores=16)
            ttnn.dump_tensor(str(tmp / f"{name}.bank.tensorbin"), ttnn.from_device(wb))
            got = tensorbin_bytes(tmp / f"{name}.bank.tensorbin")
            blay = BH.Layout(lay.E, lay.KT, lay.NT, lay.BW, lay.KS, lay.order)
            img = BH.banked_image(src, blay)
            r_ = {"case": name, "E": E, "layout": str(lay), "src_bytes": int(src.size), "bank_bytes": int(got.size),
                  "image_bytes": int(img.size)}
            r_["image_equal"] = bool(got.size == img.size and np.array_equal(got, img.reshape(-1)))
            r_["inverse_equal"] = bool(np.array_equal(BH.interleaved_from_image(img, blay), src))
            if r_["image_equal"] and lay.U % 8 == 0:  # one expert's runs (the stager's copies) are its bytes
                e = E - 1
                runs = BH.expert_runs(blay, e)
                r_["expert_runs_equal"] = bool(all(
                    np.array_equal(got.reshape(8, -1)[b, off : off + size], img[b, off : off + size]) for b, off, size in runs))
            good = r_["image_equal"] and r_["inverse_equal"] and r_.get("expert_runs_equal", True)
            r_["ok"] = good
            ok &= good
            print(json.dumps(r_), flush=True)
            res.append(r_)
            ttnn.deallocate(w)
            ttnn.deallocate(wb)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
