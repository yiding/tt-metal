# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build the nc95 keyed device-weight cache (host-only; never opens a device).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so PYTHONPATH=$PWD TT_METAL_HOME=/data/tt-metal \
        nice python models/demos/blackhole/nc95/tools/n3_convert.py --tp 2 [--only L5.moe L0.gdp] [--workers 4]

With --experts bf8 it makes only the trunk's experts, for NC95_EXPERT_FORMAT=bf8, in a directory of their own (96 GB). The expert cache
also needs their banked images: python -m models.demos.blackhole.nc95.tt.banked_host --format bf8 --layers L5 ...
"""

import argparse
import json
import os
import time

from models.demos.blackhole.nc95 import config as C
from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import weights as W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--experts", choices=tuple(C.EXPERT_BITS), default="bf4", help="the format of the trunk's experts")
    a = ap.parse_args()
    if not os.environ.get("TT_METAL_SIMULATOR"):
        raise SystemExit("set TT_METAL_SIMULATOR (host-only conversion; never open the cards for this)")
    t0 = time.time()
    l0 = load_avg()
    cache = W.convert(a.tp, a.workers, a.only, a.experts)
    print(json.dumps({"cache": cache, "key": os.path.basename(cache), "wall_s": round(time.time() - t0, 1),
                      "load_start": l0, "load_end": load_avg()}))


if __name__ == "__main__":
    main()
