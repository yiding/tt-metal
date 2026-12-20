# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP12: profiler zone source-location hash collision check for a run workspace (N29 q3 lesson: kernel paths resolve
from the run workspace, so its name enters the 16-bit zone hashes; one bad name made ReadDeviceProfiler throw
"Source location hashes are colliding").

Collects the zone strings logged by earlier profiles (`<profdir>/.logs/{new_,}zone_src_locations.log`), rewrites
every `/data/q38fn-ws/<ws>/` prefix to the candidate workspace, adds the strings of extra logs as they are (e.g. a
simulator profile of new zones from the candidate itself), and reports colliding hashes (tt_metal profiler.cpp
hash16CT: FNV-1a 32 folded to 16 bits).

    python models/demos/blackhole/nc95/tools/dp12_zonehash.py --ws /data/q38fn-ws/nc95-dp12 \
        --logs /data/q38fn-ws/validation/nc95-n30/s3_profdir_copy ... --extra <sim profdir>
"""

import argparse
import re
import sys
from pathlib import Path

DELIM = "'#pragma message: "


def hash16(s: str) -> int:
    h = 2166136261
    for b in s.encode():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return ((h & 0xFFFF) ^ (h >> 16)) & 0xFFFF


def zones(profdir: Path):
    out = set()
    for name in ("zone_src_locations.log", "new_zone_src_locations.log"):
        p = profdir / ".logs" / name
        if not p.exists():
            continue
        for line in p.read_text(errors="replace").splitlines():
            i = line.find(DELIM)
            if i >= 0:
                out.add(line[i + len(DELIM):-1])  # profiler.cpp: drop the closing quote
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True, help="candidate run workspace root")
    ap.add_argument("--logs", nargs="+", required=True, help="profile dirs whose zone strings get the ws rewrite")
    ap.add_argument("--extra", nargs="*", default=[], help="profile dirs whose zone strings are used as they are")
    a = ap.parse_args()
    ws = a.ws.rstrip("/") + "/"
    pat = re.compile(r"/data/q38fn-ws/[^/]+/")
    strs = set()
    for d in a.logs:
        strs |= {pat.sub(ws, s) for s in zones(Path(d))}
    for d in a.extra:
        strs |= zones(Path(d))
    by = {}
    for s in strs:
        by.setdefault(hash16(s), []).append(s)
    bad = {h: v for h, v in by.items() if len(v) > 1}
    print(f"ws {ws}: {len(strs)} zone strings, {len(by)} hashes, {len(bad)} collisions")
    for h, v in bad.items():
        print(f"  {h:#06x}: " + " | ".join(v))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
