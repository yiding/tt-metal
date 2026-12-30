# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 S3 check: tt/fused/xcache (banked host twins, the slot copy program) on one device (simulator or card).

Per nc95 matrix (w1, w2: half of the hidden columns, a few experts):
  * a twin's host bytes (random) written whole, read back: equal (the host twin's byte order is the bank buffer's);
  * slot uploads: staging positions (twins of two half experts, as the manager's) written, copied into chosen slots of a K-slot
    tensor with one SlotCopier program; the K-slot tensor read back == banked_host.put_expert of the same runs into the host image,
    the untouched slots unchanged;
  * the reverse copy (slot -> staging position, the assert-mode read-back) returns the slot's runs;
  * a second copy with other items through the same program (the work list rewritten; no new program).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n38_xcache_sim_check.py
"""

import argparse
import json
import sys

import numpy as np

from models.demos.blackhole.nc95.tt import banked_host as BH
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=5)
    ap.add_argument("--format", choices=["bf4", "bf8"], default="bf4", help="of the experts' weights")
    ap.add_argument("--staged", type=int, default=3, help="experts of the first copy")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    rng = np.random.default_rng(5)
    res = []
    entries = []
    try:
        lays = {k: BH.half_layout(k, a.slots, {"bf4": 4, "bf8": 8}[a.format]) for k in ("w1", "w2")}
        run = XC.expert_run(XL.Layout(**{f: getattr(lays["w1"], f) for f in ("E", "KT", "NT", "BW", "KS", "order", "bits")}))
        copier = XC.SlotCopier(mesh, 1, run, capacity=2 * a.staged)
        for kind, blay in lays.items():
            lay = XL.Layout(blay.E, blay.KT, blay.NT, blay.BW, blay.KS, blay.order, blay.bits)
            r = {"case": kind, "slots": a.slots, "run": run}
            slots = XC.banked_twin(mesh, 1, lay)
            img = rng.integers(0, 256, size=(8, blay.bank_bytes), dtype=np.uint8)
            slots.views[0][:] = img.reshape(-1)
            slots.write()
            back = XC._writable(ttnn.from_device(slots.banked.t), 0)
            r["twin_roundtrip"] = bool(np.array_equal(back, img.reshape(-1)))
            slay = blay.with_experts(2)
            stage = []
            ref = img.copy()
            for j in range(-(-a.staged // 2)):
                t = XC.banked_twin(mesh, 1, XL.Layout(2, lay.KT, lay.NT, lay.BW, lay.KS, lay.order, lay.bits))
                t.views[0][:] = rng.integers(0, 256, size=t.views[0].size, dtype=np.uint8)
                t.write()
                stage.append(t)
            copier.know([t.banked for t in stage], [slots.banked])
            # copy 1: positions 0..staged-1 -> slots 1, 3, 0 ...; copy 2: position 0 -> the last slot
            targets = [(2 * j + 1) % a.slots for j in range(a.staged)]
            n1 = copier.copy([(stage[j // 2].banked, j % 2, slots.banked, targets[j]) for j in range(a.staged)])
            for j in range(a.staged):
                BH.put_expert(ref, blay, targets[j], BH.expert_bytes(stage[j // 2].views[0].reshape(8, -1), slay, j % 2))
            got = XC._writable(ttnn.from_device(slots.banked.t), 0).reshape(8, -1)
            r["copy1_equal"] = bool(n1 == a.staged and np.array_equal(got, ref))
            entries.append(mesh.num_program_cache_entries())
            last = a.slots - 1
            copier.copy([(stage[0].banked, 0, slots.banked, last)])
            BH.put_expert(ref, blay, last, BH.expert_bytes(stage[0].views[0].reshape(8, -1), slay, 0))
            got = XC._writable(ttnn.from_device(slots.banked.t), 0).reshape(8, -1)
            r["copy2_equal"] = bool(np.array_equal(got, ref))
            # reverse: slot 2 -> the last place (the assert-mode read-back)
            copier.copy([(slots.banked, 2, stage[-1].banked, 1)])
            gotp = XC._writable(ttnn.from_device(stage[-1].banked.t), 0).reshape(8, -1)
            r["reverse_equal"] = bool(np.array_equal(BH.expert_bytes(gotp, slay, 1), BH.expert_bytes(ref, blay, 2)))
            r["copies"] = copier.copies
            entries.append(mesh.num_program_cache_entries())
            r["no_new_programs"] = len(set(entries)) == 1  # every copy replays the first copy's program
            r["ok"] = all(v for k, v in r.items() if isinstance(v, bool))
            print(json.dumps(r), flush=True)
            res.append(r)
            for t in stage + [slots]:
                t.deallocate()
        copier.close()
    finally:
        R.close_mesh(mesh)
    ok = bool(res) and all(r["ok"] for r in res)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
