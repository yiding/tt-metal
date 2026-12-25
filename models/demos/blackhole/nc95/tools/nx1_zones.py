# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""NX1: stage tables of the never-zoned decode programs from one in-model profile (tools/dp14_profile --mode prof with
NC95_RESID_ZONES=1, NC95_GDP_ZONES=1, NC95_SAMPLE_ZONES=1).

Families (zone name prefix):
  rs-  the fused residual-stream program (tt/fused/resid run: kernels/resid_zone.h; reader, writer, compute)
  g-   gdp_step (compute: DP12's zones; reader / writer: NX1's g-rd-* / g-wr-*), including the lanes form (B > 1)
  s-   head_sample's writer (I3's zones + NX1's s-all, s-lwait, s-mwait)

  extract  --prof p.json --csv <profdir>/.logs/profile_log_device.csv --out zones.csv
           Each measured step of p.json carries `csv` = the device CSV's byte range its read appended (dp14_profile)
           and `base_ids` (each program's runtime id >> 10, in the order of its `programs`). Keeps the zone rows of the
           three families, tagged with point and step.
  parse    --prof p.json --zones zones.csv [--out t.json]
           Joins every zone instance to its program (chip, run host ID >> 10 -> the step's program -> label, cores).
           Per point and program kind (resid: unit, cores, write, reads, fold; gdp: unit, lanes, rows; sampler: unit,
           cores, rows): per RISC and zone, the median per core-program of the zone's total time (us), its count and
           its median end offset from the program's own start (the "-all" zone), and the median of the slowest core's
           "-all" per program. States are named as measured: "rs-c-in" is the compute waiting for the reader's one
           read barrier, which brings S, y (the block output) and the norm weights together: waiting for both inputs,
           not for the first one listed.
           Checks (any failure: "complete": false): every START paired; every program instance of a family has its
           "-all" zone on as many cores as the program has, on every zoned RISC; no core-program at the 250-marker
           limit; every program of the step whose label belongs to a zoned family has zones.
  hash     --ws <run workspace> [--logs <profile dirs>]
           The 16-bit zone hash collision check (dp12_zonehash) over earlier profiles' zone strings rewritten to the run
           workspace plus the strings of every zone macro in the zoned kernels (name, file, line), as the device
           build will log them.
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import re
import statistics
import sys
from pathlib import Path

MHZ = 1350.0
DEVICE_ID_BITS = 10
MARKER_LIMIT = 250  # PROFILER_L1_OPTIONAL_MARKER_COUNT per RISC per program (2 markers per zone)
PREFIXES = ("rs-", "g-", "s-")
FAMILY = {"rs-": "resid", "g-": "gdp", "s-": "sampler"}
# the RISCs a family's "-all" zones must cover (head_sample: writer only)
RISCS = {"resid": ("BRISC", "NCRISC", "TRISC_0", "TRISC_1"), "gdp": ("BRISC", "NCRISC", "TRISC_0", "TRISC_1"),
         "sampler": ("BRISC",)}
ALL = {"resid": {"BRISC": "rs-wr-all", "NCRISC": "rs-rd-all", "TRISC_0": "rs-c-all", "TRISC_1": "rs-c-all"},
       "gdp": {"BRISC": "g-wr-all", "NCRISC": "g-rd-all", "TRISC_0": "g-all", "TRISC_1": "g-all"},
       "sampler": {"BRISC": "s-all"}}
NDIR = Path(__file__).resolve().parents[1]
ZONED_KERNELS = ["tt/fused/resid/kernels/reader.cpp", "tt/fused/resid/kernels/writer.cpp",
                 "tt/fused/resid/kernels/compute.cpp", "tt/fused/gdp_step/kernels/reader.cpp",
                 "tt/fused/gdp_step/kernels/writer.cpp", "tt/fused/gdp_step/kernels/compute.cpp",
                 "tt/fused/head_sample/kernels/writer.cpp"]
MACRO = re.compile(r'\b(?:QZONE|QZB|GZONE|GZB|SZONE|SZB)\("([^"]+)"\)|\b(?:RZ_WAIT|RZ_INFO)\("([^"]+)",')


def family(name: str):
    for p, f in FAMILY.items():
        if name.startswith(p):
            return f
    return None


# ------------------------------------------------------------------------------------------------ extract


def extract(prof: dict, csv_path: str, out_path: str) -> dict:
    n = 0
    with open(csv_path, "rb") as f, open(out_path, "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["point", "step", "chip", "x", "y", "risc", "time", "runid", "name", "type", "line", "data"])
        for pi, pt in enumerate(prof["points"]):
            for si, st in enumerate(pt["steps"]):
                a, b = st.get("csv") or (0, 0)
                f.seek(a)
                text = f.read(b - a).decode(errors="replace")
                for r in csv.reader(io.StringIO(text)):
                    if len(r) < 13 or not r[10].startswith(PREFIXES):
                        continue
                    w.writerow([pi, si, r[0], r[1], r[2], r[3], r[5], r[7], r[10], r[11], r[12], r[6]])
                    n += 1
    return {"rows": n}


# ------------------------------------------------------------------------------------------------ parse


def _instances(rows):
    """rows of one (point, step, chip, x, y, risc) -> ([instance], unpaired); an instance = one "-all" zone with its
    nested zones: {"fam", "runid", "start", "dur", "zones": {name: [(offset, dur)]}, "markers"}"""
    rows = sorted(rows, key=lambda r: r[0])
    out, stack, cur, bad = [], [], None, 0
    for t, name, typ, runid in rows:
        if typ == "ZONE_START":
            stack.append((name, t))
            if name.endswith("-all"):
                cur = {"fam": family(name), "runid": runid, "start": t, "zones": collections.defaultdict(list), "markers": 1}
            elif cur is not None:
                cur["markers"] += 1
        elif typ == "ZONE_END":
            if not stack or stack[-1][0] != name:
                bad += 1
                stack, cur = [], None
                continue
            _, t0 = stack.pop()
            if cur is None:
                continue
            cur["markers"] += 1
            if name.endswith("-all"):
                cur["dur"] = t - t0
                cur["zones"] = dict(cur["zones"])
                out.append(cur)
                cur = None
            else:
                cur["zones"][name].append((t0 - cur["start"], t - t0))
    return out, bad + len(stack)


def _kind(fam, label, insts, lane_cores):
    """the program kind of one program instance (its core-instances)"""
    unit = label[5] if label else "?"
    math = [i for i in insts if i["risc"] == "TRISC_1"] or insts
    cores = len({i["core"] for i in insts})
    if fam == "resid":
        z = math[0]["zones"]
        return (fam, unit, cores, int("rs-c-write" in z), len(z.get("rs-c-mix", [])), int("rs-c-fold" in z))
    if fam == "gdp":
        rows = len(math[0]["zones"].get("g-decay", []))
        return (fam, unit, cores // lane_cores if lane_cores else cores, rows)
    return (fam, unit, cores)


def parse(prof: dict, zone_rows, lane_cores_arg: int = 0) -> dict:
    labels = prof.get("labels") or []
    by = collections.defaultdict(list)  # (point, step, chip, x, y, risc) -> [(t, name, type, runid)]
    for r in zone_rows:
        by[(int(r["point"]), int(r["step"]), int(r["chip"]), int(r["x"]), int(r["y"]), r["risc"])].append(
            (int(r["time"]), r["name"], r["type"], int(r["runid"])))
    unpaired = 0
    progs = collections.defaultdict(list)  # (point, step, chip, base id, occurrence) -> [core-instance]
    for (pi, si, chip, x, y, risc), rows in by.items():
        insts, bad = _instances(rows)
        unpaired += bad
        seen = collections.Counter()
        for i in insts:
            base = i["runid"] >> DEVICE_ID_BITS
            k = (pi, si, chip, base, seen[base])
            seen[base] += 1
            i.update(core=(x, y), risc=risc)
            progs[k].append(i)
    out = {"points": [], "unpaired": unpaired, "complete": unpaired == 0}
    # one lane's gdp_step cores: the smallest gdp program of the whole profile (ctx:1 runs B = 1); --gdp-lane-cores
    # overrides it when every point is a lanes point
    lane_cores = lane_cores_arg or min((len({i["core"] for i in v}) for v in progs.values() if v[0]["fam"] == "gdp"),
                                       default=0)
    out["lane_cores_gdp"] = lane_cores
    for pi, pt in enumerate(prof["points"]):
        # program lookup per step: (chip, base id) -> [program rows]
        problems, kinds = collections.Counter(), collections.defaultdict(list)
        fam_sites = collections.defaultdict(set)
        for si, st in enumerate(pt["steps"]):
            plist = collections.defaultdict(list)
            for p, b in zip(st.get("programs", []), st.get("base_ids", [])):
                plist[(p[0], b)].append(p)
            seen_prog = set()
            for k, insts in progs.items():
                if k[0] != pi or k[1] != si:
                    continue
                fam = insts[0]["fam"]
                rows = plist.get((k[2], k[3]), [])
                p = rows[k[4]] if k[4] < len(rows) else None
                if p is None:
                    problems["zones without a program"] += 1
                    continue
                seen_prog.add((k[2], k[3], k[4]))
                label = labels[p[5]] if p[5] < len(labels) else None
                if label:
                    fam_sites[fam].add(label[2])
                for risc in RISCS[fam]:
                    n = len({i["core"] for i in insts if i["risc"] == risc})
                    if n != p[4]:
                        problems[f"{fam} {risc}: {n} of {p[4]} cores"] += 1
                if any(i["markers"] >= MARKER_LIMIT for i in insts):
                    problems["marker limit"] += 1
                kinds[_kind(fam, label, insts, lane_cores)].append((insts, p))
            # programs of a zoned family's sites without zones
            for (chip, b), rows in plist.items():
                for occ, p in enumerate(rows):
                    label = labels[p[5]] if p[5] < len(labels) else None
                    fam = next((f for f, s in fam_sites.items() if label and label[2] in s), None)
                    if fam and (chip, b, occ) not in seen_prog:
                        problems[f"{fam}: program without zones"] += 1
        rec = {"point": pt["point"], "problems": dict(problems), "kinds": []}
        if problems:
            out["complete"] = False
        for key, lst in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
            fam = key[0]
            spans = [(max(i["start"] + i["dur"] for i in insts) - min(i["start"] for i in insts)) / MHZ
                     for insts, _ in lst]
            kr = {"key": list(key), "programs": len(lst), "kernel_us": statistics.median(p[3] / 1e3 for _, p in lst),
                  "span_us": statistics.median(spans), "riscs": {}}
            for risc in RISCS[fam]:
                ci = [i for insts, _ in lst for i in insts if i["risc"] == risc]
                if not ci:
                    continue
                zs = {"all": {"med": statistics.median(i["dur"] for i in ci) / MHZ,
                              "max_core_med": statistics.median(max(i["dur"] for i in insts if i["risc"] == risc)
                                                                for insts, _ in lst if any(i["risc"] == risc for i in insts)) / MHZ}}
                names = sorted({z for i in ci for z in i["zones"]})
                for z in names:
                    tot = [sum(d for _, d in i["zones"].get(z, [])) / MHZ for i in ci]
                    ends = [max(o + d for o, d in i["zones"][z]) / MHZ for i in ci if z in i["zones"]]
                    cnt = [len(i["zones"].get(z, [])) for i in ci]
                    zs[z] = {"med": statistics.median(tot), "p90": sorted(tot)[int(0.9 * (len(tot) - 1))],
                             "calls": statistics.median(cnt), "end_med": statistics.median(ends)}
                kr["riscs"][risc] = zs
            rec["kinds"].append(kr)
        out["points"].append(rec)
    return out


def show(t: dict):
    print(f"unpaired {t['unpaired']}  complete {t['complete']}")
    for pt in t["points"]:
        print(f"\n== {pt['point']}  problems {pt['problems'] or 'none'}")
        for k in pt["kinds"]:
            print(f"  {k['key']}  programs {k['programs']}  kernel {k['kernel_us']:.2f} us  span {k['span_us']:.2f} us")
            for risc, zs in k["riscs"].items():
                body = "  ".join(f"{z}={v['med']:.2f}" + (f"x{v['calls']:g}" if v.get("calls", 1) not in (0, 1) else "")
                                 + (f"@{v['end_med']:.1f}" if "end_med" in v else "") for z, v in zs.items() if z != "all")
                print(f"    {risc:8s} all={zs['all']['med']:.2f} (slowest core {zs['all']['max_core_med']:.2f})  {body}")


# ------------------------------------------------------------------------------------------------ hash


def macro_strings(ws: str) -> set:
    """the zone strings the device build logs for every zone macro of the zoned kernels: "name,file,line,KERNEL_PROFILER"
    with the file under the run workspace"""
    out = set()
    rel = NDIR.relative_to(NDIR.parents[3])  # models/demos/blackhole/nc95
    for k in ZONED_KERNELS:
        src = (NDIR / k).read_text().splitlines()
        for n, line in enumerate(src, 1):
            if line.lstrip().startswith("#define"):
                continue
            for m in MACRO.finditer(line):
                out.add(f"{m.group(1) or m.group(2)},{ws.rstrip('/')}/{rel}/{k},{n},KERNEL_PROFILER")
    return out


def one_line_violations() -> list:
    """zone macro invocations split over lines (XI1: hash and name map take different __LINE__ values)"""
    bad = []
    for k in ZONED_KERNELS:
        for n, line in enumerate((NDIR / k).read_text().splitlines(), 1):
            if line.lstrip().startswith("#define"):
                continue
            for mac in ("QZONE(", "QZB(", "GZONE(", "GZB(", "SZONE(", "SZB(", "RZ_WAIT(", "RZ_INFO("):
                i = line.find(mac)
                if i >= 0 and ")" not in line[i:]:
                    bad.append((k, n, line.strip()))
    return bad


def hash_check(ws: str, logs) -> dict:
    from models.demos.blackhole.nc95.tools import dp12_zonehash as ZH

    pat = re.compile(r"/data/q38fn-ws/[^/]+/")
    wsn = ws.rstrip("/") + "/"
    strs = set()
    for d in logs or []:
        strs |= {pat.sub(wsn, s) for s in ZH.zones(Path(d))}
    new = macro_strings(ws)
    strs |= new
    by = collections.defaultdict(list)
    for s in strs:
        by[ZH.hash16(s)].append(s)
    bad = {h: v for h, v in by.items() if len(v) > 1}
    return {"strings": len(strs), "new": len(new), "collisions": {f"{h:#06x}": v for h, v in bad.items()}}


# ------------------------------------------------------------------------------------------------ rb1 gdp read groups

READ_GROUPS = ("g-rd-t1", "g-rd-t4", "g-rd-t2", "g-rd-t3")  # waited in this order (gdp_zone.h RZ_WAIT)
GROUP_NAMES = {"g-rd-t1": "gates", "g-rd-t2": "conv", "g-rd-t3": "state", "g-rd-t4": "z/o_norm"}


def decode_info(v: int, banks: int = 8) -> dict:
    """gdp_step reader's RZ_INFO word -> fields (+ the DRAM banks of its state pages: page = first + 2 kt for the dv
    half's column, kt < 4; and of its first conv page)"""
    head, d, row0 = v & 0xFF, (v >> 8) & 0xF, (v >> 12) & 0xFF
    sp0, stl, noc, col0 = (v >> 20) & 0xFFF, (v >> 32) & 0xFF, (v >> 40) & 0xF, (v >> 44) & 0xFFFFF
    return {"head": head, "d": d, "row0": row0, "state_page0": sp0, "state_tiles": stl, "noc": noc, "conv_page0": col0,
            "state_banks": sorted({(sp0 + 2 * t) % banks for t in range(stl)}), "conv_bank0": col0 % banks}


def gdp_reads(zone_rows) -> dict:
    """per point: per reader core (chip 0) the median end offset (us from the program's first reader start) of each
    read group, its decoded info, and summaries by group / lane / NoC row band"""
    by = collections.defaultdict(lambda: collections.defaultdict(dict))  # (point, step, runid) -> (x, y) -> {...}
    for r in zone_rows:
        if r["risc"] != "NCRISC" or str(r["chip"]) != "0" or not r["name"].startswith("g-rd"):
            continue
        k = (str(r["point"]), str(r["step"]), int(r["runid"]))
        c = by[k][(int(r["x"]), int(r["y"]))]
        t = int(r["time"])
        if r["name"] == "g-rd-info":
            c["info"] = int(r.get("data") or 0)
        elif r["type"] == "ZONE_START":
            c.setdefault(r["name"] + ">", t)
        else:
            c[r["name"] + "<"] = t
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    infos = {}
    for (pt, _, _), cores in by.items():
        t0s = [c["g-rd-all>"] for c in cores.values() if "g-rd-all>" in c]
        if not t0s or not any(g + "<" in c for c in cores.values() for g in READ_GROUPS):
            continue
        t0 = min(t0s)
        for xy, c in cores.items():
            for g in READ_GROUPS + ("g-rd-land",):
                if g + "<" in c:
                    out[pt][xy][g].append((c[g + "<"] - t0) / MHZ)
            if "info" in c:
                infos[(pt, xy)] = decode_info(c["info"])
    res = {}
    for pt, cores in out.items():
        rows = []
        for xy, gs in cores.items():
            rows.append({"x": xy[0], "y": xy[1], **{GROUP_NAMES.get(g, "land"): round(statistics.median(v), 2)
                                                    for g, v in gs.items()}, **infos.get((pt, xy), {})})
        rows.sort(key=lambda r: -r.get("state", r.get("land", 0)))
        res[pt] = rows
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--prof", required=True)
    e.add_argument("--csv", required=True)
    e.add_argument("--out", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--prof", required=True)
    p.add_argument("--zones", required=True)
    p.add_argument("--out")
    p.add_argument("--gdp-lane-cores", type=int, default=0)
    rd = sub.add_parser("reads")
    rd.add_argument("--zones", required=True)
    rd.add_argument("--out")
    h = sub.add_parser("hash")
    h.add_argument("--ws", required=True)
    h.add_argument("--logs", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        r = extract(json.load(open(a.prof)), a.csv, a.out)
        print("nx1 extract rows", r["rows"])
        return 0 if r["rows"] else 1
    if a.cmd == "parse":
        with open(a.zones) as f:
            t = parse(json.load(open(a.prof)), list(csv.DictReader(f)), a.gdp_lane_cores)
        show(t)
        if a.out:
            json.dump(t, open(a.out, "w"), indent=1)
        return 0 if t["complete"] else 2
    if a.cmd == "reads":
        with open(a.zones) as f:
            t = gdp_reads(csv.DictReader(f))
        for pt, rows in t.items():
            print(f"== point {pt}: {len(rows)} reader cores; latest 12 (us: gates z/o_norm conv state land)")
            for r in rows[:12]:
                print("  ", {k: r.get(k) for k in ("x", "y", "gates", "z/o_norm", "conv", "state", "land", "head", "d",
                                                     "row0", "noc", "state_banks", "conv_bank0")})
        if a.out:
            json.dump(t, open(a.out, "w"), indent=1)
        return 0 if t else 2
    r = hash_check(a.ws, a.logs)
    lines = one_line_violations()
    print(f"nx1 hash: {r['strings']} strings ({r['new']} from the zoned kernels), {len(r['collisions'])} collisions,"
          f" {len(lines)} split invocations")
    for hh, v in r["collisions"].items():
        print("  ", hh, " | ".join(v))
    for x in lines:
        print("   split:", x)
    return 1 if r["collisions"] or lines else 0


if __name__ == "__main__":
    sys.exit(main())
