# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""C++ against Rust from the runs of small_rust_time.py, in the order cpp1 rust1 rust2 cpp2. The rules, written before the first run:

1. Every run has all calls, ended ok, and has the same bits for each call as the others. If not, the runs don't count: exit 3.
2. Per call the arm's time is the mean of its two runs' medians. Rust's isn't longer than C++'s by more than 2 % or 1 us, the larger. This is for
   `trace` (the cards) and, for the parts that the server launches from Python, for `launch` (the host); slots and layout: `whole` and `launch`.
3. Sums, on the cards, of a step with 1 to 4 streams (10 q_rows, 10 o_rows, 10 kv, one copy of 4 misses) and of a prompt's first pass of
   8192 tokens (9 chunk_rows, 9 tile_rows of the index keys, 18 of the small caches, 2 picks), and of that pass's launches: Rust's isn't longer.
Exit 4: 2 or 3 is broken. `spread` is the larger difference between an arm's two runs, shown only.

    python small_rust_time_judge.py cpp1.json rust1.json rust2.json cpp2.json
"""

import json
import sys

ORDER = ("cpp", "rust", "rust", "cpp")


def main(files):
    d = [json.load(open(f)) for f in files]
    if [x["args"]["arm"] for x in d] != list(ORDER) or not all(x["ok"] for x in d):
        print("the runs aren't", ORDER, "or one isn't ok")
        return 3
    keys = list(d[0]["us"])
    if any(list(x["us"]) != keys or x["bits"] != d[0]["bits"] for x in d):
        print("other calls, or other bits:", [k for k in keys if any(x["bits"].get(k) != d[0]["bits"].get(k) for x in d)])
        return 3
    mean, bad = {}, []

    def line(name, c, r, spread, most):
        bad.extend([name] * (r - c > most))
        print(f"{name:42s} C++ {c:9.2f}  Rust {r:9.2f} us  {r - c:+8.2f} ({(r / c - 1) * 100:+6.1f} %), spread {spread:.2f}  {'LONGER' if r - c > most else 'ok'}")

    for k in keys:
        for what in d[0]["us"][k]:
            t = [x["us"][k][what]["median"] for x in d]
            mean[k, what] = c, r = (t[0] + t[3]) / 2, (t[1] + t[2]) / 2
            if what == "program" or (what == "whole" and "trace" in d[0]["us"][k]):
                continue
            line(f"{k} {what}", c, r, max(abs(t[0] - t[3]), abs(t[1] - t[2])), max(0.02 * c, 1.0))

    def total(name, parts):
        if all((k, w) in mean for k, w, _ in parts):
            line(f"sum: {name}", *(sum(mean[k, w][arm] * n for k, w, n in parts) for arm in (0, 1)), 0, 0)

    for s in (1, 2, 3, 4):
        total(f"step, {s} streams", [(f"{s}x3_q_rows", "trace", 10), (f"{s}x3_o_rows", "trace", 10), (f"{s}x3_deep_kv", "trace", 10), ("4_misses_slots", "whole", 1)])
    first = [("8192_whole_chunk_rows", 9), ("8192_index_tile_rows", 9), ("2048_small_tile_rows", 18), ("fp32_pick", 2)]
    for what in ("trace", "launch"):
        total(f"pass of 8192, {what}", [(k, what, n) for k, n in first])
    print("RESULT", f"{len(bad)} longer: {bad}" if bad else "PASS")
    return 4 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
