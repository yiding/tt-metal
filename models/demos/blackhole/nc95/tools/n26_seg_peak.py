# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N26 item 1 (a): prefill DRAM high-water per segment, from ttnn graph capture (buffer allocate / deallocate events,
per card = max_size_per_bank x banks), for several segment lengths. Every segment's forward (and MTP step) is captured
on its own; each nc95 ttnn call is wrapped in a labelled graph scope (op + nc95 frames) so the buffers live at the peak
can be named. Output per segment: rows, depth (keys after the segment), peak above the segment's starting point, the
top live buffers at the peak; plus the allocator view before / after (leak check).

    /data/tools/tt-hw -n nc95-n26-peak .../paged/hwguard.sh 1800 python models/demos/blackhole/nc95/tools/n26_seg_peak.py \
        --max-ctx 33792 --segs 2048 4096 8192 --out peak.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n26_prefill_profile import _frames
from models.demos.blackhole.nc95.tt import runtime as R

PFX = "N26|"


class Scopes:
    """Wrap every top-level ttnn op call (and allocate_tensor_on_device) in a labelled graph function scope."""

    def __enter__(self):
        import ttnn
        from ttnn import decorators
        from ttnn._ttnn import graph as G

        self._orig, self._alloc, depth = decorators.FastOperation.__call__, ttnn.allocate_tensor_on_device, [0]
        orig, alloc = self._orig, self._alloc

        def scoped(name, fn, *args, **kw):
            if depth[0] or not G.is_graph_capture_active():
                return fn(*args, **kw)
            fr = _frames()[0].split(">")
            G.track_function_start(PFX + name + "|" + ">".join(fr[:3]))
            depth[0] += 1
            try:
                return fn(*args, **kw)
            finally:
                depth[0] -= 1
                G.track_function_end()

        decorators.FastOperation.__call__ = lambda s, *a, **k: scoped(s.python_fully_qualified_name, orig, s, *a, **k)
        ttnn.allocate_tensor_on_device = lambda *a, **k: scoped("allocate_tensor_on_device", alloc, *a, **k)
        return self

    def __exit__(self, *exc):
        import ttnn
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._orig
        ttnn.allocate_tensor_on_device = self._alloc


def peak_of(graph, banks, top=8):
    """DRAM high-water (bytes per card) above the capture start, per device id (max reported), and the largest live
    buffers at that peak with their labels."""
    live, cur, best, label_stack, at_peak = {}, {}, {}, [], {}
    for n in graph:
        t, p = n["node_type"], n.get("params") or {}
        if t == "function_start":
            label_stack.append(p.get("name", ""))
        elif t == "function_end":
            if label_stack:
                label_stack.pop()
        elif t in ("buffer_allocate", "buffer_deallocate") and p.get("type") == "DRAM":
            dev, addr, b = int(p["device_id"]), int(p["address"]), int(p["max_size_per_bank"]) * banks
            if t == "buffer_allocate":
                lab = next((x[len(PFX):] for x in reversed(label_stack) if x.startswith(PFX)),
                           label_stack[-1] if label_stack else "?")
                live[(dev, addr)] = (b, lab)
                cur[dev] = cur.get(dev, 0) + b
                if cur[dev] > best.get(dev, 0):
                    best[dev] = cur[dev]
                    at_peak[dev] = sorted(((v[0], v[1]) for k, v in live.items() if k[0] == dev), reverse=True)[:top]
            else:
                v = live.pop((dev, addr), None)
                cur[dev] = cur.get(dev, 0) - (v[0] if v else b)
    if not best:
        return 0, [], 0
    dev = max(best, key=best.get)
    return best[dev], [[round(b / 1e6, 1), lab] for b, lab in at_peak[dev]], cur.get(dev, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-n15/bench_prompts.json")
    ap.add_argument("--id", default="ctx32k")
    ap.add_argument("--len", type=int, default=0, help="prompt tokens (0 = all)")
    ap.add_argument("--max-ctx", type=int, default=33792)
    ap.add_argument("--segs", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--trace-mb", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn
    from ttnn._ttnn import graph as G

    out = {"args": vars(a), "load_start": load_avg(), "runs": []}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        banks = int(ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).num_banks)
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=True)
        st = m.new_state(mtp=True)
        SpecDecoder(m, st), Decoder(m, st)
        out["dram_state"] = R.dram_view(mesh)
        print(json.dumps(out), flush=True)
        toks = next(c for c in json.load(open(a.prompts)) if c["id"] == a.id)["tokens"]
        toks = toks[: a.len] if a.len else toks
        segrecs = []
        embed, fwd_x, mtp_x = m.embed, m.forward_x, m.mtp_x
        open_g = []  # N32: a pass's capture opens at its embedding (as the old forward / mtp_step hooks did)

        def end_capture(kind, r):
            g = G.end_graph_capture()
            open_g.clear()
            pk, top, net = peak_of(g, banks)
            segrecs.append({"kind": kind, "peak_mb": round(pk / 1e6, 1), "net_mb": round(net / 1e6, 1), "top": top})
            return r

        def embed_c(tokens):
            if not open_g:
                G.begin_graph_capture(G.RunMode.NORMAL)
                open_g.append(1)
            return embed(tokens)

        def fwd_c(x, st_, pos, trace=None, own_x=False):
            try:
                r = fwd_x(x, st_, pos, trace, own_x=own_x)
            except BaseException:
                if open_g:
                    G.end_graph_capture()
                    open_g.clear()
                raise
            if not open_g:
                return r
            rows = int(tuple(r.shape)[-2])
            end_capture("fwd", r)
            segrecs[-1].update({"pos": int(pos), "rows": rows, "real": getattr(pos, "nreal", rows),
                                "depth": int(pos) + getattr(pos, "nreal", rows)})
            return r

        def mtp_c(e, hidden, st_, pos, own_e=False):
            r = mtp_x(e, hidden, st_, pos, own_e=own_e)
            return end_capture("mtp", r) if open_g else r

        # the fixed-form prefill (model._prefill_fixed): embed -> forward_x per pass, embed -> mtp_x per drafter pass
        m.embed, m.forward_x, m.mtp_x = embed_c, fwd_c, mtp_c
        for seg in a.segs:
            m.reset_state(st)
            segrecs = []
            before = R.dram_view(mesh)
            tb = time.time()
            with Scopes():
                m.prefill(toks, st, seg=seg, mtp=True)
            r = {"seg": seg, "P": len(toks), "s": round(time.time() - tb, 1), "before": before,
                 "after": R.dram_view(mesh), "segments": segrecs, "load": load_avg()}
            out["runs"].append(r)
            print(json.dumps({"seg": seg, "P": len(toks), "s": r["s"], "free_before": before["free_gb"],
                              "free_after": r["after"]["free_gb"],
                              "peaks": [(x["kind"], x.get("pos"), x["peak_mb"]) for x in segrecs]}), flush=True)
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
