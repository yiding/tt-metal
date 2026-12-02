# M5 C1 expert cache prototype: measurement scripts (scratch, absolute paths to /data/q38fn-ws/validation/m5-c1)

- `sv.sh NAME SEQS RES CACHE [jobs]`: one serve run (MTP 4 sampled, d30 client, D26 pass profiler + cut trace);
  `q.sh LIST`: a queue of them under tt-hw with quiet waits (the timed lists: `NAME SEQS RES CACHE` per line).
- `prof_sitecustomize.py` (installed as `prof/sitecustomize.py` on PYTHONPATH): D26 pass segments + per-cut host
  timestamps (`cuts-<pid>.jsonl`), the placed plan, and with `Q38_C1_MLOG=1` per CPU call (layer, rows, D, M, us).
- `agg.py PREFIX`: pass ms per config (d30 `ana.py`) and cut-trace totals; `cuts.py RUN`: per-layer cut spans;
  `matched.py PREFIX MINROWS X:Y`: content-matched A/B (removes the CPU kernel differences on common layers);
  `mfit.py RUN ROWS CACHED`: CPU call cost vs misses from an MLOG run.
- `numerics.py oracles|run`: resident vs CPU-only vs cached MoE outputs on one layer vs the BF4 fp32 oracle.
- `prof.sh`: tt-metal device profile of one decode step with the cache on (`qwen38_decode_profile.py device`).
