Expert-cache scoping tools (D33; scratch, not for main as is). Copies of `/data/q38fn-ws/validation/d33/` scripts.

- `capture_sitecustomize.py`: capture hook (a `sitecustomize` overlay on PLUGIN_SRC/PYTHONPATH, env `Q38_D33_OUT`):
  per host-routed MoE call the routing ids, per verify pass the accepted counts / lanes, placement and DRAM samples.
- `q.sh` capture queue (RESIDENT=0 + forced chunk driver; production-placement validation), `d33_client.py` sampled
  serve client, `prep_workload.py` / `prep_long.py` workload builder.
- `parse.py` -> passes / requests; `sim.py` offline cache simulator (static / seeded / LRU / LFU / admission, EP2
  per-card caches, B=2 shared); `analyze.py` tables; `cmpval.py` capture validation.
- `bench_cpu.py` (+ `run-cpubench.sh`) CPU MoE miss-only cost vs distinct experts; `callfit.py` in-serve call fit;
  `run-bench.sh` moe_compute device bench wrapper; `tq.sh` timed queue (benches + serve residency A/B).
- `cost.py` cost model + allocation knapsack; `pfcov.py` prefill pair coverage of a decode-fit static set.
See the lab note `2026-12-02 - q38fn d33 expert cache scoping`.
