#!/bin/bash
# D33 timed card runs (cost-model inputs). Quiet-host wait BEFORE each lock (1-min load < QUIET, default 4, up to 40 min),
# a short in-lock re-check inside the serve wrapper is the load_start line. Steps:
#  dev           moe_compute device bench (one card, trace replay): rows 5 / 10, active local experts, 64/128/256-expert calls
#  s1A s1B       serve B=1, MTP 4 sampled: residency default (A) vs RB1 backbone layers (B); D26 pass profiler
#  s2A s2B       serve B=2 (two concurrent requests): default vs RB2
V=/data/q38fn-ws/validation/d33; H=$V/tq; L=$V/tq.log; mkdir -p $H
G=/data/q38fn-ws/validation/paged/hwguard.sh; AB=/data/q38fn-ws/validation/adapter-batch
s() { echo "$(date -u +%FT%TZ) $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L; }
quiet() { local i; for i in $(seq 1 80); do
    awk -v q=${QUIET:-4} '{exit !($1 < q)}' /proc/loadavg && { s "quiet ok"; return; }; sleep 30; done; s "quiet wait expired"; }
export Q38_WS=/data/q38fn-ws/d33-expert-cache TT_METAL_HOME=/data/tt-metal VLLM_SERVER_DEV_MODE=1
export TT_METAL_CACHE=/data/models/qwen38-cache/jit-cache-ws/d33
export SPEC='{"method": "mtp", "num_speculative_tokens": 4}' PLUGIN_SRC=/data/q38fn-ws/validation/d26/prof:/data/q38fn-ws/plugin-d33/src
sv() { local n=$1 seqs=$2 res=$3; local out=$H/$n; rm -rf $out; mkdir -p $out; quiet
  s "start $n seqs=$seqs RES=${res:-default}"
  ( [[ -n $res ]] && export QWEN38_RESIDENT_EXPERT_LAYERS=$res
    Q38_D23_OUT=$out/prof SERVE_ARGS="--max-num-seqs $seqs" /data/tools/tt-hw -n d33-timed -w 20000 $G 2400 \
      $AB/run-serve.sh 2 $out 8564 /data/q38fn-ws/validation/d30/d30_client.py --conc $seqs "dist:0+1+2+3+4+5:1:768:7000" )
  s "$n rc=$?"; }
s "tq begins STEPS=${STEPS}"
for st in ${STEPS}; do case $st in
  dev) quiet; s "start dev"; /data/tools/tt-hw -n d33-dev -w 20000 $V/run-bench.sh 0 $H/dev.json --check --configs 640x128 640x256 640x64 640x32 \
         --cases 5:0:0 5:1:1 5:3:1 5:5:1 5:8:2 5:10:2 5:12:3 5:15:3 5:20:4 5:25:5 10:10:1 10:20:2 10:30:3 10:40:4 10:50:5 ; s "dev rc=$?" ;;
  cpu) quiet; s "start cpu"; /data/tools/tt-hw -n d33-cpubench -w 20000 $V/run-cpubench.sh $H/cpu.json --capture $V/hw/C1/cap --rows 5; s "cpu rc=$?" ;;
  cpu10) quiet; s "start cpu10"; /data/tools/tt-hw -n d33-cpubench -w 20000 $V/run-cpubench.sh $H/cpu10.json --capture $V/hw/C2/cap --rows 10 --keep 1 2 4 8 16 24 32 40 50 60 70 80; s "cpu10 rc=$?" ;;
  s1A*) sv $st 1 "" ;;
  s1B*) sv $st 1 "${RB1:-0-21}" ;;
  s2A*) sv $st 2 "" ;;
  s2B*) sv $st 2 "${RB2:-0-19}" ;;
  *) s "unknown step $st" ;;
esac; done
s "tq done ${STEPS}"
