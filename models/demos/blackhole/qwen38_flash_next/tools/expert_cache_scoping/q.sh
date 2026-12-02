#!/bin/bash
# D33 routing capture queue (not timing-sensitive). TP2, MTP 4 sampled drafts, device accept on (main defaults), plugin
# f7386ac2 (ws plugin-d33), model 7e5a541d (ws d33-expert-cache), recommended sampling. Hook: prof/sitecustomize.py
# (Q38_D33_OUT). Steps: C1 = B=1 capture, every backbone layer on the CPU (QWEN38_RESIDENT_EXPERT_LAYERS=0) and every
# prompt on the chunk driver (QWEN38_STREAM_MIN_ROWS=1000000000, so prefill routing is host-visible too); C2 = same at
# --max-num-seqs 2 (two different concurrent requests); V1 / V2 = production placement (default residency and cutoff),
# a subset of C1's / C2's requests with the same seeds: the validation of the RESIDENT=0 capture plus decode-time DRAM.
V=/data/q38fn-ws/validation/d33; H=$V/hw; L=$V/q.log; mkdir -p $H
G=/data/q38fn-ws/validation/paged/hwguard.sh; AB=/data/q38fn-ws/validation/adapter-batch
s() { echo "$(date -u +%FT%TZ) $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L; }
export Q38_WS=/data/q38fn-ws/d33-expert-cache TT_METAL_HOME=/data/tt-metal VLLM_SERVER_DEV_MODE=1
export TT_METAL_CACHE=/data/models/qwen38-cache/jit-cache-ws/d33
export SPEC='{"method": "mtp", "num_speculative_tokens": 4}' PLUGIN_SRC=$V/prof:/data/q38fn-ws/plugin-d33/src
run() { local n=$1 t=$2 seqs=$3; shift 3; local out=$H/$n; rm -rf $out; mkdir -p $out
  s "start $n seqs=$seqs RES=${QWEN38_RESIDENT_EXPERT_LAYERS-unset} SMR=${QWEN38_STREAM_MIN_ROWS-unset}"
  Q38_D33_OUT=$out/cap SERVE_ARGS="--max-num-seqs $seqs" /data/tools/tt-hw -n d33-cap -w 20000 $G $t \
    $AB/run-serve.sh 2 $out 8563 $V/d33_client.py --conc $seqs "$@"
  s "$n rc=$?"; }
B1=("thinking:0:12:5000:1000" "instruct:0:12:2000:2000" "code:0:10:2500:3000" "json:0:6:1500:4000" "chat:0:4:500:5000"
    "long:0:3:2000:6000")
B2=("thinking:12:8:4000:1100|instruct:12:8:1500:2100" "code:10:6:2000:3100|chat:0:4:400:5100" "long:0:1:1500:6100|instruct:20:4:1500:2200")
V1=("thinking:0:4:5000:1000" "instruct:0:4:2000:2000" "code:0:4:2500:3000")
V2=("thinking:12:4:4000:1100|instruct:12:4:1500:2100")
s "d33 queue begins STEPS=${STEPS}"
for st in ${STEPS}; do case $st in
  C1) ( export QWEN38_RESIDENT_EXPERT_LAYERS=0 QWEN38_STREAM_MIN_ROWS=1000000000; run C1 10800 1 "${B1[@]}" ) ;;
  C2) ( export QWEN38_RESIDENT_EXPERT_LAYERS=0 QWEN38_STREAM_MIN_ROWS=1000000000; run C2 7200 2 "${B2[@]}" ) ;;
  V1) run V1 5400 1 "${V1[@]}" ;;
  V2) run V2 3600 2 "${V2[@]}" ;;
  T1) ( export QWEN38_RESIDENT_EXPERT_LAYERS=0 QWEN38_STREAM_MIN_ROWS=1000000000; run T1 2400 1 "chat:0:1:64:5000" "long:0:1:32:6000" ) ;;
  *) s "unknown step $st" ;;
esac; done
s "d33 queue done ${STEPS}"
