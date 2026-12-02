#!/bin/bash
# M5 C1 one serve run (under tt-hw via the queue): sv.sh NAME SEQS RES CACHE [client job ...]
#   RES: QWEN38_RESIDENT_EXPERT_LAYERS ("" = production plan); CACHE: QWEN38_EXPERT_CACHE_PROTO ("" = off)
# MTP 4 sampled (main defaults), D26 pass profiler + cut trace (prof/), d30 client.
V=/data/q38fn-ws/validation/m5-c1; H=$V/hw; NAME=$1; SEQS=$2; RES=$3; CACHE=$4; shift 4
JOBS=("$@"); [[ ${#JOBS[@]} -eq 0 ]] && JOBS=("dist:0+1+2+3+4+5:1:768:7000")
out=$H/$NAME; rm -rf $out; mkdir -p $out
export Q38_WS=/data/q38fn-ws/m5-c1 TT_METAL_HOME=/data/tt-metal VLLM_SERVER_DEV_MODE=1
export TT_METAL_CACHE=/data/models/qwen38-cache/jit-cache-ws/m5-c1
export SPEC='{"method": "mtp", "num_speculative_tokens": 4}' PLUGIN_SRC=$V/prof:/data/q38fn-ws/plugin-d33/src
export QWEN38_EXPERT_CACHE_SETS=$V/hotsets.json QWEN38_CUT_TRACE=${CUT_TRACE:-1} Q38_D23_OUT=$out/prof
[[ -n $RES ]] && export QWEN38_RESIDENT_EXPERT_LAYERS=$RES
[[ -n $CACHE ]] && export QWEN38_EXPERT_CACHE_PROTO=$CACHE
echo "$NAME seqs=$SEQS RES=${RES:-default} CACHE=${CACHE:-off}" > $out/config.txt
SERVE_ARGS="--max-num-seqs $SEQS" /data/q38fn-ws/validation/paged/hwguard.sh 2400 \
  /data/q38fn-ws/validation/adapter-batch/run-serve.sh 2 $out 8565 /data/q38fn-ws/validation/d30/d30_client.py --conc $SEQS "${JOBS[@]}"
