#!/bin/bash
# M5 C1 device profile (eager decode step, per-program kernel durations): RES 29 + cache 29:128,40:128 -> prof-dev/
cd /data/q38fn-ws/m5-c1; source /data/tt-metal/python_env/bin/activate
export PYTHONPATH=$PWD TT_METAL_HOME=/data/tt-metal QWEN38_TTNN_CHECKOUT=/data/tt-metal QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next QWEN38_TP=2
export TT_METAL_CACHE=/data/models/qwen38-cache/jit-cache-profiler-m5c1 TT_METAL_TRACE_ALLOC_TRACKING=1 OMP_NUM_THREADS=4 TT_VISIBLE_DEVICES=0,1
export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=12000
export QWEN38_RESIDENT_EXPERT_LAYERS=${RES:-29} QWEN38_EXPERT_CACHE_PROTO=${CACHE:-29:128,40:128} QWEN38_EXPERT_CACHE_SETS=/data/q38fn-ws/validation/m5-c1/hotsets.json
echo "load_start $(cat /proc/loadavg)"
python models/demos/blackhole/qwen38_flash_next/tools/qwen38_decode_profile.py device --out /data/q38fn-ws/validation/m5-c1/prof-dev --phases eager --eager-steps 2
echo "rc=$? load_end $(cat /proc/loadavg)"
