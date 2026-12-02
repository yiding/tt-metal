#!/bin/bash
# usage: run-bench.sh CHIP OUT.json [bench args...]   (under tt-hw); one card, no descriptor. expert-balance's
# run-bench.sh on the D33 workspace (7e5a541d: the D7 moe_compute kernels resolve from it).
CHIP=$1; OUT=$2; shift 2
source /data/tt-metal/python_env/bin/activate
export TT_METAL_HOME=/data/tt-metal
cd /data/q38fn-ws/d33-expert-cache
export PYTHONPATH=$PWD TT_METAL_CACHE=/data/models/qwen38-cache/jit-cache-ws/d33-bench TT_VISIBLE_DEVICES=$CHIP
unset TT_MESH_GRAPH_DESC_PATH
echo "load_start $(cat /proc/loadavg) $(date -u +%FT%TZ)" > $OUT.load
timeout ${TIMEOUT:-1200} python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_expert_balance bench --out $OUT "$@" > $OUT.log 2>&1
rc=$?
echo "load_end $(cat /proc/loadavg) $(date -u +%FT%TZ) rc=$rc" >> $OUT.load
exit $rc
