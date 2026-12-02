#!/bin/bash
# D33 CPU MoE bench (bench_cpu.py), run under the tt-hw lock only as a host mutex (no card access): keeps other
# agents' timed card runs off the host while it runs. usage: run-cpubench.sh OUT.json [args...]
OUT=$1; shift
source /data/tt-metal/python_env/bin/activate
export TT_METAL_HOME=/data/tt-metal OMP_NUM_THREADS=4
cd /data/q38fn-ws/d33-expert-cache; export PYTHONPATH=$PWD
echo "load_start $(cat /proc/loadavg) $(date -u +%FT%TZ)" > $OUT.load
python /data/q38fn-ws/validation/d33/bench_cpu.py --json $OUT "$@" > $OUT.log 2>&1; rc=$?
echo "load_end $(cat /proc/loadavg) $(date -u +%FT%TZ) rc=$rc" >> $OUT.load
exit $rc
