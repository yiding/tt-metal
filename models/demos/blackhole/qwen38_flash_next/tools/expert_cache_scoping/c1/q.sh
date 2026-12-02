#!/bin/bash
# M5 C1 queue: each line of $1 = "NAME SEQS RES CACHE [jobs]" (use - for empty). Quiet wait (1-min load < QUIET) before
# each lock; load logged at start / end of each run (sv: load.txt).
V=/data/q38fn-ws/validation/m5-c1; L=$V/q.log
s() { echo "$(date -u +%FT%TZ) $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L; }
quiet() { local i; for i in $(seq 1 80); do
    awk -v q=${QUIET:-4} '{exit !($1 < q)}' /proc/loadavg && return; sleep 30; done; s "quiet wait expired"; }
s "queue begins $1"
while read -r name seqs res cache jobs; do
  [[ -z $name || $name == \#* ]] && continue
  [[ $res == - ]] && res=""; [[ $cache == - ]] && cache=""
  quiet; s "start $name seqs=$seqs res=${res:-default} cache=${cache:-off}"
  /data/tools/tt-hw -n m5-c1 -w 20000 $V/sv.sh $name $seqs "$res" "$cache" $jobs
  s "$name rc=$?"
  for hb in /sys/class/tenstorrent/*/tt_heartbeat; do cat "$hb" >/dev/null 2>&1 || { s "ENODEV? $hb unreadable, stopping"; exit 3; }; done
done < $1
s "queue done $1"
