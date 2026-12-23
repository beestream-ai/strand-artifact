#!/bin/bash
# Samples, once a second until killed, the GPU memory of the DataNode and of every AINode process, the
# DataNode's JVM heap (jstat: used survivor + eden + old, and committed), and the resident memory of both.
#
# Usage: sample.sh OUT.csv
# Columns: epoch_ms, datanode_gpu_mib, ainode_gpu_mib (all AINode processes), datanode_heap_used_mib,
#          datanode_heap_committed_mib, datanode_rss_mib, ainode_rss_mib, gpu_util_pct
set -u
OUT=$1
echo "epoch_ms,datanode_gpu_mib,ainode_gpu_mib,datanode_heap_used_mib,datanode_heap_committed_mib,datanode_rss_mib,ainode_rss_mib,gpu_util_pct" > "$OUT"
JSTAT=${JAVA_HOME:+$JAVA_HOME/bin/}jstat
while true; do
  dn=$(pgrep -f 'org.apache.iotdb.db.service.DataNode' | head -1)
  # AINode's Python processes (its main process and the pool processes it spawns); the ConfigNode's and the
  # DataNode's command lines mention ainode too (the iotdb-thrift-ainode jar), so match the interpreter
  an=$(pgrep -f 'ainode/venv/bin/python' | sort -u | tr '\n' ' ')
  smi=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
  dg=0; ag=0
  while IFS=, read -r pid mem; do
    pid=${pid// /}; mem=${mem// /}
    [ -z "$pid" ] && continue
    [ "$pid" = "$dn" ] && dg=$((dg + mem))
    for p in $an; do [ "$pid" = "$p" ] && ag=$((ag + mem)); done
  done <<< "$smi"
  heap=$($JSTAT -gc "$dn" 2>/dev/null | awk 'NR==2 {printf "%.0f,%.0f", ($3+$4+$6+$8)/1024, ($1+$2+$5+$7)/1024}')
  drss=$(ps -o rss= -p "$dn" 2>/dev/null | awk '{printf "%.0f", $1/1024}')
  arss=0; for p in $an; do r=$(ps -o rss= -p "$p" 2>/dev/null); arss=$((arss + ${r:-0})); done
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  echo "$(date +%s%3N),$dg,$ag,${heap:-,},${drss:-0},$((arss / 1024)),${util:-0}" >> "$OUT"
  sleep 1
done
