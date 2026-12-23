#!/bin/bash
# Starts AINode from the source tree in pkg/ with the venv in venv/.
# Configuration: conf/iotdb-ainode.properties (ConfigNode, RPC port).
# With STRAND_AINODE_TIMING=FILE, AINode runs through ainode_timed.py (next to this script), which appends
# per-request stage timings to FILE; the baseline models append theirs to the same file.
H=$(cd "$(dirname "$0")/.." && pwd)
export IOTDB_AINODE_HOME=$H
export PYTHONPATH=$H/pkg
cd "$H"
if [ -n "${STRAND_AINODE_TIMING:-}" ]; then
  nohup "$H/venv/bin/python" "$H/sbin/ainode_timed.py" start > "$H/logs/ainode.out" 2>&1 &
else
  nohup "$H/venv/bin/python" -m iotdb.ainode.core.script start > "$H/logs/ainode.out" 2>&1 &
fi
echo $! > "$H/ainode.pid"
echo "AINode pid $(cat "$H/ainode.pid")"
