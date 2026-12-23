#!/bin/bash
# Stops an AINode started with start-ainode.sh (and its inference pool processes).
H=$(cd "$(dirname "$0")/.." && pwd)
if [ -f "$H/ainode.pid" ]; then
  PID=$(cat "$H/ainode.pid")
  pkill -P "$PID" 2>/dev/null || true
  kill "$PID" 2>/dev/null || true
  rm -f "$H/ainode.pid"
fi
