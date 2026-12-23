#!/bin/bash
# Repeats the local benchmark ROUNDS times, so that each result comes with its spread across independent runs.
#
#   rounds.sh OUT [ROUNDS] [phases...]     # default: 5 rounds of latency forecast baselines series concurrency ingest
#
# Each round is a full run-all.sh run into OUT/r<i>; python/iotdb/rounds.py summarises them. Every round starts
# with empty stage-timing files ($TIMING_DIR/udf_timing.csv, ainode_timing.csv; the old ones are kept with a
# suffix): the UDFs and AINode's wrapper append one line per query inside the query, and on our host that append
# grew from 0.4 ms to 10 ms as the file grew to 36 MB, which inflated the measured times of both paths.
# ROUND_HOOK, a script run after that rotation, can do the same for timing files kept elsewhere (an AINode on
# another host).
set -euo pipefail
OUT=$1; N=${2:-5}; shift $(( $# >= 2 ? 2 : 1 ))
PHASES=${*:-latency forecast baselines series concurrency ingest}
mkdir -p "$OUT"; failed=0
for i in $(seq 1 "$N"); do
  echo "round $i of $N: $PHASES ($(date))"
  for f in udf_timing.csv ainode_timing.csv; do
    [ -s "$TIMING_DIR/$f" ] && mv "$TIMING_DIR/$f" "$TIMING_DIR/$f.$(date +%Y%m%d-%H%M%S)"
    : > "$TIMING_DIR/$f"
  done
  if [ -n "${ROUND_HOOK:-}" ]; then bash "$ROUND_HOOK"; fi
  bash "$(dirname "$0")/run-all.sh" "$OUT/r$i" $PHASES > "$OUT/r$i.log" 2>&1 || { echo "round $i failed; see $OUT/r$i.log"; failed=1; }
done
echo "ROUNDS_DONE $(date)"; exit $failed
