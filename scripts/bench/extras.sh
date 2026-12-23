#!/bin/bash
# Three measurements beyond run-all.sh, on the DataNode and AINode as they run:
#   multimodel  several forecasting models on one GPU: each model alone, then three models' clients at once
#               (AINode's built-in models: chronos2 in its GPU pool, sundial and timer_xl without one;
#               jitcast_forecast: Chronos-2, Timestral-5M and TiRex-2, all resident on the device)
#   cpu         CPU time per query of the DataNode and of AINode's processes, from /proc, over 20 s of 4 clients
#   compose     the most anomalous of 64 series: one table-function query with GROUP BY, against one
#               CALL INFERENCE per series whose scores the client must aggregate
# Usage: extras.sh OUT_DIR [multimodel] [cpu] [compose]
# Environment: as run-all.sh (IOTDB_HOME, HARNESS_CP), TIREX_MODEL (jitcast's TiRex-2 file).
set -euo pipefail
OUT=$1; shift; mkdir -p "$OUT"
H="java -cp $HARNESS_CP ai.beestream.strand.bench.Harness"
T0=1700000000000
CTX="SELECT time, v FROM bench WHERE device = 'n10000_0' AND time >= $((T0 + (10000 - 2048) * 1000))"
HDR="query,threads,queries,errors,queries_per_s,p50_s,p95_s,wall_s,max_s"
fc() { echo "SELECT * FROM $1(targets => ($CTX), model_id => '$2', output_length => 96)"; }
ticks() { # CPU ticks (user + system) of the given processes
  local t=0 p; for p in "$@"; do set -- $(cut -d' ' -f14,15 /proc/$p/stat 2>/dev/null || echo 0 0); t=$((t + $1 + $2)); done; echo $t; }
DN=$(pgrep -f 'org.apache.iotdb.db.service.DataNode')
AIN_MAIN=$(pgrep -f 'ainode_timed.py|iotdb.ainode.core.script' | head -1)
AIN="$AIN_MAIN $(pgrep -P "$AIN_MAIN" | tr '\n' ' ')"   # AINode's main process and its pool and helper processes

for part in ${*:-multimodel cpu compose}; do
case $part in
multimodel)
  for path in ainode jitcast; do
    if [ $path = ainode ]; then fn=forecast; models="chronos2 sundial timer_xl"; else fn=jitcast_forecast; models="chronos-2 Timestral-5M $TIREX_MODEL"; fi
    S=$OUT/spec_multimodel_$path.tsv; : > "$S"
    for m in $models; do printf '%s\t%s\t%s\t%s\n' "$path:$(basename $m)" "mm" table "$(fc $fn $m)" >> "$S"; done
    $H run --spec "$S" --reps 6 --out "$OUT/multimodel_${path}_latency.csv"
    echo "$HDR" > "$OUT/multimodel_${path}_alone.csv"; echo "$HDR" > "$OUT/multimodel_${path}_mixed.csv"
    for m in $models; do $H concurrent --dialect table --threads 4 --seconds 20 --out "$OUT/multimodel_${path}_alone.csv" --tag "$(basename $m)" --sql "$(fc $fn $m)"; sleep 5; done
    for m in $models; do $H concurrent --dialect table --threads 4 --seconds 20 --out "$OUT/multimodel_${path}_mixed.csv" --tag "$(basename $m)" --sql "$(fc $fn $m)" & done
    wait; sleep 5
  done
  ;;
cpu)
  C=$OUT/cpu_cost.csv; echo "query,queries,datanode_cpu_ms_per_query,ainode_cpu_ms_per_query" > "$C"
  run() { # tag dialect sql
    local d0 a0 d1 a1 q; d0=$(ticks $DN); a0=$(ticks $AIN)
    $H concurrent --dialect $2 --threads 4 --seconds 20 --out "$OUT/cpu_runs.csv" --tag "$1" --sql "$3"
    d1=$(ticks $DN); a1=$(ticks $AIN); q=$(tail -1 "$OUT/cpu_runs.csv" | cut -d, -f3)
    awk -v t="$1" -v q=$q -v d=$((d1 - d0)) -v a=$((a1 - a0)) -v hz=$(getconf CLK_TCK) \
      'BEGIN { printf "%s,%d,%.3f,%.3f\n", t, q, d * 1000 / hz / q, a * 1000 / hz / q }' >> "$C"
    sleep 5
  }
  echo "$HDR" > "$OUT/cpu_runs.csv"
  for n in 10000 100000; do
    run "table:sub_pca:$n" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => 'sub_pca')"
    run "ainode-tornado:sub_pca:$n" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=sub_pca, algorithm=tornado)"
  done
  run "jitcast:chronos2:2048" table "$(fc jitcast_forecast chronos-2)"
  run "ainode-builtin:chronos2:2048" table "$(fc forecast chronos2)"
  ;;
compose)
  devs=$(for i in $(seq 0 63); do printf "'n2048_%d'," $i; done); devs=${devs%,}
  S=$OUT/spec_compose.tsv
  printf '%s\t%s\t%s\t%s\n' "table:sub_pca:top64" top table "SELECT device, max(score) AS s FROM anomaly_gpu(targets => (SELECT time, device, v FROM bench WHERE device IN ($devs)) PARTITION BY device, method => 'sub_pca') GROUP BY device ORDER BY s DESC" > "$S"
  for i in $(seq 0 63); do
    printf '%s\t%s\t%s\t%s\t3\n' "ainode-tornado:sub_pca:n2048_$i" "a$i" tree "call inference(tsbad_gpu, \"select v from root.bench.n2048_$i\", method=sub_pca, algorithm=tornado)" >> "$S"
  done
  $H run --spec "$S" --reps 5 --out "$OUT/compose.csv"
  ;;
esac
done
