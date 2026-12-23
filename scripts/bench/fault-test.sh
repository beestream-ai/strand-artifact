#!/bin/bash
# Fault-injection test of the GPU UDFs' CPU fallback.
#
# Usage: fault-test.sh RESULTS_DIR
# Needs the DataNode started by scripts/iotdb/deploy-udfs.sh with
#   EXTRA_JVM_OPTS="-Dstrand.gpu.faults=$FAULTS -Dstrand.gpu.retry.ms=3000 ..."
# and the series of run-all.sh (load phase), validate_baselines.py kshape-data and validate_tsbad.py.
# Environment: IOTDB_HOME, HARNESS_CP, TIMING_DIR, FAULTS (the faults file named in the JVM option).
#
# For every UDF, the query runs on the device, then with each injected device fault (TornadoVM out-of-memory,
# TornadoVM runtime error, missing TornadoVM classes), then on the device again once the retry window has
# passed. Each faulted result is compared with the device result (run_compare.csv), the DataNode is checked
# after every query, and the DataNode log is searched for the fallback messages.
set -euo pipefail

OUT=$1
mkdir -p "$OUT"
H="java -cp $HARNESS_CP ai.beestream.strand.bench.Harness"
CLI="$IOTDB_HOME/sbin/start-cli.sh -h 127.0.0.1 -p 6667 -u root -pw root"
T0=1700000000000
F=$(( T0 + (10000 - 2048) * 1000 ))
S=$OUT/spec_fault.tsv; : > "$S"

query() { # name dialect sql udf-name-in-guard
  local name=$1 dialect=$2 sql=$3 udf=$4
  printf '!nofault\n!sleep 3500\n' >> "$S"
  printf '%s\t%s\t%s\t%s\t1\n' "$name:device" "$name" "$dialect" "$sql" >> "$S"
  for fault in oom error linkage; do
    printf '!sleep 3500\n!fault %s=%s\n' "$udf" "$fault" >> "$S"
    printf '%s\t%s\t%s\t%s\t1\n' "$name:$fault" "$name" "$dialect" "$sql" >> "$S"
  done
  printf '!nofault\n!sleep 3500\n' >> "$S"
  printf '%s\t%s\t%s\t%s\t1\n' "$name:device-again" "$name" "$dialect" "$sql" >> "$S"
}

for det in sub_pca sub_knn kmeansad_u matrixprofile; do
  query "udtf_$det" tree "select anomaly_gpu(v, 'method'='$det') from root.bench.n10000_0" "anomaly_gpu:$det"
done
query table_sub_pca table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n10000_0'), method => 'sub_pca')" anomaly_gpu:sub_pca
query vus tree "select vus_gpu(s_sub_pca, label, v, 'output'='both') from root.tsbad.f1" vus_gpu
query kshape tree "select kshape_gpu(s, 'l'='128', 'k'='4') from root.ksval.m1000_l128" kshape_gpu
query cluster tree "select cluster_gpu(s, 'l'='128', 'k'='4') from root.ksval.m1000_l128" cluster_gpu
query jitcast_chronos2 table "SELECT * FROM jitcast_forecast(targets => (SELECT time, v FROM bench WHERE device = 'n10000_0' AND time >= $F), model_id => 'chronos-2', output_length => 96)" jitcast_forecast
query jitcast_timestral table "SELECT * FROM jitcast_forecast(targets => (SELECT time, v FROM bench WHERE device = 'n10000_0' AND time >= $F), model_id => 'Timestral-5M', output_length => 96)" jitcast_forecast
printf '!nofault\n' >> "$S"

LOG=$IOTDB_HOME/logs/log_datanode_all.log
before=$(grep -c 'device failed' "$LOG" || true)
$H run --spec "$S" --reps 1 --out "$OUT/run.csv" --faults "$FAULTS" --udf-timing "$TIMING_DIR/udf_timing.csv"
after=$(grep -c 'device failed' "$LOG" || true)
echo "fallback warnings in the DataNode log: $((after - before))" | tee "$OUT/summary.txt"
$CLI -e "show version" >/dev/null 2>&1 && echo "DataNode alive after the test" | tee -a "$OUT/summary.txt"
grep 'device failed' "$LOG" | tail -n $((after - before)) | sed 's/.*WARN *//' | cut -c1-220 > "$OUT/fallback_log.txt"
