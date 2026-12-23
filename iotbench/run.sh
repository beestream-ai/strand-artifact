#!/bin/bash
# Table 7: 16 clients running one analytical query, with and without IoT-Benchmark's mixed workload (called by
# ../run.sh iotbench). ROUNDS (3) and SECONDS_EACH (20) set the length; THREADS="default 1" repeats AINode's rows
# with one CPU thread per request.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
RUN=$ARTIFACT/run.sh; IB=$WORK/iot-benchmark; OUT=$RESULTS/iotbench; SEC=${SECONDS_EACH:-20}
[ -x "$IB/benchmark.sh" ] || { echo "run ./setup.sh iotbench first" >&2; exit 1; }
mkdir -p "$OUT/cells"; rm -f "$OUT/intervals.csv"
CLI="$IOTDB_HOME/sbin/start-cli.sh -h 127.0.0.1 -p 6667 -u root -pw root"
H="java -cp $HARNESS_CP ai.beestream.strand.bench.Harness"
T0=1700000000000
drop() { for g in 0 1 2 3 4 5 6 7 8 9; do $CLI -sql_dialect table -e "DROP DATABASE IF EXISTS iotb_g_$g" >/dev/null 2>&1 || true; done; }
ticks() { local t=0 p s; for p in "$@"; do s=$(cut -d' ' -f14,15 "/proc/$p/stat" 2>/dev/null || echo "0 0"); set -- $s; t=$((t + $1 + $2)); done; echo $t; }
sql() {
  local p="SELECT time, v FROM bench WHERE device = 'n10000_0'"; local c="$p AND time >= $((T0 + (10000 - 2048) * 1000))"
  case $1 in
    strand_subpca) D=table Q="SELECT * FROM anomaly_gpu(targets => ($p), method => 'sub_pca')";;
    ainode_same) D=tree Q="call inference(tsbad_gpu, \"select v from root.bench.n10000_0\", method=sub_pca, algorithm=tornado)";;
    ainode_gemm) D=tree Q="call inference(tsbad_gpu, \"select v from root.bench.n10000_0\", method=sub_pca)";;
    strand_forecast) D=table Q="SELECT * FROM jitcast_forecast(targets => ($c), model_id => 'chronos-2', output_length => 96)";;
    ainode_forecast) D=table Q="SELECT * FROM forecast(targets => ($c), model_id => 'chronos2', output_length => 96)";;
  esac; }

interval() { # threads round query clients ingest
  local d=$OUT/cells/$1_r$2_$3_c$4_i$5 bench= dn an d0 a0 t0 d1 a1 t1 f
  rm -rf "$d"; mkdir -p "$d"
  dn=$(pgrep -f '[o]rg.apache.iotdb.db.service.DataNode' | head -1); an=$(pgrep -f "[${AINODE_HOME:0:1}]${AINODE_HOME:1}/venv/bin/python" | tr '\n' ' ')
  if [ "$5" = 1 ]; then
    cp -R "$IB/conf" "$d/conf"
    { cat "$ARTIFACT/iotbench/base.properties" "$ARTIFACT/iotbench/mixed.properties"; echo "DB_NAME=iotb"; echo "TEST_DATA_PERSISTENCE=CSV"; echo "TEST_MAX_TIME=$(((SEC + 18) * 1000))"; } > "$d/conf/config.properties"
    (cd "$IB" && exec bash benchmark.sh -cf "$d/conf" > "$d/benchmark.log" 2>&1 < /dev/null) & bench=$!
    for _ in $(seq 120); do f=$(ls "$d"/data/csv/*DETAIL.csv 2>/dev/null || true); [ -n "$f" ] && [ "$(wc -l < "$f")" -gt 2 ] && break; sleep 0.5; done
    sleep 12
  fi
  d0=$(ticks $dn); a0=$(ticks $an); t0=$(date +%s%3N)
  if [ "$3" = none ]; then sleep "$SEC"; else sql "$3"; $H concurrent --dialect $D --threads "$4" --seconds "$SEC" --out "$d/analytics.csv" --tag "$3" --sql "$Q" > "$d/analytics.log" 2>&1; fi
  t1=$(date +%s%3N); d1=$(ticks $dn); a1=$(ticks $an)
  echo "$1,$2,$3,$4,$5,$t0,$t1,$(awk -v d=$((d1 - d0)) -v a=$((a1 - a0)) -v ms=$((t1 - t0)) -v hz="$(getconf CLK_TCK)" 'BEGIN{printf "%.2f,%.2f", d/hz/(ms/1000), a/hz/(ms/1000)}')" >> "$OUT/intervals.csv"
  if [ -n "$bench" ]; then wait "$bench" || echo "IoT-Benchmark failed; see $d/benchmark.log" >&2; gzip -f "$d"/data/csv/*DETAIL.csv; drop; fi; }

for threads in ${THREADS:-default}; do
  "$RUN" stop; if [ "$threads" = default ]; then "$RUN" start; else AINODE_THREADS=$threads "$RUN" start; fi
  $CLI -sql_dialect table -e "LOAD MODEL chronos2 TO DEVICES '0'" >/dev/null 2>&1 || true; sleep 20; drop
  tags="ainode_gemm ainode_same ainode_forecast"; [ "$threads" = default ] && tags="strand_subpca strand_forecast $tags"
  for t in $tags; do sql $t; $H concurrent --dialect $D --threads 16 --seconds 5 --out "$OUT/warm-up.csv" --tag $t --sql "$Q" > /dev/null 2>&1; done
  for r in $(seq "${ROUNDS:-3}"); do echo "iotbench: AINode threads $threads, round $r"
    interval "$threads" "$r" none 0 1
    for t in $tags; do if [ $((r % 2)) = 1 ]; then o="0 1"; else o="1 0"; fi; for i in $o; do interval "$threads" "$r" "$t" 16 "$i"; done; done
  done
done
"$AINODE_HOME/venv/bin/python" "$ARTIFACT/iotbench/summarise.py" "$OUT"
