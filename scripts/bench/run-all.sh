#!/bin/bash
# Runs the comparison of the in-DataNode GPU UDFs with the AINode baselines.
#
# Usage: run-all.sh RESULTS_DIR [phase...]
#   phases: load, latency, forecast, serde, baselines, batch, series, concurrency, ingest (default: all but load,
#   forecast, serde, baselines and batch)
# Needs: the DataNode started by scripts/iotdb/deploy-udfs.sh with UDF_TIMING=$TIMING_DIR/udf_timing.csv,
# AINode started with STRAND_AINODE_TIMING=$TIMING_DIR/ainode_timing.csv and the baselines registered
# (scripts/ainode/build-models.sh), the TSB-AD series loaded (root.tsbad.*, by python/iotdb/validate_tsbad.py)
# and the k-Shape series (root.ksval.*, by python/iotdb/validate_baselines.py kshape-data).
# Environment: IOTDB_HOME, HARNESS_CP (classes of bench/ plus $IOTDB_HOME/lib/*), TIMING_DIR, TSBAD_DIR, TSBAD_LIST;
# STUMPY=0 leaves out the stumpy.gpu_stump baselines (for an AINode without stumpy and numba-cuda).
# For a client on another host: BENCH_HOST / BENCH_PORT (the DataNode's client address, for example an SSH
# tunnel), REMOTE=1 (statements go through the harness instead of IoTDB's CLI, and no resources are sampled:
# run sample.sh on the database host). An SSH tunnel must disable Nagle's algorithm, which OpenSSH does only for
# sessions with a terminal: `ssh -f -tt -R 16667:127.0.0.1:6667 CLIENT_HOST sleep 86400`, not `ssh -N -R ...`;
# otherwise results of 10,000 rows and more wait about 40 ms per query for the client's delayed ACK.
set -euo pipefail

OUT=$1; shift
PHASES=${*:-latency series concurrency ingest}
mkdir -p "$OUT"
H="java -Dbench.host=${BENCH_HOST:-127.0.0.1} -Dbench.port=${BENCH_PORT:-6667} -cp $HARNESS_CP ai.beestream.strand.bench.Harness"
if [ -n "${REMOTE:-}" ]; then
  CLI="$H exec"
else
  CLI="$IOTDB_HOME/sbin/start-cli.sh -h 127.0.0.1 -p 6667 -u root -pw root"
fi
UT=$TIMING_DIR/udf_timing.csv
AT=$TIMING_DIR/ainode_timing.csv
T0=1700000000000

sampler() { [ -n "${REMOTE:-}" ] && return 0; "$(dirname "$0")/sample.sh" "$OUT/resources_$1.csv" & echo $! > "$OUT/.sampler"; }
stop_sampler() { [ -n "${REMOTE:-}" ] && return 0; kill "$(cat "$OUT/.sampler")" 2>/dev/null || true; }

# a forecast context of the last $2 points of series $1 (1 s steps from T0)
ctx() { echo "SELECT time, v FROM bench WHERE device = '$1' AND time >= $((T0 + ($3 - $2) * 1000))"; }

for phase in $PHASES; do
case $phase in
load)
  $H load --lengths 1000,10000,100000,1000000,5000000
  $H load --lengths 2048 --series 64
  $H loadwide --length 2048 --columns 256
  $H loadcsv --dir "$TSBAD_DIR" --list "$TSBAD_LIST"
  ;;

latency)
  # one query at a time: series length and workload; the first of each group is the reference for the others
  S=$OUT/spec_latency.tsv; : > "$S"
  for n in 1000 10000 100000 1000000; do
    for det in sub_pca matrixprofile; do
      g="anomaly_${det}_$n"
      printf '%s\t%s\t%s\t%s\n' "udtf:$det:$n" "$g" tree "select anomaly_gpu(v, 'method'='$det') from root.bench.n${n}_0" >> "$S"
      printf '%s\t%s\t%s\t%s\n' "table:$det:$n" "$g" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => '$det')" >> "$S"
      # AINode: no request over 16.4 MB, and the result serialisation grows quadratically
      { [ $n -le 100000 ] || [ -n "${AINODE_1M:-}" ]; } && printf '%s\t%s\t%s\t%s\t%s\n' "ainode:$det:$n" "$g" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=$det)" $([ $n -ge 100000 ] && echo 3 || echo 5) >> "$S"
    done
  done
  for n in 1000 10000 100000; do
    printf '%s\t%s\t%s\t%s\n' "udtf:sub_knn:$n" "anomaly_sub_knn_$n" tree "select anomaly_gpu(v, 'method'='sub_knn') from root.bench.n${n}_0" >> "$S"
    printf '%s\t%s\t%s\t%s\n' "table:sub_knn:$n" "anomaly_sub_knn_$n" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => 'sub_knn')" >> "$S"
    printf '%s\t%s\t%s\t%s\t%s\n' "ainode:sub_knn:$n" "anomaly_sub_knn_$n" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=sub_knn)" $([ $n -ge 100000 ] && echo 3 || echo 5) >> "$S"
  done
  # k-Shape: windows of the synthetic shape series (validate_baselines.py kshape-data) and of the long benchmark series
  for spec in "m1000_l128 128 4" "m3000_l256 256 8" "m1500_l512 512 6" "m800_l1024 1024 6"; do
    set -- $spec
    printf '%s\t%s\t%s\t%s\n' "udtf:kshape:$1" "kshape_$1" tree "select kshape_gpu(s, 'l'='$2', 'k'='$3') from root.ksval.$1" >> "$S"
  done
  for n in 1000000 5000000; do
    printf '%s\t%s\t%s\t%s\t%s\n' "udtf:kshape:n$n" "kshape_n$n" tree "select kshape_gpu(v, 'l'='256', 'k'='8') from root.bench.n${n}_0" 3 >> "$S"
    printf '%s\t%s\t%s\t%s\t%s\n' "udtf:cluster:n$n" "cluster_n$n" tree "select cluster_gpu(v, 'l'='256', 'k'='8') from root.bench.n${n}_0" 3 >> "$S"
  done
  # forecasting, 96 steps, one series, context of c points (AINode's forecast keeps the last 2880)
  for c in 512 2048 8192; do
    q=$(ctx n10000_0 $c 10000)
    printf '%s\t%s\t%s\t%s\n' "jitcast:chronos2:$c" "forecast_$c" table "SELECT * FROM jitcast_forecast(targets => ($q), model_id => 'chronos-2', output_length => 96)" >> "$S"
    printf '%s\t%s\t%s\t%s\n' "ainode-builtin:chronos2:$c" "forecast_$c" table "SELECT * FROM forecast(targets => ($q), model_id => 'chronos2', output_length => 96)" >> "$S"
    printf '%s\t%s\t%s\t%s\n' "ainode-official:chronos2:$c" "forecast_$c" table "SELECT * FROM forecast(targets => ($q), model_id => 'chronos2_official', output_length => 96)" >> "$S"
    printf '%s\t%s\t%s\t%s\n' "jitcast:timestral5m:$c" "forecast_t_$c" table "SELECT * FROM jitcast_forecast(targets => ($q), model_id => 'Timestral-5M', output_length => 96)" >> "$S"
  done
  $CLI -sql_dialect table -e "LOAD MODEL chronos2 TO DEVICES '0'" >/dev/null 2>&1 || true
  sleep 30
  sampler latency
  $H run --spec "$S" --reps 5 --out "$OUT/latency.csv" --udf-timing "$UT" --ainode-timing "$AT"
  stop_sampler
  ;;

forecast)
  # the three jitcast models against their reference PyTorch engines on AINode (timestral_official,
  # tirex2_official) and Chronos-2 against AINode's built-in model; TIREX_MODEL is jitcast's TiRex-2 file
  S=$OUT/spec_forecast.tsv; : > "$S"
  for c in 512 2048 8192; do
    q=$(ctx n10000_0 $c 10000)
    for m in "chronos2 chronos-2 chronos2" "timestral5m Timestral-5M timestral_official" "tirex2 ${TIREX_MODEL:?set TIREX_MODEL} tirex2_official"; do
      set -- $m
      printf '%s\t%s\t%s\t%s\n' "jitcast:$1:$c" "fm_$1_$c" table "SELECT * FROM jitcast_forecast(targets => ($q), model_id => '$2', output_length => 96)" >> "$S"
      printf '%s\t%s\t%s\t%s\n' "ainode:$1:$c" "fm_$1_$c" table "SELECT * FROM forecast(targets => ($q), model_id => '$3', output_length => 96)" >> "$S"
    done
  done
  $CLI -sql_dialect table -e "LOAD MODEL chronos2 TO DEVICES '0'" >/dev/null 2>&1 || true
  sleep 30
  sampler forecast
  $H run --spec "$S" --reps 5 --out "$OUT/forecast.csv" --udf-timing "$UT" --ainode-timing "$AT"
  stop_sampler
  ;;
serde)
  # anomaly scores with AINode's result conversion vectorised (AINode started with STRAND_AINODE_FAST_SERDE=1),
  # against the table function in the same run; 1M points only for Sub_PCA and MatrixProfile
  S=$OUT/spec_serde.tsv; : > "$S"
  for n in 1000 10000 100000 1000000; do
    for det in sub_pca matrixprofile sub_knn; do
      [ $det = sub_knn ] && [ $n -ge 1000000 ] && continue
      g="serde_${det}_$n"
      printf '%s\t%s\t%s\t%s\n' "table:$det:$n" "$g" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => '$det')" >> "$S"
      printf '%s\t%s\t%s\t%s\t%s\n' "ainode-fastserde:$det:$n" "$g" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=$det)" $([ $n -ge 100000 ] && echo 3 || echo 5) >> "$S"
    done
  done
  sampler serde
  $H run --spec "$S" --reps 5 --out "$OUT/serde.csv" --udf-timing "$UT" --ainode-timing "$AT"
  stop_sampler
  ;;
baselines)
  # stronger AINode baselines: Sub-PCA and MatrixProfile with the TornadoVM algorithms in PyTorch
  # (tsbad_gpu algorithm=tornado), and the three forecasting models' reference engines eager and compiled
  # (<name>_official, <name>_compiled); TIREX_MODEL is jitcast's TiRex-2 file
  S=$OUT/spec_baselines.tsv; : > "$S"
  for n in 1000 10000 100000 1000000; do
    for det in sub_pca matrixprofile; do
      [ $det = matrixprofile ] && [ $n -ge 1000000 ] && continue
      g="bl_${det}_$n"; r=$([ $n -ge 100000 ] && echo 3 || echo 5)
      printf '%s\t%s\t%s\t%s\n' "table:$det:$n" "$g" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => '$det')" >> "$S"
      printf '%s\t%s\t%s\t%s\t%s\n' "ainode:$det:$n" "$g" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=$det)" $r >> "$S"
      printf '%s\t%s\t%s\t%s\t%s\n' "ainode-tornado:$det:$n" "$g" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=$det, algorithm=tornado)" $r >> "$S"
      # MatrixProfile with stumpy's own GPU implementation (stumpy.gpu_stump)
      if [ $det = matrixprofile ] && [ "${STUMPY:-1}" = 1 ]; then
        printf '%s\t%s\t%s\t%s\t%s\n' "ainode-stumpy:$det:$n" "$g" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=$det, algorithm=stumpy)" $r >> "$S"
      fi
    done
  done
  # MatrixProfile on a million points: the table function against stumpy.gpu_stump and TSB-AD's GEMM detector
  if [ "${STUMPY:-1}" = 1 ]; then
    g=bl_matrixprofile_1000000
    printf '%s\t%s\t%s\t%s\t%s\n' "table:matrixprofile:1000000" "$g" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n1000000_0'), method => 'matrixprofile')" 3 >> "$S"
    printf '%s\t%s\t%s\t%s\t%s\n' "ainode-stumpy:matrixprofile:1000000" "$g" tree "call inference(tsbad_gpu, \"select v from root.bench.n1000000_0\", method=matrixprofile, algorithm=stumpy)" 2 >> "$S"
    printf '%s\t%s\t%s\t%s\t%s\n' "ainode:matrixprofile:1000000" "$g" tree "call inference(tsbad_gpu, \"select v from root.bench.n1000000_0\", method=matrixprofile)" 3 >> "$S"
  fi
  for c in 512 2048 8192; do
    q=$(ctx n10000_0 $c 10000)
    for m in "chronos2 chronos-2 chronos2_official chronos2_compiled" "timestral5m Timestral-5M timestral_official timestral_compiled" "tirex2 ${TIREX_MODEL:?set TIREX_MODEL} tirex2_official tirex2_compiled"; do
      set -- $m
      printf '%s\t%s\t%s\t%s\n' "jitcast:$1:$c" "blf_$1_$c" table "SELECT * FROM jitcast_forecast(targets => ($q), model_id => '$2', output_length => 96)" >> "$S"
      printf '%s\t%s\t%s\t%s\n' "ainode-eager:$1:$c" "blf_$1_$c" table "SELECT * FROM forecast(targets => ($q), model_id => '$3', output_length => 96)" >> "$S"
      printf '%s\t%s\t%s\t%s\t%s\n' "ainode-compiled:$1:$c" "blf_$1_$c" table "SELECT * FROM forecast(targets => ($q), model_id => '$4', output_length => 96)" 7 >> "$S"
    done
  done
  sampler baselines
  $H run --spec "$S" --reps 5 --out "$OUT/baselines.csv" --udf-timing "$UT" --ainode-timing "$AT"
  stop_sampler
  ;;
batch)
  # forecast batch size: B series of 2,048 points forecast in one call. AINode's forecast function and CALL
  # INFERENCE take one series per request, so the comparison is of the engines: jitcast_forecast gets the series
  # as the columns of one partition (table aieval.wide, loaded by the load phase) and its forward pass is the
  # "forecast" stage of the UDF timing; python/iotdb/batch_engines.py calls each reference engine, eager and
  # compiled, with the same batch in AINode's environment. The first run of each B is the first of its input
  # shape, which jitcast's plans and torch.compile's static graphs compile for.
  S=$OUT/spec_batch.tsv; : > "$S"
  for b in 1 8 64 256; do
    cols=$(for i in $(seq 0 $((b - 1))); do printf 'v%d,' $i; done); cols=${cols%,}
    q="SELECT time, $cols FROM wide WHERE device = 'w2048'"
    for m in "chronos2 chronos-2" "timestral5m Timestral-5M" "tirex2 ${TIREX_MODEL:?set TIREX_MODEL}"; do
      set -- $m
      printf '%s\t%s\t%s\t%s\n' "jitcast:$1:b$b" "batch_$1_$b" table "SELECT * FROM jitcast_forecast(targets => ($q), model_id => '$2', output_length => 96)" >> "$S"
    done
  done
  sampler batch
  $H run --spec "$S" --reps 5 --out "$OUT/batch.csv" --udf-timing "$UT" --ainode-timing "$AT"
  "${AINODE_HOME:-$HOME/strand-work/ainode}/venv/bin/python" "$(dirname "$0")/../../python/iotdb/batch_engines.py" "$OUT/batch_engines.csv" > "$OUT/batch_engines.log" 2>&1
  stop_sampler
  ;;

series)
  # number of series in one query: PARTITION BY device over 1, 8 and 64 series of 2048 points
  S=$OUT/spec_series.tsv; : > "$S"
  for k in 1 8 64; do
    devs=$(for i in $(seq 0 $((k - 1))); do printf "'n2048_%d'," $i; done); devs=${devs%,}
    q="SELECT time, device, v FROM bench WHERE device IN ($devs)"
    printf '%s\t%s\t%s\t%s\n' "jitcast:chronos2:x$k" "series_fc_$k" table "SELECT * FROM jitcast_forecast(targets => ($q) PARTITION BY device, model_id => 'chronos-2', output_length => 96)" >> "$S"
    printf '%s\t%s\t%s\t%s\n' "ainode-builtin:chronos2:x$k" "series_fc_$k" table "SELECT * FROM forecast(targets => ($q) PARTITION BY device, model_id => 'chronos2', output_length => 96)" >> "$S"
    printf '%s\t%s\t%s\t%s\n' "table:sub_pca:x$k" "series_ad_$k" table "SELECT * FROM anomaly_gpu(targets => ($q) PARTITION BY device, method => 'sub_pca')" >> "$S"
  done
  sampler series
  $H run --spec "$S" --reps 5 --out "$OUT/series.csv" --udf-timing "$UT" --ainode-timing "$AT"
  stop_sampler
  ;;

concurrency)
  # concurrent clients, each repeating one small query
  sampler concurrency
  C=$OUT/concurrency.csv
  [ -f "$C" ] || echo "query,threads,queries,errors,queries_per_s,p50_s,p95_s,wall_s,max_s" > "$C"
  q=$(ctx n10000_0 2048 10000)
  $H concurrent --dialect table --threads 1,4,16 --seconds 20 --out "$C" --tag jitcast_forecast_2048 \
     --sql "SELECT * FROM jitcast_forecast(targets => ($q), model_id => 'chronos-2', output_length => 96)"
  $H concurrent --dialect table --threads 1,4,16 --seconds 20 --out "$C" --tag ainode_forecast_2048 \
     --sql "SELECT * FROM forecast(targets => ($q), model_id => 'chronos2', output_length => 96)"
  $H concurrent --dialect table --threads 1,4,16 --seconds 20 --out "$C" --tag anomaly_gpu_table_10k \
     --sql "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n10000_0'), method => 'sub_pca')"
  $H concurrent --dialect tree --threads 1,4,16 --seconds 20 --out "$C" --tag ainode_tsbad_10k \
     --sql "call inference(tsbad_gpu, \"select v from root.bench.n10000_0\", method=sub_pca)"
  $H concurrent --dialect tree --threads 1,4,16 --seconds 20 --out "$C" --tag ainode_tsbad_tornado_10k \
     --sql "call inference(tsbad_gpu, \"select v from root.bench.n10000_0\", method=sub_pca, algorithm=tornado)"
  stop_sampler
  ;;

ingest)
  # ingestion at full speed (4 writers) alone and while 4 clients run analytics, 20 s each; before each run the
  # written data is dropped and the DataNode flushed, so that memtable pressure (IoTDB's write throttling) is
  # the same for every run; idle runs first and last show the drift
  sampler ingest
  q=$(ctx n10000_0 2048 10000)
  reset() { $CLI -e "DELETE DATABASE root.ingest" >/dev/null 2>&1 || true; $CLI -e "FLUSH" >/dev/null 2>&1 || true; sleep 10; }
  with() { # name dialect sql
    reset
    $H concurrent --dialect "$2" --threads 4 --seconds 25 --out "$OUT/ingest_load.csv" --tag "$1" --sql "$3" &
    local L=$!; sleep 3
    $H ingest --seconds 20 --threads 4 --batch 10000 --out "$OUT/ingest_$1.csv"; wait $L
  }
  reset; $H ingest --seconds 20 --threads 4 --batch 10000 --out "$OUT/ingest_idle_first.csv"
  with anomaly_gpu_table table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n100000_0'), method => 'sub_pca')"
  with ainode_tsbad tree "call inference(tsbad_gpu, \"select v from root.bench.n${AINODE_INGEST_N:-10000}_0\", method=sub_pca)"
  with jitcast_forecast table "SELECT * FROM jitcast_forecast(targets => ($q), model_id => 'chronos-2', output_length => 96)"
  with ainode_forecast table "SELECT * FROM forecast(targets => ($q), model_id => 'chronos2', output_length => 96)"
  reset; $H ingest --seconds 20 --threads 4 --batch 10000 --out "$OUT/ingest_idle_last.csv"
  stop_sampler
  ;;
esac
done
