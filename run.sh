#!/bin/bash
# Runs the experiments of the paper on one host, after ./setup.sh. Results go to $RESULTS (default $WORK/results);
# ./tables.py --mine $RESULTS prints them next to the paper's.
#
#   ./run.sh start          starts IoTDB with Strand, and AINode with the baselines; registers both once
#   ./run.sh stop           stops them
#   ./run.sh load           writes the synthetic series (less than a minute)
#   ./run.sh quick          a first look: one short round of the main comparison (about 5 minutes)
#   ./run.sh rounds [N]     Tables 2-6, Figures 4 and 7, ingestion: N rounds (default 5; about half an hour each)
#   ./run.sh matrixprofile [N]  MatrixProfile from 100,000 points up, and pyscamp (Tables 2-5)
#   ./run.sh context [N]    the 8,192-point rows of Table 6
#   ./run.sh iotbench [N]   Table 7
#   ./run.sh accuracy       Strand's anomaly scores against TSB-AD's CPU detectors (Section 7.9)
#   ./run.sh gil            AINode's detector with and without Python's global interpreter lock (Section 7.6)
#   ./run.sh all            load, rounds, matrixprofile, context
# start is called by every experiment when IoTDB is not running.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CLI="$IOTDB_HOME/sbin/start-cli.sh -h 127.0.0.1 -p 6667 -u root -pw root"
H="java -cp $HARNESS_CP ai.beestream.strand.bench.Harness"
PY=$AINODE_HOME/venv/bin/python
T0=1700000000000
mkdir -p "$TIMING_DIR" "$RESULTS"

die() { echo "ERROR: $*" >&2; exit 1; }
wait_for() { local what=$1 n=$2; shift 2; for _ in $(seq "$n"); do "$@" >/dev/null 2>&1 && return 0; sleep 1; done; die "$what did not start; see $IOTDB_HOME/logs, $IOTDB_HOME/dn.out and $AINODE_HOME/logs"; }
port() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
database_up() { $CLI -e "show version" 2>/dev/null | grep -q Version; }
ainode_up() { $CLI -e "show ainodes" 2>/dev/null | grep -q Running; }
models_up() { local m; m=$($CLI -e "show models" 2>/dev/null); grep -q tsbad_gpu <<< "$m" && grep -q chronos2_compiled <<< "$m" && grep -q timestral_compiled <<< "$m"; }

stop() {
  bash "$AINODE_HOME/sbin/stop-ainode.sh" 2>/dev/null || true
  "$IOTDB_HOME/sbin/stop-datanode.sh" >/dev/null 2>&1 || true; sleep 5
  "$IOTDB_HOME/sbin/stop-confignode.sh" >/dev/null 2>&1 || true
  for _ in $(seq 60); do port 6667 || port 10710 || break; sleep 1; done; echo "stopped"; }

start() {
  [ -x "$PY" ] && [ -d "$IOTDB_HOME" ] && [ -d "$STRAND_HOME" ] || die "run ./setup.sh all first"
  if database_up; then echo "IoTDB is already running"; else
    echo "starting IoTDB with Strand"
    port 10710 || "$IOTDB_HOME/sbin/start-confignode.sh" -d >/dev/null 2>&1
    wait_for ConfigNode 90 port 10710
    UDF_TIMING=$TIMING_DIR/udf_timing.csv EXTRA_JVM_OPTS="-Dtornado.device.memory=$DEVICE_MEMORY -Dstrand.gpu.slots=${GPU_SLOTS:-4}" \
      bash "$ARTIFACT/scripts/iotdb/deploy-udfs.sh" "$STRAND_HOME/lib/strand-0.1.1.jar" "$IOTDB_HOME" > "$WORK/deploy.log" 2>&1 || { tail -20 "$WORK/deploy.log"; die "see $WORK/deploy.log"; }
    wait_for DataNode 120 database_up
  fi
  if ainode_up && port 10810; then echo "AINode is already running"; else
    echo "starting AINode"
    ${AINODE_THREADS:+env OMP_NUM_THREADS=$AINODE_THREADS OPENBLAS_NUM_THREADS=$AINODE_THREADS} env STRAND_AINODE_TIMING="$TIMING_DIR/ainode_timing.csv" bash "$AINODE_HOME/sbin/start-ainode.sh"
    wait_for AINode 240 ainode_up; wait_for "AINode's port" 120 port 10810
  fi
  models_up || register; }

register() { # the baselines: TSB-AD's detectors, and each model's reference engine, eager and compiled
  echo "registering AINode's baselines"
  local build="$ARTIFACT/scripts/ainode/build-models.sh" log=$WORK/register.log
  env TSBAD_SRC="$SOURCES/TSB-AD" CHRONOS_SRC="$SOURCES/chronos-forecasting" CHRONOS_CKPT="$JITCAST_MODELS/chronos-2" \
    TIMESTRAL_SRC="$SOURCES/timestral" TIMESTRAL_CKPT="$JITCAST_MODELS/Timestral-5M" bash "$build" "$WORK/ainode-models" > "$log" 2>&1 || { tail -20 "$log"; die "see $log"; }
  if [ -x "$CUDA_HOME/bin/nvcc" ]; then   # its recurrent layers are compiled for this GPU, about a minute
    env TIREX_SRC="$SOURCES/tirex-2" TIREX_CKPT="$SOURCES/tirex2-checkpoint" TIREX_CUDA_HOME="$CUDA_HOME" \
      TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)" bash "$build" "$WORK/ainode-models" >> "$log" 2>&1 ||
      echo "NOTE: TiRex-2's reference engine was not built, so its AINode rows will be missing; see $log (is CUDA_HOME a toolkit this driver supports?)" >&2
  else echo "NOTE: no CUDA toolkit in CUDA_HOME, so TiRex-2's AINode rows will be missing" >&2; fi
  $CLI -e "show models" 2>/dev/null | grep user_defined; }

restart() { stop; start; }

warm() { $CLI -sql_dialect table -e "LOAD MODEL chronos2 TO DEVICES '0'" >/dev/null 2>&1 || true; sleep 20; }

load() {
  start; $H load --lengths 1000,10000,100000,1000000,5000000; $H load --lengths 2048 --series 64; $H loadwide --length 2048 --columns 256
  PYTHONPATH="$AINODE_HOME/pkg" "$PY" "$ARTIFACT/python/iotdb/validate_baselines.py" kshape-data; }
loaded() { $CLI -sql_dialect table -e "SELECT count(*) FROM aieval.wide" 2>/dev/null | grep -q 2048 || die "run ./run.sh load first"; }

export AINODE_1M=1 STUMPY=${STUMPY:-0}          # a million points on AINode; stumpy's column was dropped from the paper
row() { printf '%s\t%s\t%s\t%s\t%s\n' "$@"; }
spec_rounds() { # name rounds spec-file
  local d=$RESULTS/$1; mkdir -p "$d"; cp "$3" "$d/spec.tsv"
  for r in $(seq "$2"); do mkdir -p "$d/r$r"; rm -f "$d/r$r/latency.csv"; echo "$1: round $r of $2"; : > "$TIMING_DIR/udf_timing.csv"; : > "$TIMING_DIR/ainode_timing.csv"
    $H run --spec "$d/spec.tsv" --reps 5 --out "$d/r$r/latency.csv" --udf-timing "$TIMING_DIR/udf_timing.csv" --ainode-timing "$TIMING_DIR/ainode_timing.csv" > "$d/r$r/run.log" 2>&1; done; }

quick() {
  start; database_up; $CLI -sql_dialect table -e "SELECT count(*) FROM aieval.bench WHERE device = 'n100000_0'" 2>/dev/null | grep -q 100000 || $H load --lengths 10000,100000
  warm; local s=$WORK/quick.tsv t=$((T0 + (10000 - 2048) * 1000)) n; : > "$s"
  for n in 10000 100000; do
    row "table:sub_pca:$n" "pca_$n" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => 'sub_pca')" 5 >> "$s"
    row "ainode:sub_pca:$n" "pca_$n" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=sub_pca)" 5 >> "$s"
    row "ainode-tornado:sub_pca:$n" "pca_$n" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=sub_pca, algorithm=tornado)" 5 >> "$s"
    row "table:matrixprofile:$n" "mp_$n" table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => 'matrixprofile')" 5 >> "$s"
    row "ainode:matrixprofile:$n" "mp_$n" tree "call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=matrixprofile)" 5 >> "$s"
  done
  local q="SELECT time, v FROM bench WHERE device = 'n10000_0' AND time >= $t"
  row "jitcast:chronos2:2048" fc_2048 table "SELECT * FROM jitcast_forecast(targets => ($q), model_id => 'chronos-2', output_length => 96)" 5 >> "$s"
  row "ainode-builtin:chronos2:2048" fc_2048 table "SELECT * FROM forecast(targets => ($q), model_id => 'chronos2', output_length => 96)" 5 >> "$s"
  row "ainode-compiled:chronos2:2048" fc_2048 table "SELECT * FROM forecast(targets => ($q), model_id => 'chronos2_compiled', output_length => 96)" 7 >> "$s"
  spec_rounds quick 2 "$s"
  local c=$RESULTS/quick/concurrency.csv; echo "query,threads,queries,errors,queries_per_s,p50_s,p95_s,wall_s,max_s" > "$c"
  $H concurrent --dialect table --threads 1,16 --seconds 10 --out "$c" --tag anomaly_gpu_table_10k --sql "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n10000_0'), method => 'sub_pca')"
  $H concurrent --dialect tree --threads 1,16 --seconds 10 --out "$c" --tag ainode_tsbad_tornado_10k --sql "call inference(tsbad_gpu, \"select v from root.bench.n10000_0\", method=sub_pca, algorithm=tornado)"
  "${ARTIFACT_PYTHON:-$PY}" "$ARTIFACT/tables.py" --quick "$RESULTS/quick"; }

rounds() { # every round is a full pass; tables.py leaves the first, on a freshly started DataNode, out of the medians
  restart; loaded; warm; bash "$ARTIFACT/scripts/bench/rounds.sh" "$RESULTS/rounds" "${1:-5}" ${PHASES:-latency baselines batch series concurrency ingest}; }

cooled() { # wait until the GPU is at $COOL_C or below, at most five minutes, so that heat does not lower its clock
  for _ in $(seq 150); do [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | head -1)" -le "${COOL_C:-68}" ] && return 0; sleep 2; done; echo "NOTE: the GPU is still above ${COOL_C:-68} C"; }

matrixprofile() { # the series lengths from 100,000 points up, and pyscamp at every length; every query starts on a cooled GPU
  start; loaded; local d=$RESULTS/matrixprofile/rounds n q r g; mkdir -p "$d"; : > "$d/spec.tsv"
  one() { row "$1:matrixprofile:$n" "mp_$n" "$2" "$3" "$4" >> "$d/spec.tsv"; }
  for n in 1000 10000 100000 1000000; do g="call inference(tsbad_gpu, \"select v from root.bench.n${n}_0\", method=matrixprofile"
    if [ $n -ge 100000 ]; then
      one table table "SELECT * FROM anomaly_gpu(targets => (SELECT time, v FROM bench WHERE device = 'n${n}_0'), method => 'matrixprofile')" 5
      one ainode tree "$g)" $([ $n = 1000000 ] && echo 2 || echo 3); fi
    [ $n = 100000 ] && one ainode-tornado tree "$g, algorithm=tornado)" 3
    if "$PY" -c "import pyscamp" 2>/dev/null; then one ainode-scamp-double tree "$g, algorithm=scamp, precision=double)" 3; fi; done
  for r in $(seq "${1:-5}"); do mkdir -p "$d/r$r"; rm -f "$d/r$r/latency.csv"; echo "matrixprofile: round $r of ${1:-5}"; : > "$TIMING_DIR/udf_timing.csv"; : > "$TIMING_DIR/ainode_timing.csv"
    while IFS= read -r q; do printf '%s\n' "$q" > "$WORK/one.tsv"; rm -f "$WORK/one.csv"; cooled
      $H run --spec "$WORK/one.tsv" --reps 5 --out "$WORK/one.csv" --udf-timing "$TIMING_DIR/udf_timing.csv" --ainode-timing "$TIMING_DIR/ainode_timing.csv" < /dev/null >> "$d/r$r/run.log" 2>&1
      if [ -s "$d/r$r/latency.csv" ]; then tail -n +2 "$WORK/one.csv" >> "$d/r$r/latency.csv"; else cp "$WORK/one.csv" "$d/r$r/latency.csv"; fi; done < "$d/spec.tsv"; done; }

context() { # CALL INFERENCE passes AINode the whole context; its forecast function keeps the last 2,880 points
  start; loaded; local s=$WORK/context.tsv n=${1:-5} c t m k; : > "$s"
  for c in 2048 8192; do t=$((T0 + (10000 - c) * 1000))
    for m in "chronos2 chronos-2" "timestral5m Timestral-5M" "tirex2 $TIREX_MODEL"; do set -- $m
      row "jitcast:$1:$c" "ctx_$1_$c" table "SELECT * FROM jitcast_forecast(targets => (SELECT time, v FROM bench WHERE device = 'n10000_0' AND time >= $t), model_id => '$2', output_length => 96)" 7 >> "$s"
      [ "$1" = tirex2 ] && [ ! -x "$CUDA_HOME/bin/nvcc" ] && continue
      for k in official compiled; do row "ci-$k:$1:$c" "ctx_$1_$c" tree "call inference(${1%5m}_$k, \"select v from root.bench.n10000_0 where time >= $t\", outputLength=96)" 7 >> "$s"; done; done; done
  spec_rounds full_context "$n" "$s"; }

gil() {
  local d=$WORK/gil; mkdir -p "$d"
  if [ ! -x "$d/env/bin/python" ]; then "$UV" venv -q -p 3.14.8+freethreaded "$d/env"
    "$UV" pip install -q -p "$d/env/bin/python" torch==2.14.1 --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"; "$UV" pip install -q -p "$d/env/bin/python" numpy; fi
  mkdir -p "$RESULTS/gil_free"; rm -f "$RESULTS/gil_free/probe.csv"
  for r in 1 2 3; do for g in 1 0; do for o in 1 default; do
    env PYTHON_GIL=$g $([ $o = 1 ] && echo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1) "$d/env/bin/python" "$ARTIFACT/python/iotdb/gil_free_probe.py" "$ARTIFACT/ainode/models/tsbad_gpu" "$RESULTS/gil_free/probe.csv" $r --seconds 5; done; done; done; }

accuracy() { # the reference is computed once; $TSBAD_LIST can name fewer series (the two longest take most of the time)
  local p=$WORK/tsbad-venv/bin/python ref=$RESULTS/accuracy/reference; [ -x "$p" ] && [ -d "$TSBAD_DIR" ] || die "run ./setup.sh tsbad first"
  mkdir -p "$ref"
  PYTHONPATH="$SOURCES/TSB-AD" "$p" "$SOURCES/tsb-ad-tornadovm/python/run_reference.py" --dataset_dir "$TSBAD_DIR" --file_list "$TSBAD_LIST" --out_dir "$ref"
  start; PYTHONPATH="$AINODE_HOME/pkg" "$PY" "$ARTIFACT/python/iotdb/validate_tsbad.py" --dataset_dir "$TSBAD_DIR" --file_list "$TSBAD_LIST" --ref_dir "$ref" --out "$RESULTS/accuracy/scores.csv"
  "$PY" - "$RESULTS/accuracy/scores.csv" <<'P'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]).groupby('detector').agg(series=('n', 'size'), lowest_correlation=('corr', 'min'), strand_vus_pr=('vus_pr', 'mean'), tsbad_vus_pr=('ref_vus_pr', 'mean'))
print(d.round(4).to_string())
P
}

iotbench() { ROUNDS=${1:-3} bash "$ARTIFACT/iotbench/run.sh"; }

all() { load; rounds 5; matrixprofile 5; context 5; }

cmd=${1:-help}; shift || true
case $cmd in
  start|stop|restart|register|load|quick|rounds|matrixprofile|context|accuracy|gil|iotbench|all) $cmd "$@";;
  *) sed -n '2,18p' "$0"; exit 2;;
esac
