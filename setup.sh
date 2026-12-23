#!/bin/bash
# Installs everything the experiments need below $WORK (see env.sh). Each step can be repeated and skips what exists.
#
#   ./setup.sh check        reports what this machine has and lacks; changes nothing
#   ./setup.sh strand       TornadoVM 8.2.0 and the compiled Strand
#   ./setup.sh iotdb        Apache IoTDB, built from the research/strand branch
#   ./setup.sh ainode       IoTDB's AINode from the same sources, with its Python environment
#   ./setup.sh models       the forecasting checkpoints and the reference engines' sources
#   ./setup.sh pyscamp      SCAMP's CUDA kernels for AINode (optional: the pyscamp column of Table 5)
#   ./setup.sh iotbench     IoT-Benchmark (optional: Table 7)
#   ./setup.sh tsbad        the TSB-AD-U data set and TSB-AD's CPU detectors (optional: the accuracy checks)
#   ./setup.sh all          strand iotdb ainode models
set -euo pipefail
source "$(dirname "$0")/env.sh"

say() { printf '\n== %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || die "$1 is missing: $2"; }
fetch() { [ -s "$2" ] || { curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
checkout() { # repository commit directory: only that commit, without history
  [ -f "$3/.checked-out" ] && return 0
  rm -rf "$3"; mkdir -p "$3"; git -C "$3" init -q; git -C "$3" remote add origin "$1"
  git -C "$3" fetch -q --depth 1 origin "$2"; git -C "$3" checkout -q FETCH_HEAD; touch "$3/.checked-out"; }
hf() { # repository@revision directory files...
  local r=${1%@*} v=${1#*@} d=$2 f; shift 2; mkdir -p "$d"
  for f in "$@"; do echo "$r: $f"; fetch "https://huggingface.co/$r/resolve/$v/$f" "$d/$f"; done; }
java_major() { "$JAVA_HOME/bin/java" -version 2>&1 | head -5 | sed -n 's/^[^"]*version "\([0-9]*\).*/\1/p'; }
need_java() { [ -x "$JAVA_HOME/bin/javac" ] || die "set JAVA_HOME to a JDK 25 (22 or newer)"; [ "$(java_major)" -ge 22 ] || die "JAVA_HOME is JDK $(java_major); 22 or newer is needed"; }

exists() { local p=$1; while [ ! -d "$p" ]; do p=$(dirname "$p"); done; echo "$p"; }      # the nearest existing directory

check() {
  ok() { printf '  ok       %s\n' "$*"; }; no() { printf '  MISSING  %s\n' "$*"; bad=1; }; opt() { printf '  note     %s\n' "$*"; }
  local bad=0 gb full p
  case "$(uname -s)-$(uname -m)" in Linux-x86_64|Linux-aarch64) ok "$(uname -s) $(uname -m)";; *) no "Linux on x86-64 or aarch64 (this is $(uname -s) $(uname -m)); ./tables.py works anywhere";; esac
  if [ -x "$JAVA_HOME/bin/javac" ] && [ "$(java_major)" -ge 22 ]; then ok "JDK $(java_major) in JAVA_HOME"; else no "JAVA_HOME with a JDK 25 (22 or newer)"; fi
  for p in git curl unzip python3 "$UV"; do if command -v "$p" >/dev/null; then ok "$p"; else no "$p"; fi; done
  if nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | while read -r g; do ok "GPU: $g"; done; else no "an NVIDIA GPU with its driver"; fi
  if [ -x "$CUDA_HOME/bin/nvcc" ]; then
    local tk drv; tk=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'); drv=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA [A-Z ]*Version: *\([0-9.]*\).*/\1/p' | head -1)
    if [ -n "$drv" ] && [ "$(printf '%s\n%s\n' "$tk" "$drv" | sort -V | tail -1)" != "$drv" ]; then no "a CUDA toolkit the driver supports: CUDA_HOME has $tk, the driver supports up to $drv (or set CUDA_HOME=none to go without TiRex-2's reference engine and pyscamp)"
    else ok "CUDA toolkit $tk in CUDA_HOME (the driver supports up to $drv)"; fi
  else opt "no CUDA toolkit in CUDA_HOME=$CUDA_HOME: TiRex-2's reference engine and pyscamp are left out"; fi
  gb=$(df -Pk "$(exists "$WORK")" | awk 'NR==2{print int($4/1048576)}'); full=$(df -Pk "$(exists "$WORK")" | awk 'NR==2{print int($5)}')
  if [ "$gb" -ge 40 ]; then ok "$gb GB free for $WORK"; else opt "$gb GB free for $WORK; 40 GB is comfortable"; fi
  if [ "$full" -ge 95 ]; then no "the disk is $full% full: IoTDB refuses writes on a disk with less than 5% free (disk_space_warning_threshold in $IOTDB_HOME/conf/iotdb-system.properties)"; fi
  if [ -r /proc/meminfo ]; then opt "$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GB of RAM (32 GB is enough), $(nproc) CPU threads"; fi
  if command -v ss >/dev/null; then for p in 6667 10710 10720 10730 10740 10750 10760 10810; do if ss -ltn | grep -q ":$p "; then no "port $p is in use (another IoTDB?)"; fi; done; fi
  if [ $bad = 0 ]; then echo "Ready."; else echo "Fix the MISSING items first."; return 1; fi; }

strand() {
  need_java; need curl ""; mkdir -p "$WORK"
  if [ ! -d "$TORNADOVM_HOME" ]; then
    say "TornadoVM 8.2.0"
    local a; case $(uname -m) in x86_64) a=amd64;; aarch64) a=aarch64;; *) die "no TornadoVM CUDA build for $(uname -m)";; esac
    fetch "https://github.com/beehive-lab/TornadoVM/releases/download/v8.2.0/tornadovm-8.2.0-jdk22plus-cuda-linux-$a.tar.gz" "$WORK/tornadovm.tar.gz"
    tar -xzf "$WORK/tornadovm.tar.gz" -C "$WORK"
  fi
  "$TORNADOVM_HOME/bin/tornado" --generate-argfile >/dev/null 2>&1 || true     # java's options for this path and JDK
  [ -s "$TORNADOVM_HOME/tornado-argfile" ] || die "TornadoVM did not write $TORNADOVM_HOME/tornado-argfile"
  "$TORNADOVM_HOME/bin/tornado" --devices
  say "Strand"
  (cd "$ARTIFACT" && if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi)
  tar -xzf "$ARTIFACT/strand-0.1.1.tar.gz" -C "$WORK"; ls "$STRAND_HOME/lib"; }

iotdb() {
  need_java; need git ""; need unzip ""
  say "IoTDB $IOTDB_BRANCH, commit ${IOTDB_COMMIT:0:10}"
  checkout "$IOTDB_REPO" "$IOTDB_COMMIT" "$SOURCES/iotdb"
  if [ ! -d "$IOTDB_HOME" ]; then
    (cd "$SOURCES/iotdb" && ./mvnw -q -B package -pl distribution,iotdb-client/client-py -am -DskipTests -Dspotless.skip=true ${MAVEN_ARGS_EXTRA:-})
    local z; z=$(ls "$SOURCES"/iotdb/distribution/target/apache-iotdb-*-all-bin.zip)
    rm -rf "$WORK/unzip"; unzip -q "$z" -d "$WORK/unzip"; mv "$WORK"/unzip/* "$IOTDB_HOME"; rmdir "$WORK/unzip"
    mkdir -p "$IOTDB_HOME/ext/udf"; unzip -q -o -j "$SOURCES"/iotdb/distribution/target/apache-iotdb-*-library-udf-bin.zip '*/library-udf.jar' -d "$IOTDB_HOME/ext/udf"
    # the only setting changed for the paper: AINode calls on a million points take longer than the default 60 s
    echo "dn_connection_timeout_ms=900000" >> "$IOTDB_HOME/conf/iotdb-system.properties"
  fi
  echo "IoTDB is in $IOTDB_HOME"; }

ainode() {
  need "$UV" "https://docs.astral.sh/uv/"; [ -d "$SOURCES/iotdb/iotdb-client/client-py/iotdb/thrift/ainode" ] || die "run ./setup.sh iotdb first"
  say "AINode"
  local p=$AINODE_HOME/venv/bin/python
  mkdir -p "$AINODE_HOME"/{conf,logs,sbin}; rm -rf "$AINODE_HOME/pkg"; mkdir -p "$AINODE_HOME/pkg"
  cp -R "$SOURCES/iotdb/iotdb-core/ainode/." "$AINODE_HOME/pkg/"
  cp -R "$SOURCES/iotdb/iotdb-client/client-py/iotdb/." "$AINODE_HOME/pkg/iotdb/"      # the Python client and Thrift stubs AINode imports
  mkdir -p "$AINODE_HOME/pkg/iotdb/ainode/conf"
  cp "$AINODE_HOME"/pkg/resources/conf/* "$AINODE_HOME/pkg/resources/pom.properties" "$AINODE_HOME/pkg/iotdb/ainode/conf/"
  cp "$AINODE_HOME/pkg/resources/conf/iotdb-ainode.properties" "$AINODE_HOME/conf/"
  cp "$ARTIFACT"/scripts/ainode/{start-ainode.sh,stop-ainode.sh,ainode_timed.py} "$AINODE_HOME/sbin/"; chmod +x "$AINODE_HOME"/sbin/*.sh
  if [ ! -x "$p" ]; then
    "$UV" venv -q -p 3.11 "$AINODE_HOME/venv"
    "$UV" pip install -q -p "$p" torch==2.14.1 --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
    "$UV" pip install -q -p "$p" -r "$ARTIFACT/ainode/requirements.txt" pyyaml
  fi
  "$p" -c "import torch; print('PyTorch', torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'WITHOUT A GPU')"; }

models() {
  local p=$AINODE_HOME/venv/bin/python; [ -x "$p" ] || die "run ./setup.sh ainode first"
  say "Checkpoints"
  hf "$CHRONOS_HF" "$JITCAST_MODELS/chronos-2" config.json model.safetensors
  hf "$TIMESTRAL_HF" "$JITCAST_MODELS/Timestral-5M" config.json model.safetensors
  hf "$TIREX_HF" "$SOURCES/tirex2-checkpoint" config.json model.safetensors model-config.yaml model.ckpt
  checkout "$JITCAST_REPO" "$JITCAST_COMMIT" "$SOURCES/jitcast"
  [ -s "$TIREX_MODEL" ] || "$p" "$SOURCES/jitcast/scripts/convert_ckpt.py" --ckpt "$SOURCES/tirex2-checkpoint" --out "$TIREX_MODEL"
  say "AINode's built-in Chronos-2"      # AINode would download the same files itself on its first start
  mkdir -p "$AINODE_HOME/data/ainode/models/builtin/chronos2"; cp -n "$JITCAST_MODELS"/chronos-2/* "$AINODE_HOME/data/ainode/models/builtin/chronos2/" || true
  say "Reference engines"
  checkout "$TSBAD_REPO" "$TSBAD_COMMIT" "$SOURCES/TSB-AD"
  checkout "$CHRONOS_REPO" "$CHRONOS_COMMIT" "$SOURCES/chronos-forecasting"
  checkout "$TIMESTRAL_REPO" "$TIMESTRAL_COMMIT" "$SOURCES/timestral"
  checkout "$TIREX_REPO" "$TIREX_COMMIT" "$SOURCES/tirex-2"
  du -sh "$JITCAST_MODELS"; }

pyscamp() {
  local p=$AINODE_HOME/venv/bin/python; [ -x "$p" ] || die "run ./setup.sh ainode first"; [ -x "$CUDA_HOME/bin/nvcc" ] || die "set CUDA_HOME to a CUDA toolkit"
  "$p" -c "import pyscamp" 2>/dev/null && { echo "pyscamp is installed"; return 0; }
  say "pyscamp 4.0.3 (compiles SCAMP, a few minutes)"
  local d=$SOURCES/pyscamp arch; mkdir -p "$d"
  arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
  "$UV" venv -q -p "$p" "$d/build"; "$UV" pip install -q -p "$d/build/bin/python" pip setuptools setuptools_scm wheel cmake numpy==2.3.5
  (cd "$d" && [ -d pyscamp-4.0.3 ] || { build/bin/python -m pip download -q --no-deps --no-binary :all: --no-build-isolation pyscamp==4.0.3 -d . && tar -xzf pyscamp-4.0.3.tar.gz; }
   export PATH=$d/build/bin:$CUDA_HOME/bin:$PATH CUDACXX=$CUDA_HOME/bin/nvcc FORCE_CUDA=ON PYSCAMP_ADD_CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=$arch" SETUPTOOLS_SCM_PRETEND_VERSION=4.0.3 PYSCAMP_PYTHON_EXECUTABLE_PATH=$d/build/bin/python
   cd pyscamp-4.0.3 && ../build/bin/python setup.py -q bdist_wheel -d ../wheel)
  "$UV" pip install -q -p "$p" --no-deps "$d"/wheel/*.whl; "$p" -c "import pyscamp; print('GPU support:', pyscamp.gpu_supported())"; }

iotbench() {
  need_java; say "IoT-Benchmark"; checkout "$IOTBENCH_REPO" "$IOTBENCH_COMMIT" "$SOURCES/iot-benchmark"
  [ -x "$SOURCES/iotdb/mvnw" ] || die "run ./setup.sh iotdb first"
  cp -R "$SOURCES/iotdb/mvnw" "$SOURCES/iotdb/.mvn" "$SOURCES/iot-benchmark/"      # it has no Maven wrapper of its own
  (cd "$SOURCES/iot-benchmark" && ./mvnw -q -B package -pl iotdb-2.0 -am -DskipTests -Dspotless.skip=true)
  rm -rf "$WORK/iot-benchmark"; mkdir -p "$WORK/iot-benchmark"
  local z; z=$(find "$SOURCES/iot-benchmark/iotdb-2.0/target" -maxdepth 3 -name 'benchmark.sh' -printf '%h\n' | head -1); [ -n "$z" ] || die "no benchmark.sh was built"
  cp -R "$z/." "$WORK/iot-benchmark/"; ls "$WORK/iot-benchmark"; }

tsbad() { say "TSB-AD-U (73 MB)"; fetch https://www.thedatum.org/datasets/TSB-AD-U.zip "$WORK/TSB-AD-U.zip"; [ -d "$TSBAD_DIR" ] || unzip -q "$WORK/TSB-AD-U.zip" -d "$WORK"; echo "$(ls "$TSBAD_DIR" | wc -l) series"
  say "TSB-AD's CPU detectors"
  checkout "$TSBAD_REPO" "$TSBAD_COMMIT" "$SOURCES/TSB-AD"; checkout "$DETECTORS_REPO" "$DETECTORS_COMMIT" "$SOURCES/tsb-ad-tornadovm"
  local p=$WORK/tsbad-venv/bin/python; [ -x "$p" ] || "$UV" venv -q -p 3.11 "$WORK/tsbad-venv"
  "$UV" pip install -q -p "$p" torch==2.14.1 --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
  "$UV" pip install -q -p "$p" -r "$SOURCES/TSB-AD/requirements.txt"; PYTHONPATH="$SOURCES/TSB-AD" "$p" -c "import TSB_AD.model_wrapper; print('TSB-AD is installed')"; }

for step in "${@:-check}"; do case $step in
  check|strand|iotdb|ainode|models|pyscamp|iotbench|tsbad) $step;;
  all) strand; iotdb; ainode; models;;
  *) sed -n '2,14p' "$0"; exit 2;;
esac; done
