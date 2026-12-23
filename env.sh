# Paths and versions used by every script of this artifact. Export a variable before calling a script, or edit it
# here, to change it.
ARTIFACT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ARTIFACT

export WORK=${WORK:-$HOME/strand-work}            # everything is installed and written below this directory
export JAVA_HOME=${JAVA_HOME:-}                       # JDK 25 (22 or newer works)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}        # CUDA toolkit, for TiRex-2's reference engine and pyscamp
export UV=${UV:-uv}                                   # https://docs.astral.sh/uv/

export IOTDB_HOME=${IOTDB_HOME:-$WORK/iotdb}
export AINODE_HOME=${AINODE_HOME:-$WORK/ainode}
export STRAND_HOME=${STRAND_HOME:-$WORK/strand-0.1.1}
export TORNADOVM_HOME=${TORNADOVM_HOME:-$WORK/tornadovm-8.2.0-cuda}
export JITCAST_MODELS=${JITCAST_MODELS:-$WORK/checkpoints}
export TIREX_MODEL=${TIREX_MODEL:-$JITCAST_MODELS/tirex2.safetensors}
export SOURCES=${SOURCES:-$WORK/src}
export TIMING_DIR=${TIMING_DIR:-$WORK/timing}
export RESULTS=${RESULTS:-$WORK/results}
export DEVICE_MEMORY=${DEVICE_MEMORY:-24GB}           # Strand's GPU heap; 12GB is enough for everything but large batches
export HARNESS_CP="$STRAND_HOME/lib/strand-bench-0.1.1.jar:$IOTDB_HOME/lib/*"
export TSBAD_DIR=${TSBAD_DIR:-$WORK/TSB-AD-U}
export TSBAD_LIST=${TSBAD_LIST:-$ARTIFACT/tsb-ad-files.csv}
[ -n "$JAVA_HOME" ] && export PATH=$JAVA_HOME/bin:$PATH

# Pinned sources
IOTDB_REPO=https://github.com/apache/iotdb.git
IOTDB_BRANCH=research/strand
IOTDB_COMMIT=a53c1b4d80e16155f5886ff5ac392e9599e480a5
TSBAD_REPO=https://github.com/beehive-lab/TSB-AD.git
TSBAD_COMMIT=579dd7813922aef94f43afcb35352be97bb8c71f
DETECTORS_REPO=https://github.com/beehive-lab/tsb-ad-tornadovm.git      # the detectors' kernels; here for its reference script
DETECTORS_COMMIT=601bf5ae17f0af77ad729865a9fe3e1b485a493b
CHRONOS_REPO=https://github.com/amazon-science/chronos-forecasting.git
CHRONOS_COMMIT=1224fafa91e1ecd6674f5204066b159e40b5e4a1
TIMESTRAL_REPO=https://github.com/mistralai/timestral.git
TIMESTRAL_COMMIT=a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff
TIREX_REPO=https://github.com/NX-AI/tirex-2.git
TIREX_COMMIT=614f46fd7c60e332d8a32e525403b341c2c1ce1e
JITCAST_REPO=https://github.com/beestream-ai/jitCast.git
IOTBENCH_REPO=https://github.com/thulab/iot-benchmark.git
IOTBENCH_COMMIT=f58154e099ebdcdd5b4ede331c437cfb22626e65
CHRONOS_HF=amazon/chronos-2@915ec4364a8c2ad819c5cbfaf17fb092943969b0
TIMESTRAL_HF=mistralai/Timestral-5M@bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f
TIREX_HF=NX-AI/TiRex-2@30788a311699acba7e6393ad9700ea7b7cb9bb2d
JITCAST_COMMIT=1ea676e688a0dc4e673ebeaa61400a75e6c17d90
