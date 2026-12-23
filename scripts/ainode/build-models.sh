#!/bin/bash
# Builds the AINode baseline models from ainode/models and the sources they wrap, and registers them.
#
# Usage: build-models.sh <out-dir>
# Environment:
#   AINODE_HOME    AINode installation (for its Python; default ~/strand-work/ainode)
#   IOTDB_HOME     IoTDB installation (for the CLI; default ~/strand-work/iotdb)
#   TSBAD_SRC      TSB-AD, branch gpu-acceleration (beehive-lab/TSB-AD)
#   CHRONOS_SRC    chronos-forecasting checkout; CHRONOS_CKPT  the Chronos-2 checkpoint directory
#   TIMESTRAL_SRC  mistralai/timestral checkout; TIMESTRAL_CKPT  a Timestral checkpoint directory
#   TIREX_SRC      NX-AI/tirex-2 checkout; TIREX_CKPT  the TiRex-2 checkpoint directory (config.json, model.safetensors).
#                  Installs flashrnn and mlstm_kernels into AINode's environment and builds flashrnn's sLSTM
#                  kernel once; TIREX_CUDA_HOME is the CUDA toolkit for that build (one the driver supports).
# A model whose source variable is unset is skipped. Registration replaces a model of the same name.
# The forecasting models are registered twice: <name>_official (eager) and <name>_compiled (torch.compile).
set -euo pipefail

OUT=$1
HERE=$(cd "$(dirname "$0")/../.." && pwd)/ainode/models
AINODE_HOME=${AINODE_HOME:-$HOME/strand-work/ainode}
IOTDB_HOME=${IOTDB_HOME:-$HOME/strand-work/iotdb}
PY="$AINODE_HOME/venv/bin/python"
CLI="$IOTDB_HOME/sbin/start-cli.sh -h 127.0.0.1 -p 6667 -u root -pw root"
mkdir -p "$OUT"

# model.safetensors and config.json of the stub model, plus the AINode keys
stub() {
  local dir=$1 type=$2 pipeline=$3 ckpt=${4:-}
  cp "$HERE/common/model.py" "$HERE/common/timing.py" "$dir/"
  PYTHONPATH="$AINODE_HOME/pkg" "$PY" - "$dir" "$type" "$pipeline" "$ckpt" <<'X'
import json, os, sys
d, typ, pipe, ckpt = sys.argv[1:]
sys.path.insert(0, d)
from model import Stub
Stub(checkpoint=ckpt).save_pretrained(d)
p = os.path.join(d, "config.json")
c = json.load(open(p))
c.update(model_type=typ, pipeline_cls=pipe, hub_mixin_cls="model.Stub")
json.dump(c, open(p, "w"), indent=1)
X
}

register() {
  local id=$1 dir=$2
  $CLI -e "DROP MODEL $id" >/dev/null 2>&1 || true
  $CLI -e "CREATE MODEL $id USING URI 'file://$dir'" 2>&1 | grep -E 'Msg|rror'
}

if [ -n "${TSBAD_SRC:-}" ]; then
  D=$OUT/tsbad_gpu; rm -rf "$D"; mkdir -p "$D/tsbad"
  cp "$HERE/tsbad_gpu/pipeline.py" "$HERE/tsbad_gpu/samealgo.py" "$D/"
  cp "$TSBAD_SRC"/TSB_AD/gpu/*.py "$D/tsbad/"
  cp "$TSBAD_SRC/TSB_AD/utils/slidingWindows.py" "$D/tsbad/"
  stub "$D" tsbad_gpu pipeline.TsbadPipeline
  register tsbad_gpu "$D"
fi

if [ -n "${CHRONOS_SRC:-}" ]; then
  D=$OUT/chronos2_official; rm -rf "$D"; mkdir -p "$D"
  cp "$HERE/chronos2_official/pipeline.py" "$D/"
  cp -r "$CHRONOS_SRC/src/chronos" "$D/chronos"
  stub "$D" chronos2_official pipeline.Chronos2OfficialPipeline "${CHRONOS_CKPT:?set CHRONOS_CKPT}"
  register chronos2_official "$D"
  # the same pipeline with torch.compile (CUDA graphs)
  C=$OUT/chronos2_compiled; rm -rf "$C"; cp -r "$D" "$C"
  stub "$C" chronos2_compiled pipeline.Chronos2CompiledPipeline "$CHRONOS_CKPT"
  register chronos2_compiled "$C"
fi

if [ -n "${TIMESTRAL_SRC:-}" ]; then
  D=$OUT/timestral_official; rm -rf "$D"; mkdir -p "$D"
  cp "$HERE/timestral_official/pipeline.py" "$D/"
  cp -r "$TIMESTRAL_SRC/src/timestral" "$D/timestral"
  stub "$D" timestral_official pipeline.TimestralOfficialPipeline "${TIMESTRAL_CKPT:?set TIMESTRAL_CKPT}"
  register timestral_official "$D"
  C=$OUT/timestral_compiled; rm -rf "$C"; cp -r "$D" "$C"
  stub "$C" timestral_compiled pipeline.TimestralCompiledPipeline "$TIMESTRAL_CKPT"
  register timestral_compiled "$C"
fi

if [ -n "${TIREX_SRC:-}" ]; then
  D=$OUT/tirex2_official; rm -rf "$D"; mkdir -p "$D"
  cp "$HERE/tirex2_official/pipeline.py" "$D/"
  cp -r "$TIREX_SRC/src/tirex2" "$D/tirex2"
  "${UV:-uv}" pip install --python "$PY" --no-deps flashrnn==1.0.8 mlstm_kernels==2.0.6 narwhals
  ( export CUDA_HOME=${TIREX_CUDA_HOME:?set TIREX_CUDA_HOME} PATH=$TIREX_CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0}
    cd "$D" && "$PY" -c "
import torch
from tirex2 import load_model, TimeseriesType
m = load_model('${TIREX_CKPT:?set TIREX_CKPT}', device='cuda')
m.forecast([TimeseriesType(target=torch.randn(1, 256), past_covariates=None, future_covariates=None)], 96)
print('flashrnn kernel built')" )
  echo "$TIREX_CUDA_HOME" > "$D/cuda_home"
  stub "$D" tirex2_official pipeline.TiRex2OfficialPipeline "$TIREX_CKPT"
  register tirex2_official "$D"
  C=$OUT/tirex2_compiled; rm -rf "$C"; cp -r "$D" "$C"
  stub "$C" tirex2_compiled pipeline.TiRex2CompiledPipeline "$TIREX_CKPT"
  register tirex2_compiled "$C"
fi

$CLI -e "show models" 2>&1 | grep -E 'user_defined'
