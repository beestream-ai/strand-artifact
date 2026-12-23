# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""AINode baseline: NXAI's reference PyTorch TiRex-2 (NX-AI/tirex-2, ForecastModel) on CUDA.

    SELECT * FROM forecast(targets => (SELECT time, s FROM t WHERE device = 'd1'),
                           model_id => 'tirex2_official', output_length => 96)

Returns the median (0.5 quantile) forecast, as jitcast_forecast does. The checkpoint directory is in
config.json ("checkpoint"); the tirex2 sources sit in the model directory (tirex2/). TiRex-2's CUDA path needs
the flashrnn and mlstm_kernels packages in AINode's environment; flashrnn compiles its sLSTM kernel on first
use. torch rebuilds that kernel whenever CUDA_HOME names another toolkit, so build-models.sh records the
toolkit it was built with (cuda_home in the model directory) and the pipeline uses that one: with this host's
driver, a kernel built by CUDA 13.0 runs and one built by CUDA 13.4 fails ("Errors during CUDA kernel calls
forward"). The model is loaded on the GPU once per AINode process and kept.
"""
import os
import sys
import threading

import torch

from iotdb.ainode.core.inference.pipeline.basic_pipeline import ForecastPipeline

from .timing import StageTimer, sync

# tirex2 imports itself by its absolute package name
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_MODELS = {}
_LOCK = threading.Lock()


def _pin_cuda_toolkit():
    f = os.path.join(_HERE, "cuda_home")
    if not os.path.exists(f):
        return
    home = open(f).read().strip()
    os.environ["CUDA_HOME"] = home
    os.environ["PATH"] = os.path.join(home, "bin") + os.pathsep + os.environ.get("PATH", "")
    import torch.utils.cpp_extension as ext

    ext.CUDA_HOME = home


def _model(checkpoint, compiled=False):
    with _LOCK:
        if (checkpoint, compiled) not in _MODELS:
            _pin_cuda_toolkit()
            from tirex2 import load_model

            # compile=True: NXAI's own torch.compile of the recurrent layers
            _MODELS[(checkpoint, compiled)] = load_model(checkpoint, device="cuda", compile=compiled)
        return _MODELS[(checkpoint, compiled)]


class TiRex2OfficialPipeline(ForecastPipeline):
    COMPILED = False

    def forecast(self, inputs, **kw):
        from tirex2 import TimeseriesType

        t = StageTimer("tirex2_compiled" if self.COMPILED else "tirex2_official")
        h = int(kw.get("output_length", 96))
        model = _model(self.model.checkpoint, self.COMPILED)
        t.mark("load")
        series = [d["targets"].reshape(-1, d["targets"].shape[-1]).float() for d in inputs]
        ts = [TimeseriesType(target=x[i:i + 1], past_covariates=None, future_covariates=None)
              for x in series for i in range(x.shape[0])]
        out = model.forecast(ts, h)  # one (1, Q, h) tensor per series
        sync()
        t.mark("compute")
        qi = list(model._quantile_levels()).index(0.5)
        med = [o[0, qi, :].float().cpu() for o in out]
        res, k = [], 0
        for x in series:
            res.append(torch.stack(med[k:k + x.shape[0]]))
            k += x.shape[0]
        t.mark("output")
        t.write(sum(s.shape[-1] for s in series))
        return res


class TiRex2CompiledPipeline(TiRex2OfficialPipeline):
    """The same model loaded with compile=True (NXAI's torch.compile of the recurrent layers)."""

    COMPILED = True
