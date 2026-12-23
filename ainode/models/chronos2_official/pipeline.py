# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""AINode baseline: Amazon's official PyTorch Chronos-2 (chronos-forecasting, Chronos2Pipeline) on CUDA.

    SELECT * FROM forecast(targets => (SELECT time, s FROM t WHERE device = 'd1'),
                           model_id => 'chronos2_official', output_length => 96)

Returns the median forecast, as AINode's built-in chronos2 and jitcast_forecast do. The checkpoint path is in
config.json ("checkpoint"); the chronos-forecasting sources sit in the model directory (chronos/). The
pipeline is loaded on the GPU once per AINode process and kept.
"""
import os
import sys
import threading

import torch

from iotdb.ainode.core.inference.pipeline.basic_pipeline import ForecastPipeline

from .timing import StageTimer, sync

# chronos-forecasting imports itself by its absolute package name
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_PIPES = {}
_LOCK = threading.Lock()


def _pipeline(checkpoint, compiled=False):
    with _LOCK:
        if (checkpoint, compiled) not in _PIPES:
            from chronos import Chronos2Pipeline

            pipe = Chronos2Pipeline.from_pretrained(checkpoint, device_map="cuda")
            if compiled:
                # torch.compile with CUDA graphs ("reduce-overhead"), one static graph per input shape (dynamic
                # shapes trip an Inductor bug in this PyTorch); compiled on the first forecast of each shape
                pipe.model = torch.compile(pipe.model, mode="reduce-overhead", dynamic=False)
            _PIPES[(checkpoint, compiled)] = pipe
        return _PIPES[(checkpoint, compiled)]


class Chronos2OfficialPipeline(ForecastPipeline):
    COMPILED = False

    def forecast(self, inputs, **kw):
        t = StageTimer("chronos2_compiled" if self.COMPILED else "chronos2_official")
        h = int(kw.get("output_length", 96))
        pipe = _pipeline(self.model.checkpoint, self.COMPILED)
        t.mark("load")
        # each target column its own univariate series, as jitcast_forecast forecasts them (a 2-D input would be
        # one multivariate series to Chronos-2)
        series = [d["targets"].reshape(-1, d["targets"].shape[-1]).float() for d in inputs]
        flat = [x[i] for x in series for i in range(x.shape[0])]
        out = pipe.predict(flat, prediction_length=h)  # one (1, Q, h) tensor per series
        sync()
        t.mark("compute")
        qi = list(pipe.quantiles).index(0.5)
        med = [o[0, qi, :].float().cpu() for o in out]
        res, k = [], 0
        for x in series:
            res.append(torch.stack(med[k:k + x.shape[0]]))
            k += x.shape[0]
        t.mark("output")
        t.write(sum(x.numel() for x in series))
        return res


class Chronos2CompiledPipeline(Chronos2OfficialPipeline):
    """The same pipeline with its model compiled by torch.compile (mode "reduce-overhead", CUDA graphs)."""

    COMPILED = True
