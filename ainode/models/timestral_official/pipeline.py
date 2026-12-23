# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""AINode baseline: Mistral's reference PyTorch Timestral (mistralai/timestral, TimestralForecaster) on CUDA.

    SELECT * FROM forecast(targets => (SELECT time, s FROM t WHERE device = 'd1'),
                           model_id => 'timestral_official', output_length => 96)

Returns the median forecast, as jitcast_forecast does. The checkpoint directory is in config.json
("checkpoint"); the timestral sources sit in the model directory (timestral/). The forecaster is loaded on the
GPU once per AINode process and kept.
"""
import os
import sys
import threading

import torch

from iotdb.ainode.core.inference.pipeline.basic_pipeline import ForecastPipeline

from .timing import StageTimer, sync

# timestral imports itself by its absolute package name
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_MODELS = {}
_LOCK = threading.Lock()


def _forecaster(checkpoint, compiled=False):
    with _LOCK:
        if (checkpoint, compiled) not in _MODELS:
            from timestral import TimestralForecaster

            f = TimestralForecaster.from_pretrained(checkpoint, device="cuda")
            if compiled:
                # the forecaster's forward pass is predict_block; torch.compile with CUDA graphs, one static graph
                # per input shape: after a shape change, dynamic shapes hit an Inductor bug (cummax on a mask)
                f.model.predict_block = torch.compile(f.model.predict_block, mode="reduce-overhead", dynamic=False)
            _MODELS[(checkpoint, compiled)] = f
        return _MODELS[(checkpoint, compiled)]


class TimestralOfficialPipeline(ForecastPipeline):
    COMPILED = False

    def forecast(self, inputs, **kw):
        t = StageTimer("timestral_compiled" if self.COMPILED else "timestral_official")
        h = int(kw.get("output_length", 96))
        model = _forecaster(self.model.checkpoint, self.COMPILED)
        t.mark("load")
        res = []
        n = 0
        for d in inputs:
            x = d["targets"].reshape(-1, d["targets"].shape[-1]).float()  # [targets, length]
            n += x.shape[-1]
            f = model.forecast(x.to("cuda"), h)  # each target its own series: (B, T) -> quantiles (B, 1, h, Q)
            res.append(f.median.reshape(x.shape[0], h))
        sync()
        t.mark("compute")
        res = [r.float().cpu() for r in res]
        t.mark("output")
        t.write(n)
        return res


class TimestralCompiledPipeline(TimestralOfficialPipeline):
    """The same forecaster with predict_block compiled by torch.compile (mode "reduce-overhead", CUDA graphs)."""

    COMPILED = True
