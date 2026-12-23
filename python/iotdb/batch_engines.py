"""Forecast batch size, reference side: each forecasting model's reference PyTorch engine, eager and compiled, on
a batch of B univariate series in one call, in AINode's Python environment and through the same model code that
AINode runs (the baseline models of ainode/models, as installed in AINode).

    $AINODE_HOME/venv/bin/python batch_engines.py OUT_CSV [--batches 1,8,64,256] [--reps 5] [--length 2048]

AINode's forecast function and CALL INFERENCE take one series per request, so a batch cannot reach AINode's
engines through SQL; jitcast_forecast's side of the comparison is the batch phase of run-all.sh, which forecasts
the same batch sizes from the columns of one partition. Output: one row per model, mode, batch and run; run 0 is
the first call with that input shape (torch.compile compiles a static graph per shape), runs 1.. are warm.
Times are of the model call, synchronised with the device.
"""
import argparse
import csv
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

AINODE = os.environ.get("AINODE_HOME", os.path.expanduser("~/strand-work/ainode"))
USER = os.path.join(AINODE, "data", "ainode", "models", "user_defined")
sys.path.insert(0, os.path.join(AINODE, "pkg"))  # AINode's own sources (iotdb.ainode), which the models import

MODELS = [  # model, AINode model directory, pipeline class
    ("chronos2", "chronos2_official", "Chronos2OfficialPipeline"),
    ("chronos2", "chronos2_compiled", "Chronos2CompiledPipeline"),
    ("timestral5m", "timestral_official", "TimestralOfficialPipeline"),
    ("timestral5m", "timestral_compiled", "TimestralCompiledPipeline"),
    ("tirex2", "tirex2_official", "TiRex2OfficialPipeline"),
    ("tirex2", "tirex2_compiled", "TiRex2CompiledPipeline"),
]


def synthetic(n, seed):
    """A sine of period 96 with a slower sine and noise, like the benchmark's series."""
    r = np.random.default_rng(seed)
    i = np.arange(n)
    return np.sin(2 * np.pi * i / 96) + 0.5 * np.sin(2 * np.pi * i / 1000) + 0.1 * r.standard_normal(n)


def pipeline(directory, cls):
    sys.path.insert(0, USER)
    mod = __import__(directory + ".pipeline", fromlist=[cls])
    with open(os.path.join(USER, directory, "config.json")) as f:
        ckpt = json.load(f)["checkpoint"]
    p = getattr(mod, cls).__new__(getattr(mod, cls))
    p.model = SimpleNamespace(checkpoint=ckpt)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--batches", default="1,8,64,256")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    data = torch.tensor(np.stack([synthetic(a.length, 7919 * a.length + c) for c in range(256)]), dtype=torch.float32)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "mode", "batch", "run", "seconds"])
        for model, directory, cls in MODELS:
            if a.models and model not in a.models.split(","):
                continue
            mode = "compiled" if "compiled" in directory else "eager"
            p = pipeline(directory, cls)
            # load the weights (and nothing else) before timing
            p.forecast([{"targets": data[:1, :512].clone()}], output_length=96)
            torch.cuda.synchronize()
            for b in [int(x) for x in a.batches.split(",")]:
                x = data[:b].clone()
                for run in range(a.reps + 1):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    out = p.forecast([{"targets": x}], output_length=96)
                    torch.cuda.synchronize()
                    s = time.perf_counter() - t
                    assert tuple(out[0].shape) == (b, 96), out[0].shape
                    w.writerow([model, mode, b, run, f"{s:.6f}"])
                    f.flush()
                    print(f"{model} {mode} B={b} run {run}: {s * 1e3:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
