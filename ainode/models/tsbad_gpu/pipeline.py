# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""AINode baseline: TSB-AD's PyTorch GPU detectors (beehive-lab/TSB-AD, branch gpu-acceleration).

    CALL INFERENCE(tsbad_gpu, "select v from root.x.d", method=sub_pca [, window=..., periodicity=...,
                   n_neighbors=50, n_clusters=10, seed=2024, algorithm=tornado])

algorithm=tornado runs Sub-PCA and MatrixProfile with the algorithms of the TornadoVM detectors (samealgo.py:
the Hankel recurrence for the Sub-PCA covariance, the SCAMP diagonal recurrence for the matrix profile)
instead of TSB-AD's GEMM formulations; the scores are the same. algorithm=stumpy runs MatrixProfile with stumpy's
GPU implementation (stumpy.gpu_stump), the GPU counterpart of the stumpy.stump that TSB-AD's CPU detector calls.
algorithm=scamp runs it with SCAMP's own CUDA kernels (pyscamp.selfjoin; precision=double, mixed or single).

With STRAND_AINODE_GPU_LOCK=1 in AINode's environment, one process-wide lock serialises the detectors' work,
as the DataNode's GPU functions are serialised by theirs (ai.beestream.strand.GpuLock), so that concurrent
requests no longer overlap on the device.

One anomaly score per point, as TSB-AD's run_<Detector>_GPU and the anomaly_gpu UDF return (raw scores),
with TSB-AD's tuned univariate hyperparameters by default. The TSB-AD sources sit in the model directory
(tsbad/: TSB_AD/gpu and TSB_AD/utils/slidingWindows.py).
"""
import os
import threading

import numpy as np
import torch

from iotdb.ainode.core.inference.pipeline.basic_pipeline import ForecastPipeline

from .timing import StageTimer, sync
from .tsbad.detectors import KMeansAD, MatrixProfile, SubKNN, SubPCA
from .tsbad.slidingWindows import find_length_rank
from .samealgo import MatrixProfilePyscamp, MatrixProfileScamp, MatrixProfileStumpyGpu, SubPCAHankel

# TSB-AD's Optimal_Uni_algo_HP_dict: periodicity per detector
PERIODICITY = {"sub_pca": 1, "sub_knn": 2, "kmeansad_u": 2, "matrixprofile": 1}
ALIASES = {"subpca": "sub_pca", "pca": "sub_pca", "subknn": "sub_knn", "knn": "sub_knn", "kmeansadu": "kmeansad_u",
           "kmeansad": "kmeansad_u", "kmeans": "kmeansad_u", "matrixprofile": "matrixprofile", "mp": "matrixprofile"}


# kept on the torch module so that every copy of this pipeline module in the process shares it
if not hasattr(torch, "_strand_gpu_lock"):
    torch._strand_gpu_lock = threading.Lock()


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _gpu_lock():
    return torch._strand_gpu_lock if os.environ.get("STRAND_AINODE_GPU_LOCK") == "1" else _NoLock()


class TsbadPipeline(ForecastPipeline):
    def forecast(self, inputs, **kw):
        alg = str(kw.get("algorithm", "")).lower()
        tornado = alg == "tornado"
        t = StageTimer("tsbad_gpu:" + str(kw.get("method")) + (":" + alg if alg in ("tornado", "stumpy", "scamp") else ""))
        method = ALIASES.get(str(kw["method"]).lower().replace("_", "").replace("-", ""))
        if method is None:
            raise ValueError("method must be sub_pca, sub_knn, kmeansad_u or matrixprofile")
        x = inputs[0]["targets"]
        x = x[0] if x.ndim == 2 else x
        X = x.double().numpy().reshape(-1, 1)
        w = int(kw.get("window", 0)) or find_length_rank(X, rank=int(kw.get("periodicity", PERIODICITY[method])))
        t.mark("prepare")
        with _gpu_lock():
            if method == "sub_pca" and tornado:
                s = SubPCAHankel(slidingWindow=w).fit(X).decision_scores_
            elif method == "matrixprofile" and alg == "stumpy":
                s = MatrixProfileStumpyGpu(window=w).fit(X).decision_scores_
            elif method == "matrixprofile" and alg == "scamp":
                s = MatrixProfilePyscamp(window=w, precision=str(kw.get("precision", "double"))).fit(X).decision_scores_
            elif method == "matrixprofile" and tornado:
                s = MatrixProfileScamp(window=w).fit(X).decision_scores_
            elif method == "sub_pca":
                s = SubPCA(slidingWindow=w).fit(X).decision_scores_
            elif method == "sub_knn":
                s = SubKNN(slidingWindow=w, n_neighbors=int(kw.get("n_neighbors", 50))).fit(X).decision_scores_
            elif method == "kmeansad_u":
                s = KMeansAD(k=int(kw.get("n_clusters", 10)), window_size=w, random_state=int(kw.get("seed", 2024))).fit_predict(X)
            else:
                s = MatrixProfile(window=w).fit(X).decision_scores_
            sync()
        t.mark("compute")
        out = torch.from_numpy(np.asarray(s, dtype=np.float64).ravel()).reshape(1, -1)
        t.mark("output")
        t.write(X.shape[0])
        return [out]
