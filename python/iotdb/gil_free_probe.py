"""Whether Python's global interpreter lock caps the detectors of AINode: the same-algorithm Sub_PCA of its tsbad_gpu
model from N threads of one process, on a free-threaded Python (3.14t), with the lock on and off.

    PYTHON_GIL=0|1 OMP_NUM_THREADS=T python3.14t gil_free_probe.py SAMEALGO_DIR OUT_CSV REP [--seconds 8] [--workers 1,4,16]

All threads warm up, then start together. The scores are checked against those of a single thread.
"""
import argparse
import csv
import os
import sys
import threading
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"), ap.add_argument("out"), ap.add_argument("rep")
    ap.add_argument("--seconds", type=float, default=8), ap.add_argument("--workers", default="1,4,16")
    a = ap.parse_args()
    sys.path.insert(0, a.dir)
    from samealgo import SubPCAHankel
    i, r = np.arange(10000), np.random.default_rng(10000)
    x = (np.sin(2 * np.pi * i / 96) + 0.5 * np.sin(2 * np.pi * i / 1000) + 0.1 * r.standard_normal(10000)).reshape(-1, 1)
    ref = SubPCAHankel(slidingWindow=100).fit(x).decision_scores_
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow("rep,gil,omp_threads,threads,requests_per_s,median_ms,cores_used,max_diff".split(","))
        for k in map(int, a.workers.split(",")):
            barrier, out = threading.Barrier(k + 1), []

            def work():
                for _ in range(3):
                    s = SubPCAHankel(slidingWindow=100).fit(x).decision_scores_
                barrier.wait()
                t0, times = time.perf_counter(), []
                while time.perf_counter() - t0 < a.seconds:
                    t = time.perf_counter()
                    s = SubPCAHankel(slidingWindow=100).fit(x).decision_scores_
                    times.append(time.perf_counter() - t)
                out.append((times, time.perf_counter() - t0, float(np.abs(s - ref).max())))

            ts = [threading.Thread(target=work) for _ in range(k)]
            [t.start() for t in ts]
            barrier.wait()
            c0, t0 = time.process_time(), time.perf_counter()
            [t.join() for t in ts]
            cores = (time.process_time() - c0) / (time.perf_counter() - t0)
            v = [t for o in out for t in o[0]]
            row = [a.rep, int(sys._is_gil_enabled()), torch.get_num_threads(), k, f"{sum(len(o[0]) / o[1] for o in out):.1f}",
                   f"{np.median(v) * 1e3:.2f}", f"{cores:.2f}", f"{max(o[2] for o in out):.1e}"]
            w.writerow(row), f.flush(), print(*row, flush=True)


if __name__ == "__main__":
    main()
