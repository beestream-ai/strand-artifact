"""Why AINode's detectors stop scaling with concurrent requests: the same-algorithm Sub_PCA of AINode's tsbad_gpu
model, run from N Python threads of one process (as AINode's Thrift thread pool runs requests), from N threads each
on its own CUDA stream, and from N processes.

    $AINODE_HOME/venv/bin/python gil_probe.py OUT_CSV [--n 10000] [--seconds 10] [--workers 1,4,16]

Output: one row per mode and worker count, with requests/s and the median time of one request.
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import threading
import time

import numpy as np

AINODE = os.environ.get("AINODE_HOME", os.path.expanduser("~/strand-work/ainode"))
USER = os.path.join(AINODE, "data", "ainode", "models", "user_defined")


def detector():
    sys.path.insert(0, USER)
    from tsbad_gpu.samealgo import SubPCAHankel
    return SubPCAHankel


def series(n):
    i = np.arange(n)
    r = np.random.default_rng(n)
    return (np.sin(2 * np.pi * i / 96) + 0.5 * np.sin(2 * np.pi * i / 1000) + 0.1 * r.standard_normal(n)).reshape(-1, 1)


def loop(x, seconds, stream, out):
    import torch
    det = detector()
    ctx = torch.cuda.stream(torch.cuda.Stream()) if stream else None
    if ctx:
        ctx.__enter__()
    det(slidingWindow=100).fit(x)  # warm-up
    torch.cuda.synchronize()
    times, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        t = time.perf_counter()
        det(slidingWindow=100).fit(x)
        times.append(time.perf_counter() - t)
    out.append(times)


def proc(x, seconds, q):
    out = []
    loop(x, seconds, False, out)
    q.put(out[0])


def run(mode, workers, x, seconds):
    out = []
    if mode == "processes":
        q = mp.get_context("spawn").Queue()
        ps = [mp.get_context("spawn").Process(target=proc, args=(x, seconds, q)) for _ in range(workers)]
        for p in ps:
            p.start()
        out = [q.get() for _ in ps]
        for p in ps:
            p.join()
    else:
        ts = [threading.Thread(target=loop, args=(x, seconds, mode == "threads+streams", out)) for _ in range(workers)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    times = [t for o in out for t in o]
    return len(times) / seconds, float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--workers", default="1,4,16")
    a = ap.parse_args()
    x = series(a.n)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "workers", "requests_per_s", "median_ms"])
        for mode in ["threads", "threads+streams", "processes"]:
            for k in [int(v) for v in a.workers.split(",")]:
                rps, med = run(mode, k, x, a.seconds)
                w.writerow([mode, k, f"{rps:.1f}", f"{med * 1e3:.2f}"])
                f.flush()
                print(f"{mode} x{k}: {rps:.0f} req/s, median {med * 1e3:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
