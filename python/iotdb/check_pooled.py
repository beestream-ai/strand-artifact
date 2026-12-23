"""Checks that pooled detectors, rebound from one series to the next, and concurrent queries give the scores of the
CPU path.

    python check_pooled.py dump OUT_DIR [--threads 4]     # on a DataNode in the default mode (device)
    python check_pooled.py dump OUT_DIR                   # on a DataNode started with -Dstrand.gpu.mode=cpu
    python check_pooled.py compare DEVICE_DIR CPU_DIR OUT_CSV

dump runs anomaly_gpu on the 64 series root.bench.n2048_<i> (run-all.sh's load phase) for every detector, one
series after another, so each query after the first reuses a pooled detector of the same shape with new data; with
--threads, the same queries run from several clients at once. It writes OUT_DIR/<detector>_<i>.npy. compare
reports, per detector, the largest absolute difference and the lowest correlation over the series.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

DETECTORS = ['sub_pca', 'sub_knn', 'kmeansad_u', 'matrixprofile']
SERIES = 64


def scores(host, port, det, i):
    from iotdb.Session import Session
    s = Session(host, port, 'root', 'root')
    s.open(False)
    try:
        r = s.execute_query_statement(f"select anomaly_gpu(v, 'method'='{det}') from root.bench.n2048_{i}", timeout=600_000)
        out = []
        while r.has_next():
            f = r.next().get_fields()[0]
            out.append(np.nan if f is None else f.get_double_value())
        r.close_operation_handle()
        return np.array(out)
    finally:
        s.close()


def dump(a):
    os.makedirs(a.out, exist_ok=True)
    jobs = [(det, i) for det in DETECTORS for i in range(SERIES)]
    with ThreadPoolExecutor(a.threads) as ex:
        for (det, i), x in zip(jobs, ex.map(lambda j: scores(a.host, a.port, *j), jobs)):
            np.save(os.path.join(a.out, f'{det}_{i}.npy'), x)
    print(f'{len(jobs)} queries -> {a.out}')


def compare(a):
    rows = []
    for det in DETECTORS:
        diff, corr = [], []
        for i in range(SERIES):
            d = np.load(os.path.join(a.device, f'{det}_{i}.npy'))
            c = np.load(os.path.join(a.cpu, f'{det}_{i}.npy'))
            assert d.shape == c.shape, (det, i, d.shape, c.shape)
            ok = np.isfinite(d) & np.isfinite(c)
            diff.append(np.max(np.abs(d[ok] - c[ok])) / max(1e-12, np.max(np.abs(c[ok]))))
            corr.append(np.corrcoef(d[ok], c[ok])[0, 1])
        rows.append({'detector': det, 'series': SERIES, 'max_rel_diff': max(diff), 'min_corr': min(corr)})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump')
    d.add_argument('out')
    d.add_argument('--threads', type=int, default=1)
    d.add_argument('--host', default='127.0.0.1')
    d.add_argument('--port', type=int, default=6667)
    c = sub.add_parser('compare')
    c.add_argument('device')
    c.add_argument('cpu')
    c.add_argument('out')
    a = ap.parse_args()
    dump(a) if a.cmd == 'dump' else compare(a)


if __name__ == '__main__':
    sys.exit(main())
