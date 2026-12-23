"""Loads the k-Shape test series, and checks that the AINode TSB-AD baseline computes what the DataNode UDF
computes, through SQL.

    python validate_baselines.py kshape-data [--sizes 1000x128x4,5000x256x8]
    python validate_baselines.py tsbad --file_list LIST.csv --ref_dir REF --out TS.csv

kshape-data: writes a series of m windows of length L (k random smooth shapes, each shifted, scaled, offset and
noised, as python/gen_data.py) to root.ksval.m<m>_l<L>, for the k-Shape benchmarks and tests.

tsbad: on the series loaded by validate_tsbad.py (root.tsbad.f<i>), compares

    SELECT anomaly_gpu(v, 'method'='<det>') FROM root.tsbad.f<i>
    CALL INFERENCE(tsbad_gpu, "SELECT v FROM root.tsbad.f<i>", method=<det>)

with each other and with TSB-AD's CPU scores (REF/<det>/<stem>.f64): correlation and largest relative difference.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from iotdb.Session import Session
from iotdb.utils.IoTDBConstants import TSDataType
from iotdb.utils.Tablet import Tablet

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from gen_data import shapes  # noqa: E402

TIMEOUT_MS = 3_600_000


def column(session, sql):
    t = time.perf_counter()
    r = session.execute_query_statement(sql, timeout=TIMEOUT_MS)
    df = r.todf()
    r.close_operation_handle()
    return df.iloc[:, -1].to_numpy(dtype=float), time.perf_counter() - t


def kshape_data(s, args):
    for spec in args.sizes.split(','):
        m, L, k = map(int, spec.split('x'))
        dev = f'root.ksval.m{m}_l{L}'
        if s.execute_query_statement(f'count timeseries {dev}.s').next().get_fields()[0].get_long_value() == 0:
            x = shapes(m, L, 1, k, np.random.default_rng(0))[0].reshape(-1)
            for a in range(0, len(x), 100_000):
                b = min(len(x), a + 100_000)
                s.insert_tablet(Tablet(dev, ['s'], [TSDataType.DOUBLE], [[float(v)] for v in x[a:b]], list(range(a, b))))
        print(f'{dev}: {m} windows of {L} points', flush=True)


def tsbad(s, args):
    rows = []
    for i, f in enumerate(pd.read_csv(args.file_list)['file_name']):
        if args.files and f not in args.files:
            continue
        dev = f'root.tsbad.f{i}'
        for det in args.detectors:
            rf = os.path.join(args.ref_dir, det, os.path.splitext(f)[0] + '.f64')
            if not os.path.exists(rf):
                continue
            r = np.fromfile(rf, dtype='<f8')
            if args.max_n and len(r) > args.max_n:
                continue
            u, tu = column(s, f"select anomaly_gpu(v, 'method'='{det}') from {dev}")
            try:
                a, ta = column(s, f'call inference(tsbad_gpu, "select v from {dev}", method={det})')
            except Exception as e:  # noqa: BLE001
                print(f, det, 'AINode failed:', str(e)[:200], flush=True)
                rows.append(dict(file=f, detector=det, n=len(r), error=str(e)[:200]))
                pd.DataFrame(rows).to_csv(args.out, index=False)
                continue
            row = dict(file=f, detector=det, n=len(r), udf_s=tu, ainode_s=ta)
            for name, v in (('udf', u), ('ainode', a)):
                row[f'corr_{name}_ref'] = np.corrcoef(v, r)[0, 1] if np.std(v) > 0 and np.std(r) > 0 else np.nan
                row[f'rel_{name}_ref'] = np.max(np.abs(v - r)) / max(np.max(np.abs(r)), 1e-300)
            row['corr_udf_ainode'] = np.corrcoef(u, a)[0, 1] if np.std(u) > 0 and np.std(a) > 0 else np.nan
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f"{f[:32]:32s} {det:13s} n={len(r):7d} corr(UDF,ref) {row['corr_udf_ref']:.6f} "
                  f"corr(AINode,ref) {row['corr_ainode_ref']:.6f} rel {row['rel_udf_ref']:.1e}/{row['rel_ainode_ref']:.1e} "
                  f"UDF {tu:.2f}s AINode {ta:.2f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='what', required=True)
    k = sub.add_parser('kshape-data')
    k.add_argument('--sizes', default='1000x128x4,3000x256x8,1500x512x6,800x1024x6')
    t = sub.add_parser('tsbad')
    t.add_argument('--file_list', required=True)
    t.add_argument('--ref_dir', required=True)
    t.add_argument('--detectors', nargs='+', default=['Sub_PCA', 'Sub_KNN', 'KMeansAD_U', 'MatrixProfile'])
    t.add_argument('--max_n', type=int, default=0, help='skip series longer than this')
    t.add_argument('--files', nargs='*', help='only these files of the list')
    t.add_argument('--out', required=True)
    for p in (k, t):
        p.add_argument('--host', default='127.0.0.1')
        p.add_argument('--port', type=int, default=6667)
    args = ap.parse_args()
    s = Session(args.host, args.port, 'root', 'root')
    s.open(False)
    if args.what == 'kshape-data':
        kshape_data(s, args)
    else:
        pd.DataFrame(tsbad(s, args)).to_csv(args.out, index=False)
    s.close()


if __name__ == '__main__':
    main()
