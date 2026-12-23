"""Checks the anomaly_gpu and vus_gpu UDFs against TSB-AD's Python reference, through SQL.

    python validate_tsbad.py --dataset_dir TSB-AD-U --file_list LIST.csv --ref_dir REF --out OUT.csv

Loads each TSB-AD-U file into IoTDB as root.tsbad.f<i>.v (data) and .label, runs

    SELECT anomaly_gpu(v, 'method'='<det>') FROM root.tsbad.f<i>

and compares the scores with REF/<det>/<stem>.f64, the raw decision scores of TSB-AD's CPU detector written by
tsb-ad-tornadovm's python/run_reference.py. The min-max normalised UDF scores are written back to IoTDB and
scored with

    SELECT vus_gpu(s_<det>, label, v, 'output'='both') FROM root.tsbad.f<i>

With --ref_scores it only runs vus_gpu, on the reference scores themselves, which checks the metric alone
against ref_vus.py's output. Needs the apache-iotdb Python client and NumPy/pandas.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from iotdb.Session import Session
from iotdb.utils.IoTDBConstants import TSDataType
from iotdb.utils.Tablet import Tablet

DETECTORS = ['Sub_PCA', 'Sub_KNN', 'KMeansAD_U', 'MatrixProfile']
CHUNK = 100_000


def insert(session, device, names, types, columns, t0=0):
    n = len(columns[0])
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        rows = [[c[i] for c in columns] for i in range(a, b)]
        session.insert_tablet(Tablet(device, names, types, rows, list(range(t0 + a, t0 + b))))


def query(session, sql):
    t = time.perf_counter()
    r = session.execute_query_statement(sql, timeout=3_600_000)
    out = []
    while r.has_next():
        f = r.next().get_fields()[0]
        out.append(np.nan if f is None else f.get_double_value())
    r.close_operation_handle()
    return np.array(out), time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_dir', required=True)
    ap.add_argument('--file_list', required=True)
    ap.add_argument('--ref_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--detectors', nargs='+', default=DETECTORS)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=6667)
    ap.add_argument('--reload', action='store_true', help='delete and reload the series')
    ap.add_argument('--ref_scores', action='store_true', help="only run vus_gpu, on the reference detector's scores")
    args = ap.parse_args()

    files = pd.read_csv(args.file_list)['file_name'].tolist()
    ref = pd.read_csv(os.path.join(args.ref_dir, 'results.csv'))
    s = Session(args.host, args.port, 'root', 'root')
    s.open(False)
    rows = []
    for i, f in enumerate(files):
        dev = f'root.tsbad.f{i}'
        df = pd.read_csv(os.path.join(args.dataset_dir, f)).dropna()
        x = df.iloc[:, 0].astype(float).to_numpy()
        y = df['Label'].astype(int).to_numpy()
        exists = s.execute_query_statement(f"count timeseries {dev}.v").next().get_fields()[0].get_long_value() > 0
        if args.reload and exists:
            s.execute_non_query_statement(f"delete timeseries {dev}.**")
            exists = False
        if not exists:
            insert(s, dev, ['v', 'label'], [TSDataType.DOUBLE, TSDataType.INT32], [x.tolist(), y.tolist()])
        for det in args.detectors:
            rf = os.path.join(args.ref_dir, det, os.path.splitext(f)[0] + '.f64')
            if not os.path.exists(rf):
                continue
            r = np.fromfile(rf, dtype='<f8')
            if args.ref_scores:
                # VUS only, on the reference scores themselves
                rn = (r - r.min()) / (r.max() - r.min()) if r.max() > r.min() else np.zeros_like(r)
                col = 'r_' + det.lower()
                insert(s, dev, [col], [TSDataType.DOUBLE], [rn.tolist()])
                v, vsecs = query(s, f"select vus_gpu({col}, label, v, 'output'='both') from {dev}")
                rows.append(dict(file=f, detector=det, n=len(x), vus_udf_s=vsecs, vus_pr=v[1], vus_roc=v[0]))
                print(f"{f[:32]:32s} {det:13s} n={len(x):7d} VUS-PR {v[1]:.8f} VUS-ROC {v[0]:.8f} {vsecs:.2f}s", flush=True)
                continue
            g, secs = query(s, f"select anomaly_gpu(v, 'method'='{det}') from {dev}")
            if len(g) != len(r):
                print(f, det, 'length', len(g), 'vs', len(r))
                continue
            gn = (g - g.min()) / (g.max() - g.min()) if g.max() > g.min() else np.zeros_like(g)
            col = 's_' + det.lower()
            insert(s, dev, [col], [TSDataType.DOUBLE], [gn.tolist()])
            v, vsecs = query(s, f"select vus_gpu({col}, label, v, 'output'='both') from {dev}")
            rr = ref[(ref.file == f) & (ref.detector == det)]
            ref_roc = float(rr.vus_roc.iloc[0]) if len(rr) else np.nan
            ref_pr = float(rr.vus_pr.iloc[0]) if len(rr) else np.nan
            corr = np.corrcoef(g, r)[0, 1] if np.std(g) > 0 and np.std(r) > 0 else np.nan
            rel = np.max(np.abs(g - r)) / max(np.max(np.abs(r)), 1e-300)
            row = dict(file=f, detector=det, n=len(x), udf_s=secs, vus_udf_s=vsecs, corr=corr, max_rel_diff=rel,
                       vus_pr=v[1], ref_vus_pr=ref_pr, vus_roc=v[0], ref_vus_roc=ref_roc)
            rows.append(row)
            print(f"{f[:32]:32s} {det:13s} n={len(x):7d} {secs:7.2f}s corr={corr:.6f} rel={rel:.1e} "
                  f"VUS-PR {v[1]:.6f} ref {ref_pr:.6f} VUS-ROC {v[0]:.6f} ref {ref_roc:.6f}", flush=True)
    s.close()
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
