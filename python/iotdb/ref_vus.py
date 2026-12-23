"""TSB-AD's VUS-PR / VUS-ROC (version 'opt', 250 thresholds) of reference scores, for validate_tsbad.py.

    python ref_vus.py --dataset_dir TSB-AD-U --file_list LIST.csv --ref_dir REF --out REF_VUS.csv

For each file and detector with REF/<det>/<stem>.f64, scales the scores to [0, 1] and calls TSB-AD's
generate_curve with the buffer window find_length_rank(data, 1), as TSB-AD's benchmark does. Needs TSB-AD.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from TSB_AD.evaluation.basic_metrics import generate_curve
from TSB_AD.utils.slidingWindows import find_length_rank

DETECTORS = ['Sub_PCA', 'Sub_KNN', 'KMeansAD_U', 'MatrixProfile']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_dir', required=True)
    ap.add_argument('--file_list', required=True)
    ap.add_argument('--ref_dir', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = []
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        rows = prev.to_dict('records')
        done = set(zip(prev['file'], prev['detector']))
    for f in pd.read_csv(args.file_list)['file_name']:
        df = pd.read_csv(os.path.join(args.dataset_dir, f)).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df['Label'].astype(int).to_numpy()
        sw = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
        for det in DETECTORS:
            rf = os.path.join(args.ref_dir, det, os.path.splitext(f)[0] + '.f64')
            if (f, det) in done or not os.path.exists(rf):
                continue
            s = MinMaxScaler().fit_transform(np.fromfile(rf, dtype='<f8').reshape(-1, 1)).ravel()
            t = time.perf_counter()
            r = generate_curve(label, s, sw, 'opt', 250)
            rows.append(dict(file=f, detector=det, eval_window=sw, vus_s=time.perf_counter() - t, vus_roc=r[6], vus_pr=r[7]))
            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f, det, f"{rows[-1]['vus_s']:.1f}s VUS-PR {r[7]:.6f} VUS-ROC {r[6]:.6f}", flush=True)


if __name__ == '__main__':
    main()
