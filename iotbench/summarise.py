#!/usr/bin/env python3
"""Turns the raw output of iotbench/run.sh into cells.csv, one line per measured interval (Table 7).

    python3 summarise.py OUT          OUT/cells/<threads>_r<round>_<query>_c<clients>_i<ingest>/, OUT/intervals.csv

Of IoT-Benchmark's operations, those recorded inside the interval count: points written per second, and the
latency percentiles of writes, range queries and aggregations. Needs pandas.
"""
import glob
import os
import sys

import pandas as pd

COLS = ('ainode_threads,rep,query,clients,ingest,queries,errors,queries_per_s,p50_s,p95_s,max_s,datanode_cores,ainode_cores,'
        'ingest_mpoints_per_s,ingest_p50_ms,ingest_p99_ms,range_p50_ms,agg_p50_ms,failed_points').split(',')


def cell(root, mode, rep, query, clients, ingest, t0, t1, dn, an):
    d = os.path.join(root, 'cells', f'{mode}_r{rep}_{query}_c{clients}_i{ingest}')
    out = dict(ainode_threads=mode, rep=rep, query=query, clients=clients, ingest=ingest, datanode_cores=dn, ainode_cores=an)
    f = os.path.join(d, 'analytics.csv')
    if os.path.exists(f):
        a = pd.read_csv(f, header=None, names=['q', 'threads', 'queries', 'errors', 'queries_per_s', 'p50_s', 'p95_s', 'wall_s', 'max_s'])
        a = a[a.q != 'query'].iloc[-1]
        out.update({k: a[k] for k in ('queries', 'errors', 'queries_per_s', 'p50_s', 'p95_s', 'max_s')})
    f = glob.glob(os.path.join(d, 'data', 'csv', '*DETAIL.csv*'))
    if int(ingest) and f:
        x = pd.read_csv(f[0], usecols=['recordTime', 'operation', 'okPoint', 'failPoint', 'latency'])
        # IoT-Benchmark writes recordTime in UTC+8, whatever the host's time zone
        t = pd.to_datetime(x.recordTime).dt.tz_localize('Asia/Shanghai')
        ms = (t - pd.Timestamp(0, tz='UTC')).dt.total_seconds() * 1000
        x = x[(ms >= int(t0)) & (ms < int(t1))]
        w = x[x.operation == 'INGESTION']
        out.update(ingest_mpoints_per_s=round(w.okPoint.sum() / (int(t1) - int(t0)) / 1000, 3), ingest_p50_ms=w.latency.median(),
                   ingest_p99_ms=w.latency.quantile(0.99), range_p50_ms=x[x.operation == 'TIME_RANGE'].latency.median(),
                   agg_p50_ms=x[x.operation == 'AGG_RANGE'].latency.median(), failed_points=int(x.failPoint.sum()))
    return out


def main(root):
    names = ['mode', 'rep', 'query', 'clients', 'ingest', 't0', 't1', 'dn', 'an']
    rows = [cell(root, *r) for r in pd.read_csv(os.path.join(root, 'intervals.csv'), header=None, names=names).itertuples(index=False)]
    pd.DataFrame(rows).reindex(columns=COLS).to_csv(os.path.join(root, 'cells.csv'), index=False)
    print(f'{len(rows)} intervals -> {os.path.join(root, "cells.csv")}')


if __name__ == '__main__':
    main(sys.argv[1])
