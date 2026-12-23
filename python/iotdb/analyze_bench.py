"""Turns the outputs of scripts/bench/run-all.sh into Markdown tables.

    python analyze_bench.py RESULTS_DIR > tables.md

Latency rows: cold (first run) and warm (median of the others) client time, and the warm median of each stage.
UDF stages come from the UDFs' timing lines:

* read: rows handed to the UDF, including the scan;
* prep: period estimate, buffering, waiting for the device lock;
* setup: plan creation, model load;
* compute: detector, clustering or forecast;
* emit: writing the output.

AINode stages come from ainode_timed.py and the baselines' pipelines:

* deser: input TsBlock to tensor;
* load: pipeline load;
* compute: the model (or, for built-in models, AINode's whole inference step);
* ser: output to TsBlock.

"Rest" is the client time minus the stages: planning, the DataNode's scan and serialisation for AINode, the RPC,
the query's output path and the transfer to the client.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd


def stages(cell):
    out = {}
    if not isinstance(cell, str) or not cell or cell.startswith('error'):
        return out
    for line in cell.split('|'):
        parts = line.split(' ', 3)
        if len(parts) < 4:
            continue
        name = parts[1]
        for kv in parts[3].split(';'):
            if '=' in kv:
                k, v = kv.split('=')
                key = ('rpc.' if name.startswith('rpc:') else '') + k
                out[key] = out.get(key, 0.0) + float(v)
    return out


UDF = {'read': ['read'], 'prep': ['window', 'prepare', 'lock'], 'setup': ['setup', 'load'],
       'compute': ['score', 'forecast', 'compute'], 'emit': ['emit']}


def breakdown(row_stages, path):
    s = row_stages
    if path in ('udtf', 'table', 'jitcast'):
        return {k: sum(s.get(x, 0.0) for x in v) for k, v in UDF.items()}
    comp = s.get('compute', s.get('rpc.infer', 0.0))
    return {'deser': s.get('rpc.deserialize', 0.0), 'load': s.get('rpc.pipeline_load', 0.0) + s.get('load', 0.0),
            'compute': comp, 'ser': s.get('rpc.serialize', 0.0), 'ainode_total': s.get('rpc.total', 0.0)}


def fmt(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ''
    if x != 0 and abs(x) < 1e-3:
        return f'{x:.1e}'
    if x >= 10:
        return f'{x:.1f}'
    if x >= 1:
        return f'{x:.2f}'
    if x >= 0.01:
        return f'{x:.3f}'
    return f'{x:.4f}'


def latency(d):
    df = pd.read_csv(os.path.join(d, 'latency.csv'))
    rows = []
    for name, g in df.groupby('name', sort=False):
        path = name.split(':')[0].split('-')[0]
        cold = g[g.rep == 0].seconds.max()  # NaN if the first run was not recorded
        warm = g[g.rep > 0]
        st = [breakdown(stages(c) | stages(a), path) for c, a in zip(warm.udf_stages, warm.ainode_stages)]
        med = pd.DataFrame(st).median().to_dict() if st else {}
        w = warm.seconds.median() if len(warm) else np.nan
        server = (sum(med.get(k, 0) for k in UDF) if path in ('udtf', 'table', 'jitcast') else med.get('ainode_total', 0)) / 1e3
        rows.append(dict(query=name, group=g.group.iloc[0], rows=int(g.rows.iloc[0]), cold_s=cold, warm_s=w,
                         **{f'{k}_ms': v for k, v in med.items()}, rest_ms=(w - server) * 1e3 if len(warm) else np.nan,
                         error=g.udf_stages.iloc[0] if str(g.udf_stages.iloc[0]).startswith('error') else ''))
    return pd.DataFrame(rows)


def md(df, cols, heads):
    out = ['| ' + ' | '.join(heads) + ' |', '|' + '|'.join('---' if i == 0 else '--:' for i in range(len(heads))) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(str(r[c]) if not isinstance(r[c], float) else fmt(r[c]) for c in cols) + ' |')
    return '\n'.join(out)


def main():
    d = sys.argv[1]
    if os.path.exists(os.path.join(d, 'latency.csv')):
        lat = latency(d)
        lat.to_csv(os.path.join(d, 'latency_summary.csv'), index=False)
        udf = lat[lat['query'].str.match(r'^(udtf|table|jitcast)')]
        ain = lat[lat['query'].str.startswith('ainode')]
        print('## Latency, one query at a time\n')
        cols = ['query', 'rows', 'cold_s', 'warm_s', 'read_ms', 'prep_ms', 'setup_ms', 'compute_ms', 'emit_ms', 'rest_ms']
        print(md(udf.reindex(columns=cols), cols, ['DataNode query', 'rows', 'cold s', 'warm s', 'read ms', 'prep ms', 'setup ms', 'compute ms', 'emit ms', 'rest ms']))
        print()
        cols = ['query', 'rows', 'cold_s', 'warm_s', 'deser_ms', 'load_ms', 'compute_ms', 'ser_ms', 'ainode_total_ms', 'rest_ms']
        print(md(ain.reindex(columns=cols), cols, ['AINode query', 'rows', 'cold s', 'warm s', 'deser ms', 'load ms', 'compute ms', 'ser ms', 'AINode total ms', 'rest ms']))
        print()
        errs = lat[lat.error != '']
        if len(errs):
            print('Errors:\n')
            for _, r in errs.iterrows():
                print(f'* `{r.query}`: {r.error[:200]}')
            print()
        for f in glob.glob(os.path.join(d, '*_compare.csv')):
            c = pd.read_csv(f)
            print(f'### Agreement ({os.path.basename(f)})\n')
            print(md(c, list(c.columns), list(c.columns)))
            print()
    if os.path.exists(os.path.join(d, 'series.csv')) and os.path.getsize(os.path.join(d, 'series.csv')) > 60:
        df = pd.read_csv(os.path.join(d, 'series.csv'))
        s = df[df.rep > 0].groupby('name', sort=False).seconds.median().reset_index()
        s['cold'] = df[df.rep == 0].set_index('name').seconds.reindex(s.name).values
        print('## Number of series in one query (PARTITION BY device, 2048 points each)\n')
        print(md(s, ['name', 'cold', 'seconds'], ['query', 'cold s', 'warm s']))
        print()
    if os.path.exists(os.path.join(d, 'concurrency.csv')):
        c = pd.read_csv(os.path.join(d, 'concurrency.csv'))
        print('## Concurrent clients\n')
        print(md(c, ['query', 'threads', 'queries', 'errors', 'queries_per_s', 'p50_s', 'p95_s'],
                 ['query', 'clients', 'queries', 'errors', 'queries/s', 'p50 s', 'p95 s']))
        print()
    ing = sorted(glob.glob(os.path.join(d, 'ingest_*.csv')))
    if ing:
        print('## Ingestion while analytics run (4 writers, tablets of 10,000 points)\n')
        print('| while | points/s, median | points/s, min |\n|---|--:|--:|')
        for f in ing:
            if f.endswith('ingest_load.csv'):
                continue
            x = pd.read_csv(f).points_per_s.iloc[2:]
            print(f'| {os.path.basename(f)[7:-4]} | {x.median():,.0f} | {x.min():,.0f} |')
        print()
        lf = os.path.join(d, 'ingest_load.csv')
        if os.path.exists(lf):
            c = pd.read_csv(lf, header=None, names=['query', 'threads', 'queries', 'errors', 'qps', 'p50', 'p95', 'wall'])
            print(md(c, ['query', 'threads', 'queries', 'errors', 'qps', 'p50', 'p95'], ['analytics', 'clients', 'queries', 'errors', 'queries/s', 'p50 s', 'p95 s']))
            print()
    res = sorted(glob.glob(os.path.join(d, 'resources_*.csv')))
    if res:
        print('## Memory (peak during each phase)\n')
        print('| phase | DataNode GPU MiB | AINode GPU MiB | DataNode heap used MiB | DataNode heap committed MiB | DataNode RSS MiB | AINode RSS MiB |\n|---|--:|--:|--:|--:|--:|--:|')
        for f in res:
            x = pd.read_csv(f)
            print(f'| {os.path.basename(f)[10:-4]} | {x.datanode_gpu_mib.max():.0f} | {x.ainode_gpu_mib.max():.0f} | '
                  f'{x.datanode_heap_used_mib.max():.0f} | {x.datanode_heap_committed_mib.max():.0f} | {x.datanode_rss_mib.max():.0f} | {x.ainode_rss_mib.max():.0f} |')
        print()


if __name__ == '__main__':
    main()
